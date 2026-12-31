// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software; you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Paired 80-row sub-tiles (MSuper=320 = 4x80) reuse L0B and FBUF across 2 pairs.
// Hardware PIPE_FIX accumulates all 16 K-groups (0..14 in alternating L1 banks, 15 directly into UB),
// eliminating AddAccVecsVF and raw0/1Ub and feeding the fused vector epilogue directly from acc0/1Ub.
#include "kernel_operator.h"
#include "w4a8_qkv_conv1d_silu_split_local_lm_tiling.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#else
namespace AscendC {
namespace MicroAPI = AscendC::Reg;
}
#endif

#include "qwen4_prefill_qkv_projected_epilogue.h"

namespace {
using namespace AscendC;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kFlagFuseZ = 1U;

constexpr uint32_t kK = 2048U;
constexpr uint32_t kNQkv = 8192U;
constexpr uint32_t kNZ = 4096U;
constexpr uint32_t kQkWidth = 2048U;
constexpr uint32_t kValueWidth = 4096U;
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGt = kK / kGroupK;              // 16
constexpr uint32_t kGBank = 4U;                     // 4 groups per B+S bank
constexpr uint32_t kBanksPerPanel = kGt / kGBank;   // 4 banks per panel
constexpr uint32_t kNBanks = 5U;                    // 4 active + 1 prefetch = 5 banks (180 KiB)
constexpr uint32_t kTileN = 128U;
constexpr uint32_t kQkvPanels = kNQkv / kTileN;     // 64
constexpr uint32_t kZPanels = kNZ / kTileN;         // 32
constexpr uint32_t kTM = 80U;
constexpr uint32_t kMSubs = 4U;
constexpr uint32_t kMSuper = kTM * kMSubs;          // 320
constexpr uint32_t kHalfM = 40U;                    // 80 / 2 = 40 rows per half (<= 64 lanes in NormScaleQuarter!)
constexpr uint32_t kStepRows = 20U;                 // 40 / 2 = 20 rows per SiLU/SumSq micro-step
constexpr uint32_t kConvTaps = 4U;
constexpr uint32_t kConvPanel = kTileN * kConvTaps; // 512 halfs = 1024 B

constexpr uint32_t kAFracM = 16U;
constexpr uint32_t kAFracK = 32U;
constexpr uint32_t kAFracBytes = 512U;
constexpr uint32_t kBFracN = 16U;
constexpr uint32_t kBFracK = 64U;
constexpr uint32_t kBFracBytes = 512U;
constexpr uint32_t kInt32PerBFrac = kBFracBytes / sizeof(int32_t); // 128

constexpr uint32_t kTCol = kTileN / kBFracN;        // 8
constexpr uint32_t kK1PerGroup = kGroupK / kAFracK; // 4
constexpr uint32_t kJPerGroup = kGroupK / kBFracK;  // 2
constexpr uint32_t kJBank = kGBank * kJPerGroup;    // 8
constexpr uint32_t kQkvN1Total = kNQkv / kBFracN;   // 512
constexpr uint32_t kZN1Total = kNZ / kBFracN;       // 256

constexpr uint32_t kASubBytes = kTM * kK;                           // 163,840 B (160 KiB)
constexpr uint32_t kAL1TotalBytes = kMSubs * kASubBytes;            // 640 KiB
constexpr uint32_t kBBankBytes = kJBank * kTCol * kBFracBytes;      //  32,768 B ( 32 KiB)
constexpr uint32_t kSBankElems = kGBank * kTileN;                   //     512 uint64 (4 KiB)
constexpr uint32_t kHaloL1Elems = kQkvPanels * kConvPanel;          //  32,768 halfs (64 KiB)

constexpr uint32_t kAL0SlotBytes = kTM * kGroupK;                   //  10,240 B (10 KiB)
constexpr uint32_t kBL0SlotBytes = (kGroupK * kTileN) / 2U;         //   8,192 B ( 8 KiB)
constexpr uint32_t kTileElems = kTM * kTileN;                       //  10,240 (20 KiB half / 40 KiB int32)

// Compile-time literal EVENT_ID helpers -> guarantees 0 register-form WAIT_FLAG in ASM!
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t slot)
{
    if (slot == 0U) { wait_flag(Src, Dst, EVENT_ID0); } else { wait_flag(Src, Dst, EVENT_ID1); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t slot)
{
    if (slot == 0U) { set_flag(Src, Dst, EVENT_ID0); } else { set_flag(Src, Dst, EVENT_ID1); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t slot)
{
    if (slot == 0U) { wait_flag(Src, Dst, EVENT_ID2); } else { wait_flag(Src, Dst, EVENT_ID3); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t slot)
{
    if (slot == 0U) { set_flag(Src, Dst, EVENT_ID2); } else { set_flag(Src, Dst, EVENT_ID3); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait56(uint32_t slot)
{
    if (slot == 0U) { wait_flag(Src, Dst, EVENT_ID5); } else { wait_flag(Src, Dst, EVENT_ID6); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set56(uint32_t slot)
{
    if (slot == 0U) { set_flag(Src, Dst, EVENT_ID5); } else { set_flag(Src, Dst, EVENT_ID6); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitBank(uint32_t bank)
{
    if (bank == 0U) { wait_flag(Src, Dst, EVENT_ID0); }
    else if (bank == 1U) { wait_flag(Src, Dst, EVENT_ID1); }
    else if (bank == 2U) { wait_flag(Src, Dst, EVENT_ID2); }
    else if (bank == 3U) { wait_flag(Src, Dst, EVENT_ID3); }
    else { wait_flag(Src, Dst, EVENT_ID4); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetBank(uint32_t bank)
{
    if (bank == 0U) { set_flag(Src, Dst, EVENT_ID0); }
    else if (bank == 1U) { set_flag(Src, Dst, EVENT_ID1); }
    else if (bank == 2U) { set_flag(Src, Dst, EVENT_ID2); }
    else if (bank == 3U) { set_flag(Src, Dst, EVENT_ID3); }
    else { set_flag(Src, Dst, EVENT_ID4); }
}

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b)
{
    return (a + b - 1U) / b;
}

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveRowAddr)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<int32_t>(8U);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(buf, gm, copyParams, padParams);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return buf.GetValue(0);
}

// 4x RVEC Unrolled Linear W4A8 Epilogue for fused output_z (hardware PIPE_FIX already summed all 16 groups into acc!)
__simd_vf__ inline void EpilogueN128VF(__ubuf__ half* dst, __ubuf__ half* acc,
                                       __ubuf__ half* scaleH, __ubuf__ half* bias, uint16_t mRows)
{
    auto maskH = V::CreateMask<half>();
    V::RegTensor<half> bVec;
    V::DataCopy(bVec, bias);
    uint16_t r = 0U;
    for (; r + 4U <= mRows; r += 4U) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, s1, s2, s3;
        V::RegTensor<half> a0, a1, a2, a3;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s1, scaleH + r + 1U);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s2, scaleH + r + 2U);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s3, scaleH + r + 3U);
        V::DataCopy(a0, acc + base);
        V::DataCopy(a1, acc + base + 128U);
        V::DataCopy(a2, acc + base + 256U);
        V::DataCopy(a3, acc + base + 384U);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Mul<half>(a1, a1, s1, maskH);
        V::Mul<half>(a2, a2, s2, maskH);
        V::Mul<half>(a3, a3, s3, maskH);
        V::Add<half>(a0, a0, bVec, maskH);
        V::Add<half>(a1, a1, bVec, maskH);
        V::Add<half>(a2, a2, bVec, maskH);
        V::Add<half>(a3, a3, bVec, maskH);
        V::DataCopy(dst + base, a0, maskH);
        V::DataCopy(dst + base + 128U, a1, maskH);
        V::DataCopy(dst + base + 256U, a2, maskH);
        V::DataCopy(dst + base + 384U, a3, maskH);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, acc + base);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Add<half>(a0, a0, bVec, maskH);
        V::DataCopy(dst + base, a0, maskH);
    }
}

struct SubCtx {
    uint32_t m0;
    uint32_t mAct;
    uint32_t n1t;
    uint32_t mFrac;
};

struct PendingQkv {
    bool active = false;
    uint32_t m0 = 0U;
    uint32_t panel = 0U;
    uint32_t mAct = 0U;
    bool needNorm = false;
};
} // namespace

class W4a8QkvConv1dSiluSplitKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR xAddr, GM_ADDR packedAddr, GM_ADDR biasAddr, GM_ADDR x1ScaleAddr, GM_ADDR x2ScaleAddr,
        GM_ADDR stateAddr, GM_ADDR filterAddr,
        GM_ADDR zPackedAddr, GM_ADDR zBiasAddr, GM_ADDR zScaleAddr,
        GM_ADDR qAddr, GM_ADDR nextStateAddr, GM_ADDR kAddr, GM_ADDR vAddr, GM_ADDR zAddr,
        const Qwen4PrefillQkvConvSplitPaddedSiluWeightStripesProjectConvTiling& plan, uint32_t liveRows)
    {
        m_ = plan.m;
        liveRows_ = MinU(liveRows, m_);
        normQk_ = (plan.norm_qk != 0U);
        qRmsEps_ = plan.q_rms_eps;
        fuseZ_ = (plan.flags & kFlagFuseZ) != 0U;
        totalPanels_ = fuseZ_ ? (kQkvPanels + kZPanels) : kQkvPanels;

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xAddr), static_cast<uint64_t>(m_) * kK);
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packedAddr),
                              static_cast<uint64_t>(kK / kBFracK) * kQkvN1Total * kInt32PerBFrac);
        biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr), kNQkv);
        x1ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleAddr), m_);
        x2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleAddr),
                                   static_cast<uint64_t>(kGt) * kNQkv);
        stateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stateAddr),
                                 static_cast<uint64_t>(kNQkv) * kConvTaps);
        filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filterAddr),
                                  static_cast<uint64_t>(kNQkv) * kConvTaps);
        nextStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(nextStateAddr),
                                     static_cast<uint64_t>(kNQkv) * kConvTaps);
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr), static_cast<uint64_t>(m_) * kQkWidth);
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr), static_cast<uint64_t>(m_) * kQkWidth);
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr), static_cast<uint64_t>(m_) * kValueWidth);

        if (fuseZ_) {
            zX2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(zPackedAddr),
                                   static_cast<uint64_t>(kK / kBFracK) * kZN1Total * kInt32PerBFrac);
            zBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zBiasAddr), kNZ);
            zX2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(zScaleAddr),
                                        static_cast<uint64_t>(kGt) * kNZ);
            zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zAddr), static_cast<uint64_t>(m_) * kNZ);
        }

        // L1: 640 KiB (A) + 180 KiB (5-bank 4-group B+S) + 64 KiB (haloL1) + 80 KiB (4-bank partialL1) = 964 KiB <= 1024 KiB!
        constexpr uint32_t partialElems = 4U * kTileElems;
        static_assert(partialElems * sizeof(half) <= kASubBytes);
        aBufL1_ = l1_.Alloc<TPosition::A1, int8_t>(kAL1TotalBytes);
        bBufL1I32_ = l1_.Alloc<TPosition::B1, int32_t>((kNBanks * kBBankBytes) / sizeof(int32_t));
        bBufL1_ = bBufL1I32_.ReinterpretCast<int8_t>();
        sBufL1U64_ = l1_.Alloc<TPosition::B1, uint64_t>(kNBanks * kSBankElems);
        haloL1_ = l1_.Alloc<TPosition::B1, half>(kHaloL1Elems);
        partialL1_ = l1_.Alloc<TPosition::B1, half>(partialElems);

        // L0A: 20 KiB, L0B: 16 KiB, L0C: 80 KiB <= 128 KiB
        aBufL0_ = l0a_.Alloc<TPosition::A2, int8_t>(2U * kAL0SlotBytes);
        bBufL0_ = l0b_.Alloc<TPosition::B2, int8_t>(2U * kBL0SlotBytes);
        cBufL0_ = l0c_.Alloc<TPosition::CO1, int32_t>(2U * kTileElems);

        // UB: 4*20 KiB (80 KiB: acc0/1 + out0/1, ZERO raw0/1!) + 1.25 KiB (x1ScaleF) + 0.625 KiB (x1ScaleH)
        //     + 0.5 KiB (bias[2]) + 2 KiB (filterRaw[2]) + 2 KiB (stateRaw[2]) + 3 KiB (planes/hist/convState)
        //     + 1.25 KiB (scNormUb_) = 90.625 KiB <= 118 KiB!
        acc0Ub_ = ub_.Alloc<half>(kTileElems);
        acc1Ub_ = ub_.Alloc<half>(kTileElems);
        out0Ub_ = ub_.Alloc<half>(kTileElems);
        out1Ub_ = ub_.Alloc<half>(kTileElems);
        x1ScaleF_ = ub_.Alloc<float>(kMSuper);
        x1ScaleH_ = ub_.Alloc<half>(kMSuper);
        biasUb_ = ub_.Alloc<half>(2U * kTileN);
        filterRawUb_ = ub_.Alloc<half>(2U * kConvPanel);
        stateRawUb_ = ub_.Alloc<half>(2U * kConvPanel);
        planesUb_ = ub_.Alloc<half>(kConvPanel);
        histUb_ = ub_.Alloc<half>(kConvPanel);
        convStateUb_ = ub_.Alloc<half>(kConvPanel);
        scNormUb_ = ub_.Alloc<float>(kHalfM * 8U);
    }

    __aicore__ inline void Process()
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        set_loop3_para(1ULL);
        fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, 2U * kTileN);
        fpcSlot0_ = (reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U;
        fpcSlot1_ = (reinterpret_cast<uint64_t>(fbuf_ + kTileN) >> 7U) << 8U;
        set_fpc(fpcSlot0_);
        PipeBarrier<PIPE_FIX>();

        // Balanced initial pipeline flags
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); // Aux slot 0 (bias+filter+state)
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); // Aux slot 1 (bias+filter+state)

        // acc0Ub_/acc1Ub_ NEVER touch MTE3 (both QKV and Z store via out0Ub_/out1Ub_)!
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        out0WaitMte3_ = false;
        out1WaitMte3_ = false;
        histSaveToV_ = false;
        histSaveToMte1_ = false;
        convStateWaitMte3_ = false;
        pendingOut0_.active = false;
        pendingOut1_.active = false;

        const uint32_t mTiles = CeilDivU(liveRows_, kTM);
        const uint32_t numSupers = CeilDivU(mTiles, kMSubs);

        for (uint32_t superIdx = 0U; superIdx < numSupers; ++superIdx) {
            const uint32_t mt0 = superIdx * kMSubs;
            const uint32_t subCount = MinU(kMSubs, mTiles - mt0);
            ProcessSuperBlock(mt0, subCount, superIdx, numSupers);
        }

        // Flush any trailing deferred QKV SiLU/Norm/Store work
        FlushPendingOut(pendingOut0_, 0U, 0U, out0WaitMte3_);
        FlushPendingOut(pendingOut1_, 1U, 2U, out1WaitMte3_);
        if (out0WaitMte3_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            out0WaitMte3_ = false;
        }
        if (out1WaitMte3_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            out1WaitMte3_ = false;
        }
        if (histSaveToV_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            histSaveToV_ = false;
        }
        if (histSaveToMte1_) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
            histSaveToMte1_ = false;
        }
        if (convStateWaitMte3_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            convStateWaitMte3_ = false;
        }

        // Drain all balanced pipeline flags
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

        if (liveRows_ < m_) {
            ZeroPadding();
        }
        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_FIX>();
        AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_);
        fbuf_ = nullptr;
#else
#error "Unsupported NPU architecture for W4a8QkvConv1dSiluSplitLocalLM"
#endif
    }

private:
    __aicore__ inline void LoadX1Scales(uint32_t m0Base, uint32_t totalRows)
    {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        DataCopyExtParams p{1U, totalRows * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(x1ScaleF_, x1ScaleGm_[m0Base], p, DataCopyPadExtParams<float>());
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        Cast(x1ScaleH_, x1ScaleF_, RoundMode::CAST_RINT, totalRows);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadX1FullToL1(uint32_t aL1ByteOff, uint32_t m0, uint32_t mAct, uint32_t mFrac)
    {
        Nd2NzParams p{};
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(mAct);
        p.dValue = static_cast<uint16_t>(kK);
        p.srcDValue = static_cast<uint16_t>(kK);
        p.dstNzC0Stride = static_cast<uint16_t>(mFrac);
        p.dstNzNStride = 1U;
        DataCopy(aBufL1_[aL1ByteOff], x1Gm_[static_cast<uint64_t>(m0) * kK], p);
    }

    __aicore__ inline void LoadBBank(uint32_t bank, uint32_t panel, uint32_t bInP)
    {
        WaitBank<PIPE_MTE1, PIPE_MTE2>(bank);
        WaitBank<PIPE_FIX, PIPE_MTE2>(bank);
        const uint32_t j0 = bInP * kJBank;
        if (panel < kQkvPanels) {
            const uint32_t n0 = panel * kTileN;
            const uint32_t t0 = n0 / kBFracN;
            const uint64_t bSrcBase = (static_cast<uint64_t>(j0) * kQkvN1Total + t0) * kInt32PerBFrac;
            DataCopyExtParams bParams{static_cast<uint16_t>(kJBank),
                                      static_cast<uint32_t>(kTCol * kBFracBytes),
                                      static_cast<uint32_t>((kQkvN1Total - kTCol) * kBFracBytes), 0U, 0U};
            DataCopyPad(bBufL1I32_[(bank * kBBankBytes) / sizeof(int32_t)], x2Gm_[bSrcBase], bParams,
                        DataCopyPadExtParams<int32_t>());
            const DataCopyParams sBurst{
                static_cast<uint16_t>(kGBank),
                static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / GetDataBlockSizeInBytes()),
                static_cast<uint16_t>(((kNQkv - kTileN) * sizeof(uint64_t)) / GetDataBlockSizeInBytes()),
                0U,
            };
            DataCopy(sBufL1U64_[bank * kSBankElems],
                     x2ScaleGm_[static_cast<uint64_t>(bInP * kGBank) * kNQkv + n0], sBurst);
        } else {
            const uint32_t zp = panel - kQkvPanels;
            const uint32_t n0 = zp * kTileN;
            const uint32_t t0 = n0 / kBFracN;
            const uint64_t bSrcBase = (static_cast<uint64_t>(j0) * kZN1Total + t0) * kInt32PerBFrac;
            DataCopyExtParams bParams{static_cast<uint16_t>(kJBank),
                                      static_cast<uint32_t>(kTCol * kBFracBytes),
                                      static_cast<uint32_t>((kZN1Total - kTCol) * kBFracBytes), 0U, 0U};
            DataCopyPad(bBufL1I32_[(bank * kBBankBytes) / sizeof(int32_t)], zX2Gm_[bSrcBase], bParams,
                        DataCopyPadExtParams<int32_t>());
            const DataCopyParams sBurst{
                static_cast<uint16_t>(kGBank),
                static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / GetDataBlockSizeInBytes()),
                static_cast<uint16_t>(((kNZ - kTileN) * sizeof(uint64_t)) / GetDataBlockSizeInBytes()),
                0U,
            };
            DataCopy(sBufL1U64_[bank * kSBankElems],
                     zX2ScaleGm_[static_cast<uint64_t>(bInP * kGBank) * kNZ + n0], sBurst);
        }
        SetBank<PIPE_MTE2, PIPE_MTE1>(bank);
        SetBank<PIPE_MTE2, PIPE_FIX>(bank);
    }

    // Double-buffered Aux prefetch (bias + QKV filter + superIdx==0 state) — 2 panels ahead, ZERO MTE3 dependency!
    __aicore__ inline void LoadAuxSlot(uint32_t slot, uint32_t panel, bool loadState)
    {
        Wait56<PIPE_V, PIPE_MTE2>(slot);
        if (panel < kQkvPanels) {
            const uint64_t convOff = static_cast<uint64_t>(panel) * kConvPanel;
            DataCopy(biasUb_[slot * kTileN], biasGm_[static_cast<uint64_t>(panel) * kTileN], kTileN);
            DataCopy(filterRawUb_[slot * kConvPanel], filterGm_[convOff], kConvPanel);
            if (loadState) {
                DataCopy(stateRawUb_[slot * kConvPanel], stateGm_[convOff], kConvPanel);
            }
        } else {
            DataCopy(biasUb_[slot * kTileN], zBiasGm_[static_cast<uint64_t>(panel - kQkvPanels) * kTileN], kTileN);
        }
        Set56<PIPE_MTE2, PIPE_V>(slot);
    }

    __aicore__ inline void LoadL1ToL0A(uint32_t l0Slot, uint32_t aL1ByteOff, uint32_t n1t, uint32_t mFrac)
    {
        LocalTensor<int8_t> aL0 = aBufL0_[l0Slot * kAL0SlotBytes];
        const LoadData2DParams ld{0U, static_cast<uint8_t>(n1t), 1U, 0U,
                                  static_cast<uint16_t>(kK1PerGroup - 1U), false, 0U};
#pragma unroll 4
        for (uint32_t k1 = 0U; k1 < kK1PerGroup; ++k1) {
            LoadData(aL0[k1 * kAFracBytes], aBufL1_[aL1ByteOff + k1 * mFrac * kAFracK], ld);
        }
    }

    __aicore__ inline void LoadL1ToL0B(uint32_t l0Slot, uint32_t bL1ByteOff)
    {
        LocalTensor<int8_t> bL0 = bBufL0_[l0Slot * kBL0SlotBytes];
        LoadData2DParams params{};
        params.repeatTimes = static_cast<uint8_t>(kJPerGroup * kTCol);
        params.srcStride = 1U;
        LoadData(bL0, bBufL1_[bL1ByteOff], params);
    }

    __aicore__ inline void EmitMmad(uint32_t aSlot, uint32_t bSlot, uint32_t cSlot, uint32_t mFrac)
    {
        auto* cPtr = reinterpret_cast<__cc__ int32_t*>(cBufL0_[cSlot * kTileElems].GetPhyAddr());
        auto* aPtr = reinterpret_cast<__ca__ int8_t*>(aBufL0_[aSlot * kAL0SlotBytes].GetPhyAddr());
        auto* bPtr = reinterpret_cast<__cb__ void*>(bBufL0_[bSlot * kBL0SlotBytes].GetPhyAddr());
        mad_s8s4(cPtr, aPtr, bPtr, 0ULL, static_cast<uint16_t>(mFrac), static_cast<uint16_t>(kGroupK),
                 static_cast<uint16_t>(kTileN), 0U, false, false, true);
        if (mFrac == kAFracM) {
            PipeBarrier<PIPE_M>();
        }
    }

    __aicore__ inline void LoadFbuf16Bursts(uint32_t sL1Off)
    {
        auto* fSrc = reinterpret_cast<__cbuf__ uint64_t*>(sBufL1U64_[sL1Off].GetPhyAddr());
        // MANDATORY BAR.F before & after EVERY MOV_L1_TO_FB! 16 bursts * 128 B = 2 KiB exact FBUF redline.
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf_, fSrc, 1U, 16U, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0_);
    }

    // Hardware PIPE_FIX accumulates all 16 groups (g=0..14 in alternating L1 banks, g=15 directly into acc in UB).
    template <uint32_t slot>
    __aicore__ inline void AccumulateGroup(uint32_t g, uint32_t mAct, uint32_t mFrac, __ubuf__ half* acc)
    {
        auto* c = reinterpret_cast<__cc__ int32_t*>(cBufL0_[slot * kTileElems].GetPhyAddr());
        auto* banks = reinterpret_cast<__cbuf__ half*>(partialL1_[slot * 2U * kTileElems].GetPhyAddr());
        if (g > 0U) {
            auto* prev = banks + ((g & 1U) ^ 1U) * kTileElems;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | uint64_t{kTM});
        }
        if (g < kGt - 1U) {
            copy_matrix_cc_to_cbuf(banks + (g & 1U) * kTileElems, c, 0, kTileN, mFrac, kTM * 16U,
                mFrac, 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                static_cast<uint8_t>(g != 0U), 0, false, false, false);
        } else {
            Wait01<PIPE_V, PIPE_FIX>(slot);
            copy_matrix_cc_to_ub(acc, c, 0, kTileN, mAct, kTileN, mFrac, 0, 0,
                static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false,
                1U, 0, false, false, false);
            Set01<PIPE_FIX, PIPE_V>(slot);
        }
        Set01<PIPE_FIX, PIPE_M>(slot);
    }

    // Lone odd trailing sub-tile FIX L1-accumulation (guarded by BAR.F on odd g; even g>0 already BAR.F via FBUF load).
    __aicore__ inline void AccumulateSingle(uint32_t g, uint32_t cSlot, uint32_t mAct, uint32_t mFrac,
                                            __ubuf__ half* acc)
    {
        auto* c = reinterpret_cast<__cc__ int32_t*>(cBufL0_[cSlot * kTileElems].GetPhyAddr());
        auto* banks = reinterpret_cast<__cbuf__ half*>(partialL1_.GetPhyAddr());
        if ((g & 1U) == 1U) {
            PipeBarrier<PIPE_FIX>();
        }
        if (g > 0U) {
            auto* prev = banks + ((g & 1U) ^ 1U) * kTileElems;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | uint64_t{kTM});
        }
        if (g < kGt - 1U) {
            copy_matrix_cc_to_cbuf(banks + (g & 1U) * kTileElems, c, 0, kTileN, mFrac, kTM * 16U,
                mFrac, 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                static_cast<uint8_t>(g != 0U), 0, false, false, false);
        } else {
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            copy_matrix_cc_to_ub(acc, c, 0, kTileN, mAct, kTileN, mFrac, 0, 0,
                static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false,
                1U, 0, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        }
        Set01<PIPE_FIX, PIPE_M>(cSlot);
    }

    // Store Q/K [m/64, 16, 64, 128] and V [m/64, 32, 64, 128] as 100% contiguous chunk-64 head tiles!
    __aicore__ inline void StoreQkvTile(const LocalTensor<half>& src, uint32_t m0, uint32_t panel, uint32_t mAct)
    {
        constexpr uint32_t kChunkRows = 64U;
        constexpr uint64_t kHeadTileElems = static_cast<uint64_t>(kChunkRows) * kTileN; // 8192 halfs = 16 KiB
        const bool isQ = (panel < 16U);
        const bool isK = (!isQ) && (panel < 32U);
        const uint64_t numHeads = (isQ || isK) ? 16ULL : 32ULL;
        const uint64_t headIdx = isQ ? static_cast<uint64_t>(panel)
                                     : (isK ? static_cast<uint64_t>(panel - 16U)
                                            : static_cast<uint64_t>(panel - 32U));
        uint32_t done = 0U;
        while (done < mAct) {
            const uint32_t row = m0 + done;
            const uint64_t chunk = static_cast<uint64_t>(row >> 6U);
            const uint32_t rInChunk = row & (kChunkRows - 1U);
            const uint32_t cnt = MinU(mAct - done, kChunkRows - rInChunk);
            const uint64_t gmOff = (chunk * numHeads + headIdx) * kHeadTileElems +
                                   static_cast<uint64_t>(rInChunk) * kTileN;
            const uint32_t elems = cnt * kTileN;
            if (isQ) {
                DataCopy(qGm_[gmOff], src[done * kTileN], elems);
            } else if (isK) {
                DataCopy(kGm_[gmOff], src[done * kTileN], elems);
            } else {
                DataCopy(vGm_[gmOff], src[done * kTileN], elems);
            }
            done += cnt;
        }
    }

    __aicore__ inline void StoreZTile(const LocalTensor<half>& src, uint32_t m0, uint32_t panel, uint32_t mAct)
    {
        const uint32_t n0 = (panel - kQkvPanels) * kTileN;
        constexpr uint16_t kBlockLen = static_cast<uint16_t>((kTileN * sizeof(half)) / GetDataBlockSizeInBytes()); // 8
        constexpr uint16_t kDstStride = static_cast<uint16_t>(((kNZ - kTileN) * sizeof(half)) / GetDataBlockSizeInBytes());
        DataCopyParams p{static_cast<uint16_t>(mAct), kBlockLen, 0U, kDstStride};
        DataCopy(zGm_[static_cast<uint64_t>(m0) * kNZ + n0], src, p);
    }

    __aicore__ inline void CallFusedProjConv(uint32_t which, uint32_t scOff, uint32_t biasOff, uint32_t mAct)
    {
        LocalTensor<half> biasTensor = biasUb_[biasOff];
        if (which == 0U) {
            qwen4_qkv_epilogue::FusedProjConv(out0Ub_, acc0Ub_, x1ScaleH_[scOff], biasTensor, histUb_, planesUb_, mAct);
        } else {
            qwen4_qkv_epilogue::FusedProjConv(out1Ub_, acc1Ub_, x1ScaleH_[scOff], biasTensor, histUb_, planesUb_, mAct);
        }
    }

    __aicore__ inline void CallTranspose128x4(LocalTensor<half> src, LocalTensor<half> dst)
    {
        qwen4_qkv_epilogue::Transpose128x4To4x128(src, dst);
    }

    __aicore__ inline void CallTranspose4x128(LocalTensor<half> src, LocalTensor<half> dst)
    {
        qwen4_qkv_epilogue::Transpose4x128To128x4(src, dst);
    }

    __aicore__ inline void EmitHalfStore(PendingQkv& pend, const LocalTensor<half>& buf,
                                         uint32_t h, uint32_t evtId, bool& waitFlag)
    {
        const uint32_t rStart = h * kHalfM;
        if (pend.mAct > rStart) {
            const uint32_t rCnt = MinU(kHalfM, pend.mAct - rStart);
            if (evtId == 0U) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            } else {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            }
            StoreQkvTile(buf[rStart * kTileN], pend.m0 + rStart, pend.panel, rCnt);
        }
        if (pend.mAct <= rStart + kHalfM) {
            if (evtId == 0U) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            }
            waitFlag = true;
            pend.active = false;
        }
    }

    static constexpr uint32_t STEPS_PER_OUTPUT = 6U;
    static constexpr uint32_t DRAIN_STEPS = 2U * STEPS_PER_OUTPUT;

    __aicore__ inline void StepPending(uint32_t g)
    {
        const bool isOut1 = (g >= STEPS_PER_OUTPUT);
        PendingQkv& pend = isOut1 ? pendingOut1_ : pendingOut0_;
        if (!pend.active) {
            return;
        }
        const uint32_t mAct = pend.mAct;
        const uint32_t localStep = isOut1 ? (g - STEPS_PER_OUTPUT) : g;
        const LocalTensor<half>& buf = isOut1 ? out1Ub_ : out0Ub_;
        const uint32_t evtId = isOut1 ? 2U : 0U;
        bool& waitFlag = isOut1 ? out1WaitMte3_ : out0WaitMte3_;

        if (pend.needNorm) {
            if ((localStep == 2U) || (localStep == 5U)) {
                const uint32_t halfIndex = (localStep == 5U) ? 1U : 0U;
                const uint32_t rStart = halfIndex * kHalfM;
                if (mAct > rStart) {
                    qwen4_qkv_epilogue::NormScaleQuarter(buf, scNormUb_, rStart, MinU(kHalfM, mAct - rStart), qRmsEps_);
                    EmitHalfStore(pend, buf, halfIndex, evtId, waitFlag);
                }
            } else {
                const uint32_t halfIndex = (localStep >= 3U) ? 1U : 0U;
                const uint32_t subStep = (localStep - halfIndex * 3U) * kStepRows;
                const uint32_t rStart = halfIndex * kHalfM + subStep;
                if (mAct > rStart) {
                    qwen4_qkv_epilogue::SiluSumSqRange(buf, scNormUb_, rStart, subStep, MinU(kStepRows, mAct - rStart));
                }
            }
        } else if (localStep <= 3U) {
            const uint32_t rStart = localStep * kStepRows;
            if (mAct > rStart) {
                qwen4_qkv_epilogue::SiluRange(buf, rStart, MinU(kStepRows, mAct - rStart));
            }
            if ((localStep == 1U) || ((localStep == 3U) && (mAct > kHalfM))) {
                EmitHalfStore(pend, buf, (localStep == 3U) ? 1U : 0U, evtId, waitFlag);
            }
        }
    }

    __aicore__ inline void FlushPendingOut(PendingQkv& pend, uint32_t outIdx,
                                           uint32_t evtId, bool& waitFlag)
    {
        const LocalTensor<half>& buf = (outIdx == 0U) ? out0Ub_ : out1Ub_;
        for (uint32_t h = 0U; h < 2U && pend.active; ++h) {
            const uint32_t rStart = h * kHalfM;
            if (pend.mAct > rStart) {
                const uint32_t cnt = MinU(kHalfM, pend.mAct - rStart);
                if (pend.needNorm) {
                    qwen4_qkv_epilogue::SiluSumSqRange(buf, scNormUb_, rStart, 0U, cnt);
                    qwen4_qkv_epilogue::NormScaleQuarter(buf, scNormUb_, rStart, cnt, qRmsEps_);
                } else {
                    qwen4_qkv_epilogue::SiluRange(buf, rStart, cnt);
                }
            }
            EmitHalfStore(pend, buf, h, evtId, waitFlag);
        }
    }

    // Prepare planesUb_ (filter) and histUb_ (conv state) inside g=0 idle PIPE_V window (already prefetched!)
    __aicore__ inline void PrepareQkvAux(uint32_t auxSlot, uint32_t panel, uint32_t superIdx)
    {
        CallTranspose128x4(filterRawUb_[auxSlot * kConvPanel], planesUb_);
        if (superIdx == 0U) {
            if (histSaveToV_) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                histSaveToV_ = false;
            }
            CallTranspose128x4(stateRawUb_[auxSlot * kConvPanel], histUb_);
        } else {
            if (histSaveToMte1_) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                histSaveToMte1_ = false;
            }
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID7);
            DataCopy(histUb_, haloL1_[panel * kConvPanel], kConvPanel);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID7);
        }
    }

    // Persist updated histUb_ to haloL1_ (non-final super) or nextStateGm_ via dedicated convStateUb_ (final super)!
    __aicore__ inline void CommitQkvHist(uint32_t panel, uint32_t superIdx, uint32_t numSupers)
    {
        if (superIdx + 1U < numSupers) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            DataCopy(haloL1_[panel * kConvPanel], histUb_, kConvPanel);
            if (superIdx == 0U) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                histSaveToV_ = true;
            } else {
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                histSaveToMte1_ = true;
            }
        } else {
            if (convStateWaitMte3_) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                convStateWaitMte3_ = false;
            }
            CallTranspose4x128(histUb_, convStateUb_);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            DataCopy(nextStateGm_[static_cast<uint64_t>(panel) * kConvPanel], convStateUb_, kConvPanel);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            convStateWaitMte3_ = true;
        }
    }

    __aicore__ inline void ProcessSuperBlock(uint32_t mt0, uint32_t subCount, uint32_t superIdx, uint32_t numSupers)
    {
        const bool reverse = (superIdx & 1U) != 0U;
        const bool isFirstSuper = (superIdx == 0U);
        auto panelOf = [&](uint32_t step) __aicore__ -> uint32_t {
            return reverse ? (totalPanels_ - 1U - step) : step;
        };

        if (superIdx > 0U) {
            if (histSaveToV_) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                histSaveToV_ = false;
            }
            if (histSaveToMte1_) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                histSaveToMte1_ = false;
            }
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }

        SubCtx ctxs[kMSubs] = {};
        uint32_t totalSuperRows = 0U;
        for (uint32_t sub = 0U; sub < subCount; ++sub) {
            const uint32_t m0 = (mt0 + sub) * kTM;
            const uint32_t mAct = MinU(kTM, liveRows_ - m0);
            const uint32_t n1t = CeilDivU(mAct, kAFracM);
            ctxs[sub] = {m0, mAct, n1t, n1t * kAFracM};
            totalSuperRows += mAct;
        }

        LoadX1Scales(mt0 * kTM, totalSuperRows);

        const uint32_t totalBanks = kBanksPerPanel * totalPanels_;

        // Staggered A startup FIFO: load A[0..1] + B[0..3] + Aux[0..1] + B[4] FIRST so Cube starts ASAP!
        const uint32_t batch0 = MinU(2U, subCount);
        for (uint32_t sub = 0U; sub < batch0; ++sub) {
            LoadX1FullToL1(sub * kASubBytes, ctxs[sub].m0, ctxs[sub].mAct, ctxs[sub].mFrac);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        LoadBBank(0U, panelOf(0U), 0U);
        LoadAuxSlot(0U, panelOf(0U), isFirstSuper);
        LoadBBank(1U, panelOf(0U), 1U);
        LoadBBank(2U, panelOf(0U), 2U);
        LoadBBank(3U, panelOf(0U), 3U);
        if (totalPanels_ > 1U) {
            LoadAuxSlot(1U, panelOf(1U), isFirstSuper);
            LoadBBank(4U, panelOf(1U), 0U);
        }

        if (subCount > 2U) {
            for (uint32_t sub = 2U; sub < subCount; ++sub) {
                LoadX1FullToL1(sub * kASubBytes, ctxs[sub].m0, ctxs[sub].mAct, ctxs[sub].mFrac);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        auto* acc0Ptr = reinterpret_cast<__ubuf__ half*>(acc0Ub_.GetPhyAddr());
        auto* acc1Ptr = reinterpret_cast<__ubuf__ half*>(acc1Ub_.GetPhyAddr());
        auto* out0Ptr = reinterpret_cast<__ubuf__ half*>(out0Ub_.GetPhyAddr());
        auto* out1Ptr = reinterpret_cast<__ubuf__ half*>(out1Ub_.GetPhyAddr());

        for (uint32_t step = 0U; step < totalPanels_; ++step) {
            const uint32_t panel = panelOf(step);
            const bool isQkv = (panel < kQkvPanels);
            const bool needNorm = isQkv && normQk_ && (panel < 32U);
            const uint32_t auxSlot = step & 1U;
            auto biasTensor = biasUb_[auxSlot * kTileN];
            auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasTensor.GetPhyAddr());
            const uint32_t bBaseIdx = kBanksPerPanel * step;
            const uint32_t bank0 = bBaseIdx % kNBanks;

            WaitBank<PIPE_MTE2, PIPE_MTE1>(bank0);
            WaitBank<PIPE_MTE2, PIPE_FIX>(bank0);

            for (uint32_t sub = 0U; sub < subCount; sub += 2U) {
                if (step == 0U && sub == 2U) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                }
                const bool isFirstPair = (sub == 0U);
                const bool isPaired = (sub + 1U < subCount);
                const bool isLastPair = (sub + (isPaired ? 2U : 1U) == subCount);

                if (isPaired) {
                    const SubCtx& ctx0 = ctxs[sub];
                    const SubCtx& ctx1 = ctxs[sub + 1U];
                    const uint32_t aBase0 = sub * kASubBytes;
                    const uint32_t aBase1 = (sub + 1U) * kASubBytes;
                    const uint32_t scOff0 = sub * kTM;
                    const uint32_t scOff1 = (sub + 1U) * kTM;
                    auto* sc0Ptr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[scOff0].GetPhyAddr());
                    auto* sc1Ptr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[scOff1].GetPhyAddr());

                    // Prime g=0: L0A[0]=A[0,sub0], L0B[0]=B[0], L0A[1]=A[0,sub1]
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    LoadL1ToL0A(0U, aBase0, ctx0.n1t, ctx0.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    LoadL1ToL0B(0U, bank0 * kBBankBytes);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    LoadL1ToL0A(1U, aBase1, ctx1.n1t, ctx1.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

                    #pragma clang loop unroll(disable)
                    for (uint32_t g = 0U; g < kGt; ++g) {
                        const uint32_t bSlot = g & 1U;
                        const uint32_t nextBSlot = bSlot ^ 1U;
                        const uint32_t bInP = g >> 2U;
                        const uint32_t gInB = g & 3U;
                        const uint32_t curIdx = bBaseIdx + bInP;
                        const uint32_t curBank = curIdx % kNBanks;

                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        EmitMmad(0U, bSlot, 0U, ctx0.mFrac);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                        if (g + 1U < kGt) {
                            const uint32_t ng = g + 1U;
                            const uint32_t nbInP = ng >> 2U;
                            const uint32_t ngInB = ng & 3U;
                            const uint32_t nBank = (bBaseIdx + nbInP) % kNBanks;
                            if (isFirstPair && (ngInB == 0U)) {
                                WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                            }
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                            LoadL1ToL0A(0U, aBase0 + ng * kGroupK * ctx0.mFrac, ctx0.n1t, ctx0.mFrac);
                            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                            Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                            LoadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                            Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                        }

                        if (isLastPair && (gInB == 3U)) {
                            SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                        }

                        if (isFirstPair && (gInB == 0U) && (bInP > 0U)) {
                            WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                        if ((g & 1U) == 0U) {
                            LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                        } else {
                            set_fpc(fpcSlot1_);
                        }
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        AccumulateGroup<0U>(g, ctx0.mAct, ctx0.mFrac, acc0Ptr);

                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                        EmitMmad(1U, bSlot, 1U, ctx1.mFrac);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        Set23<PIPE_M, PIPE_MTE1>(bSlot);
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                        if (g + 1U < kGt) {
                            const uint32_t ng = g + 1U;
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                            LoadL1ToL0A(1U, aBase1 + ng * kGroupK * ctx1.mFrac, ctx1.n1t, ctx1.mFrac);
                            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                        }

                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                        AccumulateGroup<1U>(g, ctx1.mAct, ctx1.mFrac, acc1Ptr);
                        if (isLastPair && (gInB == 3U)) {
                            SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                            const uint32_t ni = curIdx + kNBanks;
                            if (ni < totalBanks) {
                                LoadBBank(curBank, panelOf(ni / kBanksPerPanel), ni % kBanksPerPanel);
                            }
                        }

                        // Overlap auxiliary setup and output processing with the second FIX.
                        if (g == 0U) {
                            if (isFirstPair) {
                                Wait56<PIPE_MTE2, PIPE_V>(auxSlot);
                                if (isQkv) {
                                    PrepareQkvAux(auxSlot, panel, superIdx);
                                }
                            }
                        } else if (g == kGt - 1U) {
                            // g == 15: sub0 Epilogue -> dedicated out0Ub_ (for BOTH QKV and Z!)
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            FlushPendingOut(pendingOut0_, 0U, 0U, out0WaitMte3_);
                            if (out0WaitMte3_) {
                                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                                out0WaitMte3_ = false;
                            }
                            if (isQkv) {
                                CallFusedProjConv(0U, scOff0, auxSlot * kTileN, ctx0.mAct);
                                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                                pendingOut0_ = {true, ctx0.m0, panel, ctx0.mAct, needNorm};
                            } else {
                                VF_CALL<EpilogueN128VF>(out0Ptr, acc0Ptr, sc0Ptr, biasPtr,
                                                        static_cast<uint16_t>(ctx0.mAct));
                                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                                StoreZTile(out0Ub_, ctx0.m0, panel, ctx0.mAct);
                                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                                out0WaitMte3_ = true;
                            }
                        }
                        if (g < DRAIN_STEPS && (pendingOut0_.active || pendingOut1_.active)) {
                            StepPending(g);
                        }
                    }

                    // sub1 Epilogue -> dedicated out1Ub_ (for BOTH QKV and Z!)
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    FlushPendingOut(pendingOut1_, 1U, 2U, out1WaitMte3_);
                    if (out1WaitMte3_) {
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                        out1WaitMte3_ = false;
                    }
                    if (isQkv) {
                        CallFusedProjConv(1U, scOff1, auxSlot * kTileN, ctx1.mAct);
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                        if (isLastPair) {
                            Set56<PIPE_V, PIPE_MTE2>(auxSlot);
                            if (step + 2U < totalPanels_) {
                                LoadAuxSlot(auxSlot, panelOf(step + 2U), isFirstSuper);
                            }
                            CommitQkvHist(panel, superIdx, numSupers);
                        }
                        pendingOut1_ = {true, ctx1.m0, panel, ctx1.mAct, needNorm};
                    } else {
                        VF_CALL<EpilogueN128VF>(out1Ptr, acc1Ptr, sc1Ptr, biasPtr,
                                                static_cast<uint16_t>(ctx1.mAct));
                        if (isLastPair) {
                            Set56<PIPE_V, PIPE_MTE2>(auxSlot);
                            if (step + 2U < totalPanels_) {
                                LoadAuxSlot(auxSlot, panelOf(step + 2U), isFirstSuper);
                            }
                        }
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                        StoreZTile(out1Ub_, ctx1.m0, panel, ctx1.mAct);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                        out1WaitMte3_ = true;
                    }
                } else {
                    // Lone odd trailing sub-tile (liveRows <= 80 or odd subCount == 3)
                    const SubCtx& ctx = ctxs[sub];
                    const uint32_t aBase = sub * kASubBytes;
                    const uint32_t scOff = sub * kTM;
                    auto* scPtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[scOff].GetPhyAddr());

                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    LoadL1ToL0A(0U, aBase, ctx.n1t, ctx.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    LoadL1ToL0B(0U, bank0 * kBBankBytes);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

                    #pragma clang loop unroll(disable)
                    for (uint32_t g = 0U; g < kGt; ++g) {
                        const uint32_t slot = g & 1U;
                        const uint32_t nextSlot = slot ^ 1U;
                        const uint32_t bInP = g >> 2U;
                        const uint32_t gInB = g & 3U;
                        const uint32_t curIdx = bBaseIdx + bInP;
                        const uint32_t curBank = curIdx % kNBanks;

                        Wait01<PIPE_MTE1, PIPE_M>(slot);
                        Wait23<PIPE_MTE1, PIPE_M>(slot);
                        Wait01<PIPE_FIX, PIPE_M>(slot);
                        EmitMmad(slot, slot, slot, ctx.mFrac);
                        Set01<PIPE_M, PIPE_MTE1>(slot);
                        Set23<PIPE_M, PIPE_MTE1>(slot);
                        Set01<PIPE_M, PIPE_FIX>(slot);

                        if (g + 1U < kGt) {
                            const uint32_t ng = g + 1U;
                            const uint32_t nbInP = ng >> 2U;
                            const uint32_t ngInB = ng & 3U;
                            const uint32_t nBank = (bBaseIdx + nbInP) % kNBanks;
                            if (isFirstPair && (ngInB == 0U)) {
                                WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                            }
                            Wait01<PIPE_M, PIPE_MTE1>(nextSlot);
                            LoadL1ToL0A(nextSlot, aBase + ng * kGroupK * ctx.mFrac, ctx.n1t, ctx.mFrac);
                            Set01<PIPE_MTE1, PIPE_M>(nextSlot);
                            Wait23<PIPE_M, PIPE_MTE1>(nextSlot);
                            LoadL1ToL0B(nextSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                            Set23<PIPE_MTE1, PIPE_M>(nextSlot);
                        }

                        if (isLastPair && (gInB == 3U)) {
                            SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                        }

                        if (isFirstPair && (gInB == 0U) && (bInP > 0U)) {
                            WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                        if ((g & 1U) == 0U) {
                            LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                        } else {
                            set_fpc(fpcSlot1_);
                        }
                        Wait01<PIPE_M, PIPE_FIX>(slot);
                        AccumulateSingle(g, slot, ctx.mAct, ctx.mFrac, acc0Ptr);

                        if (isLastPair && (gInB == 3U)) {
                            SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                            const uint32_t ni = curIdx + kNBanks;
                            if (ni < totalBanks) {
                                LoadBBank(curBank, panelOf(ni / kBanksPerPanel), ni % kBanksPerPanel);
                            }
                        }

                        if (g == 0U) {
                            if (isFirstPair) {
                                Wait56<PIPE_MTE2, PIPE_V>(auxSlot);
                                if (isQkv) {
                                    PrepareQkvAux(auxSlot, panel, superIdx);
                                }
                            }
                        }
                        if (g < DRAIN_STEPS && (pendingOut0_.active || pendingOut1_.active)) {
                            StepPending(g);
                        }
                    }

                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                    FlushPendingOut(pendingOut0_, 0U, 0U, out0WaitMte3_);
                    if (out0WaitMte3_) {
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        out0WaitMte3_ = false;
                    }
                    if (isQkv) {
                        CallFusedProjConv(0U, scOff, auxSlot * kTileN, ctx.mAct);
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                        Set56<PIPE_V, PIPE_MTE2>(auxSlot);
                        if (step + 2U < totalPanels_) {
                            LoadAuxSlot(auxSlot, panelOf(step + 2U), isFirstSuper);
                        }
                        CommitQkvHist(panel, superIdx, numSupers);
                        pendingOut0_ = {true, ctx.m0, panel, ctx.mAct, needNorm};
                    } else {
                        VF_CALL<EpilogueN128VF>(out0Ptr, acc0Ptr, scPtr, biasPtr,
                                                static_cast<uint16_t>(ctx.mAct));
                        Set56<PIPE_V, PIPE_MTE2>(auxSlot);
                        if (step + 2U < totalPanels_) {
                            LoadAuxSlot(auxSlot, panelOf(step + 2U), isFirstSuper);
                        }
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        StoreZTile(out0Ub_, ctx.m0, panel, ctx.mAct);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        out0WaitMte3_ = true;
                    }
                }
            }
        }
    }

    __aicore__ inline void ZeroPadding()
    {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        constexpr uint32_t kZeroElems = 8192U;
        Duplicate(acc0Ub_, static_cast<half>(0.0f), kZeroElems);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        constexpr uint32_t kChunkRows = 64U;
        constexpr uint64_t kHeadTileElems = static_cast<uint64_t>(kChunkRows) * kTileN; // 8192 halfs
        const uint32_t rInPartial = liveRows_ & (kChunkRows - 1U);
        if ((liveRows_ < m_) && (rInPartial != 0U)) {
            const uint64_t pChunk = static_cast<uint64_t>(liveRows_ >> 6U);
            const uint32_t padElems = (kChunkRows - rInPartial) * kTileN;
            const uint64_t rOff = static_cast<uint64_t>(rInPartial) * kTileN;
            for (uint64_t h = 0ULL; h < 16ULL; ++h) {
                const uint64_t off = (pChunk * 16ULL + h) * kHeadTileElems + rOff;
                DataCopy(qGm_[off], acc0Ub_, padElems);
                DataCopy(kGm_[off], acc0Ub_, padElems);
            }
            for (uint64_t h = 0ULL; h < 32ULL; ++h) {
                const uint64_t off = (pChunk * 32ULL + h) * kHeadTileElems + rOff;
                DataCopy(vGm_[off], acc0Ub_, padElems);
            }
        }
        const uint64_t firstFullChunk = static_cast<uint64_t>((liveRows_ + kChunkRows - 1U) >> 6U);
        const uint64_t totalChunks = static_cast<uint64_t>(m_ >> 6U);
        for (uint64_t chunk = firstFullChunk; chunk < totalChunks; ++chunk) {
            for (uint64_t h = 0ULL; h < 16ULL; ++h) {
                const uint64_t off = (chunk * 16ULL + h) * kHeadTileElems;
                DataCopy(qGm_[off], acc0Ub_, kZeroElems);
                DataCopy(kGm_[off], acc0Ub_, kZeroElems);
            }
            for (uint64_t h = 0ULL; h < 32ULL; ++h) {
                const uint64_t off = (chunk * 32ULL + h) * kHeadTileElems;
                DataCopy(vGm_[off], acc0Ub_, kZeroElems);
            }
        }
        if (fuseZ_) {
            for (uint32_t row = liveRows_; row < m_;) {
                const uint32_t batch = MinU(2U, m_ - row);
                DataCopy(zGm_[static_cast<uint64_t>(row) * kNZ], acc0Ub_, batch * kNZ);
                row += batch;
            }
        }
        PipeBarrier<PIPE_MTE3>();
    }

    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int32_t> x2Gm_, zX2Gm_;
    GlobalTensor<half> biasGm_, zBiasGm_, stateGm_, filterGm_, nextStateGm_;
    GlobalTensor<float> x1ScaleGm_;
    GlobalTensor<uint64_t> x2ScaleGm_, zX2ScaleGm_;
    GlobalTensor<half> qGm_, kGm_, vGm_, zGm_;

    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;
    LocalMemAllocator<Hardware::UB> ub_;

    LocalTensor<int8_t> aBufL1_;
    LocalTensor<int32_t> bBufL1I32_;
    LocalTensor<int8_t> bBufL1_;
    LocalTensor<uint64_t> sBufL1U64_;
    LocalTensor<half> haloL1_;
    LocalTensor<half> partialL1_;
    LocalTensor<int8_t> aBufL0_;
    LocalTensor<int8_t> bBufL0_;
    LocalTensor<int32_t> cBufL0_;

    LocalTensor<half> acc0Ub_, acc1Ub_, out0Ub_, out1Ub_;
    LocalTensor<float> x1ScaleF_;
    LocalTensor<half> x1ScaleH_;
    LocalTensor<half> biasUb_;
    LocalTensor<half> filterRawUb_, stateRawUb_, planesUb_, histUb_, convStateUb_;
    LocalTensor<float> scNormUb_;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint64_t fpcSlot0_ = 0ULL;
    uint64_t fpcSlot1_ = 0ULL;
#endif

    uint32_t m_ = 0U;
    uint32_t liveRows_ = 0U;
    uint32_t totalPanels_ = kQkvPanels;
    bool normQk_ = false;
    bool fuseZ_ = false;
    float qRmsEps_ = 1e-6f;

    bool out0WaitMte3_ = false;
    bool out1WaitMte3_ = false;
    bool histSaveToV_ = false;
    bool histSaveToMte1_ = false;
    bool convStateWaitMte3_ = false;
    PendingQkv pendingOut0_{};
    PendingQkv pendingOut1_{};
};

extern "C" __global__ __aicore__ void w4a8_qkv_conv1d_silu_split_local_lm(
    GM_ADDR x, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR state, GM_ADDR filter, GM_ADDR last_live_row,
    GM_ADDR z_packed_x2, GM_ADDR z_bias, GM_ADDR z_x2_scale,
    GM_ADDR q, GM_ADDR next_state, GM_ADDR k, GM_ADDR v, GM_ADDR z,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4PrefillQkvConvSplitPaddedSiluWeightStripesProjectConvTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) ||
        (x == nullptr) || (packed_x2 == nullptr) || (bias == nullptr) ||
        (x1_scale == nullptr) || (x2_scale == nullptr) ||
        (state == nullptr) || (filter == nullptr) || (last_live_row == nullptr) ||
        (q == nullptr) || (next_state == nullptr) || (k == nullptr) || (v == nullptr)) {
        return;
    }
    const bool fuseZ = (plan.flags & kFlagFuseZ) != 0U;
    if (fuseZ && ((z_packed_x2 == nullptr) || (z_bias == nullptr) || (z_x2_scale == nullptr) || (z == nullptr))) {
        return;
    }
    if ((plan.m < 64U) || (plan.m > 8192U) || ((plan.m % 64U) != 0U) ||
        (plan.n != kNQkv) || (plan.k != kK) || (plan.groupSize != kGroupK)) {
        return;
    }

    const int32_t last = ReadLastLiveRow(last_live_row);
    if ((last < 0) || (static_cast<uint32_t>(last) >= plan.m)) {
        return;
    }

    W4a8QkvConv1dSiluSplitKernel kernel;
    kernel.Init(x, packed_x2, bias, x1_scale, x2_scale, state, filter,
                z_packed_x2, z_bias, z_x2_scale, q, next_state, k, v, z,
                plan, static_cast<uint32_t>(last) + 1U);
    kernel.Process();
}
