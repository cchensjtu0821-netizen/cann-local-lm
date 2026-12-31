// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "w8a8_dense_tiling.h"
#include "w8a8_projection.h"

namespace w8a8_prefill {
using namespace AscendC;
#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
namespace V = AscendC::MicroAPI;
#else
namespace V = AscendC::Reg;
#endif

constexpr uint32_t kTileM = 64U;
constexpr uint32_t kTileN = 128U;
constexpr uint32_t kFracM = 16U;
constexpr uint32_t kFracK = 32U;
constexpr uint32_t kFracBytes = kFracM * kFracK;  // 512 B
constexpr uint32_t kSubK = 128U;                  // 4 K-fractals per L0A/L0B step
constexpr uint32_t kBankK = 256U;                 // 8 K-fractals per MTE2 burst (32 KiB)
constexpr uint32_t kBBanks = 3U;                  // 3-slot L1 weight ring (96 KiB)
constexpr uint32_t kBBankBytes = kBankK * kTileN; // 32 KiB
constexpr uint32_t kBSubBytes = kSubK * kTileN;   // 16 KiB
constexpr uint32_t kASubL0Bytes = kTileM * kSubK; //  8 KiB
constexpr uint32_t kTileElems = kTileM * kTileN;  //  8192 elems (16 KiB half / 32 KiB int32)
constexpr uint32_t kMaxSubs = 4U;                 // up to 4 x 64 = 256 rows resident in L1 (512 KiB for K=2048)

// Compile-time literal EVENT_ID helpers (0 register-form WAIT_FLAG in ASM).
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set45(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait45(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set67(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait67(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set03(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait03(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetBank3(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID2);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitBank3(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID2);
    }
}

// 4x unrolled Vector Epilogue: y[r, :] = acc[r, :] * tokenScale[r] + bias[:]
__simd_vf__ inline void EpilogueN128VF(__ubuf__ half* dst, __ubuf__ half* src, __ubuf__ half* scaleH,
                                       __ubuf__ half* bias, uint16_t rows)
{
    auto mask = V::CreateMask<half>();
    V::RegTensor<half> bVec;
    V::DataCopy(bVec, bias);
    uint16_t r = 0U;
    for (; r + 4U <= rows; r += 4U) {
        const uint32_t base = static_cast<uint32_t>(r) * kTileN;
        V::RegTensor<half> s0, s1, s2, s3;
        V::RegTensor<half> a0, a1, a2, a3;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s1, scaleH + r + 1U);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s2, scaleH + r + 2U);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s3, scaleH + r + 3U);
        V::DataCopy(a0, src + base);
        V::DataCopy(a1, src + base + 128U);
        V::DataCopy(a2, src + base + 256U);
        V::DataCopy(a3, src + base + 384U);
        V::Mul<half>(a0, a0, s0, mask);
        V::Mul<half>(a1, a1, s1, mask);
        V::Mul<half>(a2, a2, s2, mask);
        V::Mul<half>(a3, a3, s3, mask);
        V::Add<half>(a0, a0, bVec, mask);
        V::Add<half>(a1, a1, bVec, mask);
        V::Add<half>(a2, a2, bVec, mask);
        V::Add<half>(a3, a3, bVec, mask);
        V::DataCopy(dst + base, a0, mask);
        V::DataCopy(dst + base + 128U, a1, mask);
        V::DataCopy(dst + base + 256U, a2, mask);
        V::DataCopy(dst + base + 384U, a3, mask);
    }
    for (; r < rows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * kTileN;
        V::RegTensor<half> s0, a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, src + base);
        V::Mul<half>(a0, a0, s0, mask);
        V::Add<half>(a0, a0, bVec, mask);
        V::DataCopy(dst + base, a0, mask);
    }
}

// High-throughput Kirin X90 (dav-l300) W8A8 Cube engine:
// - Keeps MSuper = 256 (4x64 for K=2048) or 128 (2x64 for K=4096) rows resident in L1 (512 KiB).
// - 3-bank K=256 (32 KiB) L1 weight prefetch ring + 2-slot L0A/L0B ping-pong.
// - Reuses every L0B load across all activeSubs (up to 4) in L0C (128 KiB), eliminating PipeBarrier<PIPE_M>.
// - Caller provides UB buffers so both MatmulW8a8LiveLocalLM and W8a8QkvConv1dSiluSplitLocalLM share one engine.
struct NoProducer {
    static constexpr bool kFused = false;
    __aicore__ inline void Step(uint32_t) {}
};

class SuperCube {
public:
    template <uint32_t ActivationKiB = 512U, bool QkvPipeline = false, uint32_t ScalePanels = 2U,
              bool DirectFixUb = false>
    __aicore__ inline void Init(GM_ADDR xAddr, GM_ADDR xScaleAddr, uint32_t k)
    {
        k_ = k;
        maxSubs_ = (k_ <= 2048U) ? 4U : ((DirectFixUb && ActivationKiB >= 768U) ? 3U : 2U);
        superRows_ = maxSubs_ * kTileM;
        subABytes_ = kTileM * k_; // 128 KiB (K=2048) or 256 KiB (K=4096)

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xAddr));
        xScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xScaleAddr));

        // QKV pipeline uses 512 KiB A, 96 KiB B, 96 KiB scales, 64 KiB output and 88 KiB metadata.
        static_assert(!QkvPipeline || (ActivationKiB == 512U && !DirectFixUb));
        static_assert(ActivationKiB == 512U || ActivationKiB == 768U);
        constexpr uint32_t kScaleSlots = QkvPipeline ? 96U : ScalePanels;
        constexpr uint32_t kOutL1Slots = DirectFixUb ? 0U : (QkvPipeline ? 4U : 2U);
        static_assert(ActivationKiB * 1024U + kBBanks * kBBankBytes + kScaleSlots * kTileN * sizeof(uint64_t) +
                              kOutL1Slots * kTileElems * sizeof(half) <=
                          1024U * 1024U,
                      "SuperCube L1 overflow");
        static_assert(2U * kASubL0Bytes <= 64U * 1024U, "SuperCube L0A overflow");
        static_assert(2U * kBSubBytes <= 64U * 1024U, "SuperCube L0B overflow");
        static_assert(kMaxSubs * kTileElems * sizeof(int32_t) <= 128U * 1024U, "SuperCube L0C overflow");

        aL1_ = l1_.Alloc<TPosition::A1, int8_t>(ActivationKiB * 1024U);
        bL1I32_ = l1_.Alloc<TPosition::B1, int32_t>((kBBanks * kBBankBytes) / sizeof(int32_t));
        bL1_ = bL1I32_.ReinterpretCast<int8_t>();
        scaleL1_ = l1_.Alloc<TPosition::A1, uint64_t>(kScaleSlots * kTileN);
        if constexpr (!DirectFixUb) {
            outL1_ = l1_.Alloc<TPosition::C1, half>(kOutL1Slots * kTileElems);
        }

        // L0A: 16 KiB, L0B: 32 KiB, L0C: 128 KiB (4 x 32 KiB)
        aL0_ = l0a_.Alloc<TPosition::A2, int8_t>(2U * kASubL0Bytes);
        bL0_ = l0b_.Alloc<TPosition::B2, int8_t>(2U * kBSubBytes);
        cL0_ = l0c_.Alloc<TPosition::CO1, int32_t>(kMaxSubs * kTileElems);

        if constexpr (DirectFixUb) {
            set_loop3_para(1ULL);
            fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, kTileN);
            fpcSlot0_ = (reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U;
            set_fpc(fpcSlot0_);
            PipeBarrier<PIPE_FIX>();
        }
    }

    __aicore__ inline void DeinitDirectFix()
    {
        if (fbuf_ != nullptr) {
            AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_);
            fbuf_ = nullptr;
        }
    }

    __aicore__ inline LocalTensor<half> AllocateMeta(uint32_t elements)
    {
        return l1_.Alloc<TPosition::A1, half>(elements);
    }

    __aicore__ inline void CacheMeta(uint32_t start, const LocalTensor<half>& biases)
    {
        constexpr uint32_t batch = 1024U;
        for (uint32_t i = 0U; i < n_; i += batch) {
            DataCopy(scaleL1_[start + i], wScaleGm_[i], batch);
            DataCopy(biases[start + i], biasGm_[i], batch);
        }
    }

    __aicore__ inline void CacheAllScales(uint32_t start = 0U)
    {
        constexpr uint32_t batch = 512U;
        for (uint32_t i = 0U; i < n_; i += batch) {
            const uint32_t chunk = (n_ - i < batch) ? (n_ - i) : batch;
            DataCopy(scaleL1_[start + i], wScaleGm_[i], chunk);
        }
    }

    __aicore__ inline void CacheAllBias(const LocalTensor<half>& dst, uint32_t start = 0U)
    {
        constexpr uint32_t batch = 512U;
        for (uint32_t i = 0U; i < n_; i += batch) {
            const uint32_t chunk = (n_ - i < batch) ? (n_ - i) : batch;
            DataCopy(dst[start + i], biasGm_[i], chunk);
        }
    }

    // A producer may write NZ activations directly to L1 before ComputePanel.
    __aicore__ inline LocalTensor<int8_t> ResidentA() const { return aL1_; }

    __aicore__ inline void SetResidentRows(LocalTensor<int8_t> base, uint32_t count)
    {
        aL1_ = base;
        activeSubs_ = (count + kTileM - 1U) / kTileM;
        for (uint32_t s = 0; s < activeSubs_; ++s) {
            const uint32_t rem = count - s * kTileM;
            subRows_[s] = rem < kTileM ? rem : kTileM;
            subPadded_[s] = ((subRows_[s] + kFracM - 1U) / kFracM) * kFracM;
        }
    }

    __aicore__ inline uint32_t SuperRows() const { return superRows_; }
    __aicore__ inline uint32_t ActiveSubs() const { return activeSubs_; }
    __aicore__ inline uint32_t SubRows(uint32_t s) const { return subRows_[s]; }
    __aicore__ inline uint32_t SubPadded(uint32_t s) const { return subPadded_[s]; }

    __aicore__ inline void SetWeight(GM_ADDR packedAddr, GM_ADDR biasAddr, GM_ADDR wScaleAddr, uint32_t n)
    {
        n_ = n;
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packedAddr));
        wGmI8_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedAddr));
        biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr));
        wScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wScaleAddr));
    }

    // Split async super-A load: overlaps aL1 + bL1 DMA with previous supertile's final panel epilogue.
    template <bool LocalScale = false>
    __aicore__ inline void IssueSuperA(uint32_t m0, uint32_t superCount, const LocalTensor<float>& x1ScaleF,
                                       bool waitPrevScale)
    {
        activeSubs_ = (superCount + kTileM - 1U) / kTileM;
        if (activeSubs_ > maxSubs_) {
            activeSubs_ = maxSubs_;
        }
        if constexpr (!LocalScale) {
            if (waitPrevScale) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            }
            const DataCopyExtParams scCopy{1U, static_cast<uint32_t>(superCount * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(x1ScaleF, xScaleGm_[m0], scCopy, DataCopyPadExtParams<float>());
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        }

        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        for (uint32_t s = 0U; s < activeSubs_; ++s) {
            const uint32_t rem = superCount - s * kTileM;
            const uint32_t rows = (rem < kTileM) ? rem : kTileM;
            subRows_[s] = rows;
            subPadded_[s] = ((rows + kFracM - 1U) / kFracM) * kFracM;
            Nd2NzParams pack{};
            pack.ndNum = 1U;
            pack.nValue = static_cast<uint16_t>(rows);
            pack.dValue = static_cast<uint16_t>(k_);
            pack.srcDValue = static_cast<uint16_t>(k_);
            pack.dstNzC0Stride = static_cast<uint16_t>(kTileM);
            pack.dstNzNStride = 1U;
            DataCopy(aL1_[s * subABytes_], xGm_[static_cast<uint64_t>(m0 + s * kTileM) * k_], pack);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }

    template <bool LocalScale = false>
    __aicore__ inline void FinishSuperA(uint32_t superCount, const LocalTensor<float>& x1ScaleF,
                                        const LocalTensor<half>& x1ScaleH)
    {
        if constexpr (!LocalScale) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        }
        Cast(x1ScaleH, x1ScaleF, RoundMode::CAST_RINT, superCount);
        if constexpr (!LocalScale) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
        PipeBarrier<PIPE_V>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }

    // Load up to superRows_ rows of A into aL1_ and convert x1_scale -> FP16 in x1ScaleH.
    template <bool LocalScale = false>
    __aicore__ inline void LoadSuperA(uint32_t m0, uint32_t superCount, const LocalTensor<float>& x1ScaleF,
                                      const LocalTensor<half>& x1ScaleH)
    {
        activeSubs_ = (superCount + kTileM - 1U) / kTileM;
        if (activeSubs_ > maxSubs_) {
            activeSubs_ = maxSubs_;
        }
        if constexpr (!LocalScale) {
            // Load x1_scale [superCount] -> UB
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            const DataCopyExtParams scCopy{1U, static_cast<uint32_t>(superCount * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(x1ScaleF, xScaleGm_[m0], scCopy, DataCopyPadExtParams<float>());
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        }

        // Load A subtiles into aL1_ with fixed dstNzC0Stride = kTileM (64)
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        for (uint32_t s = 0U; s < activeSubs_; ++s) {
            const uint32_t rem = superCount - s * kTileM;
            const uint32_t rows = (rem < kTileM) ? rem : kTileM;
            subRows_[s] = rows;
            subPadded_[s] = ((rows + kFracM - 1U) / kFracM) * kFracM;
            Nd2NzParams pack{};
            pack.ndNum = 1U;
            pack.nValue = static_cast<uint16_t>(rows);
            pack.dValue = static_cast<uint16_t>(k_);
            pack.srcDValue = static_cast<uint16_t>(k_);
            pack.dstNzC0Stride = static_cast<uint16_t>(kTileM);
            pack.dstNzNStride = 1U;
            DataCopy(aL1_[s * subABytes_], xGm_[static_cast<uint64_t>(m0 + s * kTileM) * k_], pack);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

        if constexpr (!LocalScale) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        }
        Cast(x1ScaleH, x1ScaleF, RoundMode::CAST_RINT, superCount);
        PipeBarrier<PIPE_V>();

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }

    // Issue async load of weight scale [128] into scaleL1[sSlot] and bias [128] into biasUb[sSlot].
    __aicore__ inline void LoadPanelMeta(uint32_t n0, uint32_t sSlot, const LocalTensor<half>& biasSlot)
    {
        DataCopy(scaleL1_[sSlot * kTileN], wScaleGm_[n0], kTileN);
        DataCopy(biasSlot, biasGm_[n0], kTileN);
    }

    // Prime the 3-bank weight ring for the first N-panel of a supertile (call after MTE1->MTE2 fence).
    __aicore__ inline void PrimePanelRing(uint32_t firstN0)
    {
        ringSlot_ = 0U;
        for (uint32_t b = 0U; b < kBBanks; ++b) {
            IssueWeightBankFast(b, b * kBankK, firstN0);
            SetBank3<PIPE_MTE2, PIPE_MTE1>(b);
        }
    }

    // Continuous cross-panel 3-bank weight ring: prefetches nextN0's first 3 banks during the last 3 K-banks.
    template <class Stepper>
    __aicore__ inline void ComputePanelStream(uint32_t n0, bool hasNext, uint32_t nextN0, Stepper& stepper)
    {
        const uint32_t totalBanks = k_ / kBankK; // 8 (K=2048) or 16 (K=4096)

        LoadData2DParams loadA{};
        loadA.repeatTimes = static_cast<uint8_t>(kSubK / kFracK); // 4
        loadA.srcStride = static_cast<uint16_t>(kTileM / kFracM); // 4

        LoadData2DParams loadB{};
        loadB.repeatTimes = static_cast<uint8_t>(kBSubBytes / kFracBytes); // 32
        loadB.srcStride = 1U;

        MmadParams mul{};
        mul.n = kTileN;
        mul.k = kSubK;

        uint32_t aPing = 0U;
        uint32_t bPing = 0U;
        bool aBusy[2] = {false, false};
        bool bBusy[2] = {false, false};

        for (uint32_t bankIdx = 0U; bankIdx < totalBanks; ++bankIdx) {
            const uint32_t slot = ringSlot_;
            stepper.Step(bankIdx);
            WaitBank3<PIPE_MTE2, PIPE_MTE1>(slot);
            const uint32_t bankBase = slot * kBBankBytes;
            const uint32_t kBank0 = bankIdx * kBankK;

            for (uint32_t sk = 0U; sk < 2U; ++sk) {
                const uint32_t k0 = kBank0 + sk * kSubK;
                const uint32_t k1Base = (k0 / kFracK) * kTileM * kFracK; // k0 * 64

                if (bBusy[bPing]) {
                    Wait23<PIPE_M, PIPE_MTE1>(bPing);
                    bBusy[bPing] = false;
                }
                LoadData(bL0_[bPing * kBSubBytes], bL1_[bankBase + sk * kBSubBytes], loadB);
                Set23<PIPE_MTE1, PIPE_M>(bPing);

                // Immediately recycle slot for bankIdx + 3 (wrapping seamlessly into nextN0's banks 0..2).
                if (sk == 1U) {
                    const uint32_t nextIdx = bankIdx + kBBanks;
                    if (nextIdx < totalBanks) {
                        SetBank3<PIPE_MTE1, PIPE_MTE2>(slot);
                        WaitBank3<PIPE_MTE1, PIPE_MTE2>(slot);
                        IssueWeightBankFast(slot, nextIdx * kBankK, n0);
                        SetBank3<PIPE_MTE2, PIPE_MTE1>(slot);
                    } else if (hasNext) {
                        SetBank3<PIPE_MTE1, PIPE_MTE2>(slot);
                        WaitBank3<PIPE_MTE1, PIPE_MTE2>(slot);
                        IssueWeightBankFast(slot, (nextIdx - totalBanks) * kBankK, nextN0);
                        SetBank3<PIPE_MTE2, PIPE_MTE1>(slot);
                    }
                }

                Wait23<PIPE_MTE1, PIPE_M>(bPing);
                mul.cmatrixInitVal = (k0 == 0U);

                for (uint32_t s = 0U; s < activeSubs_; ++s) {
                    if (aBusy[aPing]) {
                        Wait01<PIPE_M, PIPE_MTE1>(aPing);
                        aBusy[aPing] = false;
                    }
                    const uint32_t aBase = s * subABytes_ + k1Base;
                    const uint32_t pRows = subPadded_[s];
                    for (uint32_t m = 0U; m < pRows; m += kFracM) {
                        LoadData(aL0_[aPing * kASubL0Bytes + m * kSubK], aL1_[aBase + m * kFracK], loadA);
                    }
                    Set01<PIPE_MTE1, PIPE_M>(aPing);
                    Wait01<PIPE_MTE1, PIPE_M>(aPing);

                    mul.m = static_cast<uint16_t>(pRows);
                    Mmad(cL0_[s * kTileElems], aL0_[aPing * kASubL0Bytes], bL0_[bPing * kBSubBytes], mul);
                    if (activeSubs_ == 1U || pRows == kFracM) {
                        PipeBarrier<PIPE_M>();
                    }

                    Set01<PIPE_M, PIPE_MTE1>(aPing);
                    aBusy[aPing] = true;
                    aPing ^= 1U;
                }
                Set23<PIPE_M, PIPE_MTE1>(bPing);
                bBusy[bPing] = true;
                bPing ^= 1U;
            }
            ringSlot_ = (slot == kBBanks - 1U) ? 0U : (slot + 1U);
        }

        if (aBusy[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (aBusy[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        if (bBusy[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        }
        if (bBusy[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
    }

    // Run full K-reduction into cL0_[0 .. activeSubs_-1] for column panel n0 (width kTileN = 128).
    // Uses 3-bank async MTE2 weight prefetch + 2-slot L0A/L0B ping-pong, reusing L0B across all activeSubs_.
    __aicore__ inline void ComputePanel(uint32_t n0)
    {
        NoProducer empty;
        ComputePanel(n0, empty);
    }

    template <class Producer>
    __aicore__ inline void ComputePanel(uint32_t n0, Producer& producer)
    {
        const uint32_t totalBanks = k_ / kBankK; // 8 (K=2048) or 16 (K=4096)
        const uint32_t primeCount = (totalBanks < kBBanks) ? totalBanks : kBBanks;

        // Prime first 3 weight banks asynchronously
        for (uint32_t b = 0U; b < primeCount; ++b) {
            IssueWeightBank(b, b * kBankK, n0);
            SetBank3<PIPE_MTE2, PIPE_MTE1>(b);
        }

        LoadData2DParams loadA{};
        loadA.repeatTimes = static_cast<uint8_t>(kSubK / kFracK); // 4
        loadA.srcStride = static_cast<uint16_t>(kTileM / kFracM); // 4

        LoadData2DParams loadB{};
        loadB.repeatTimes = static_cast<uint8_t>(kBSubBytes / kFracBytes); // 32
        loadB.srcStride = 1U;

        MmadParams mul{};
        mul.n = kTileN;
        mul.k = kSubK;

        uint32_t aPing = 0U;
        uint32_t bPing = 0U;
        bool aBusy[2] = {false, false};
        bool bBusy[2] = {false, false};
        uint32_t slot = 0U;

        for (uint32_t bankIdx = 0U; bankIdx < totalBanks; ++bankIdx) {
            producer.Step(bankIdx);
            WaitBank3<PIPE_MTE2, PIPE_MTE1>(slot);
            const uint32_t bankBase = slot * kBBankBytes;
            const uint32_t kBank0 = bankIdx * kBankK;

            for (uint32_t sk = 0U; sk < 2U; ++sk) {
                const uint32_t k0 = kBank0 + sk * kSubK;
                const uint32_t k1Base = (k0 / kFracK) * kTileM * kFracK; // k0 * 64

                if (bBusy[bPing]) {
                    Wait23<PIPE_M, PIPE_MTE1>(bPing);
                    bBusy[bPing] = false;
                }
                LoadData(bL0_[bPing * kBSubBytes], bL1_[bankBase + sk * kBSubBytes], loadB);
                Set23<PIPE_MTE1, PIPE_M>(bPing);

                // After loading the 2nd subK from this L1 bank, immediately recycle slot for bankIdx + 3
                if (sk == 1U && bankIdx + kBBanks < totalBanks) {
                    SetBank3<PIPE_MTE1, PIPE_MTE2>(slot);
                    WaitBank3<PIPE_MTE1, PIPE_MTE2>(slot);
                    IssueWeightBank(slot, (bankIdx + kBBanks) * kBankK, n0);
                    SetBank3<PIPE_MTE2, PIPE_MTE1>(slot);
                }

                Wait23<PIPE_MTE1, PIPE_M>(bPing);
                mul.cmatrixInitVal = (k0 == 0U);

                for (uint32_t s = 0U; s < activeSubs_; ++s) {
                    if (aBusy[aPing]) {
                        Wait01<PIPE_M, PIPE_MTE1>(aPing);
                        aBusy[aPing] = false;
                    }
                    const uint32_t aBase = s * subABytes_ + k1Base;
                    const uint32_t pRows = subPadded_[s];
                    for (uint32_t m = 0U; m < pRows; m += kFracM) {
                        LoadData(aL0_[aPing * kASubL0Bytes + m * kSubK], aL1_[aBase + m * kFracK], loadA);
                    }
                    Set01<PIPE_MTE1, PIPE_M>(aPing);
                    Wait01<PIPE_MTE1, PIPE_M>(aPing);

                    mul.m = static_cast<uint16_t>(pRows);
                    Mmad(cL0_[s * kTileElems], aL0_[aPing * kASubL0Bytes], bL0_[bPing * kBSubBytes], mul);
                    if (activeSubs_ == 1U) {
                        PipeBarrier<PIPE_M>();
                    }

                    Set01<PIPE_M, PIPE_MTE1>(aPing);
                    aBusy[aPing] = true;
                    aPing ^= 1U;
                }
                Set23<PIPE_M, PIPE_MTE1>(bPing);
                bBusy[bPing] = true;
                bPing ^= 1U;
            }
            slot = (slot == kBBanks - 1U) ? 0U : (slot + 1U);
        }

        if (aBusy[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (aBusy[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        if (bBusy[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        }
        if (bBusy[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
    }

    // Load 128 x uint64_t VDEQF16 scale burst (1 KiB <= 2 KiB FBUF redline) with mandatory BAR.F bracket.
    __aicore__ inline void LoadFbufScale(uint32_t panelIdx)
    {
        constexpr uint16_t kFbufBursts = static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / 128U);
        auto* fSrc = reinterpret_cast<__cbuf__ uint64_t*>(scaleL1_[panelIdx * kTileN].GetPhyAddr());
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf_, fSrc, 1U, kFbufBursts, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0_);
    }

    // Direct L0C (int32 NZ) -> UB (half ND row-major) via hardware VDEQF16 Fixpipe (0 L1 outL1, 0 MTE1!).
    __aicore__ inline void FixpipeSubToUb(const LocalTensor<half>& dstUb, uint32_t s) const
    {
        constexpr uint64_t kL0CToUbModeDeqNd = static_cast<uint64_t>(0x800U) |
                                               (static_cast<uint64_t>(QuantMode_t::VDEQF16) << 2U);
        auto* dstPtr = reinterpret_cast<__ubuf__ half*>(dstUb.GetPhyAddr());
        auto* cPtr = reinterpret_cast<__cc__ int32_t*>(cL0_[s * kTileElems].GetPhyAddr());
        const uint64_t geom = (static_cast<uint64_t>(kTileN) << 32U) | (static_cast<uint64_t>(subRows_[s]) << 16U) |
                              (static_cast<uint64_t>(kTileN) << 4U);
        const uint64_t conv = (kL0CToUbModeDeqNd << 32U) | static_cast<uint64_t>(subPadded_[s]);
        copy_matrix_cc_to_ub(dstPtr, cPtr, geom, conv);
    }

    // Dequantize cL0_[s] -> outL1_[epSlot] via VDEQF16 Fixpipe, then copy outL1_[epSlot] -> dstUb.
    __aicore__ inline void FixpipeSubToL1(uint32_t s, uint32_t sSlot, uint32_t epSlot)
    {
        FixpipeParamsV220 fix{};
        fix.mSize = static_cast<uint16_t>(subRows_[s]);
        fix.nSize = kTileN;
        fix.srcStride = static_cast<uint16_t>(subPadded_[s]);
        fix.dstStride = kTileN;
        fix.ndNum = 1U;
        fix.quantPre = QuantMode_t::VDEQF16;
        Fixpipe(outL1_[epSlot * kTileElems], cL0_[s * kTileElems], scaleL1_[sSlot * kTileN], fix);
    }

    __aicore__ inline void CopyL1ToUb(const LocalTensor<half>& dstUb, uint32_t epSlot, uint32_t rows)
    {
        DataCopy(dstUb, outL1_[epSlot * kTileElems], rows * kTileN);
    }

private:
    __aicore__ inline void IssueWeightBankFast(uint32_t slot, uint32_t k0, uint32_t n0)
    {
        const bool chunked = (n_ > 2048U) && (n_ % 2048U == 0U);
        const uint32_t strideN = chunked ? 2048U : n_;
        const uint64_t byteOff = chunked ? (static_cast<uint64_t>(n0 / 2048U) * 2048ULL * k_ +
                                            static_cast<uint64_t>(k0) * 2048ULL +
                                            static_cast<uint64_t>(n0 % 2048U) * kFracK) :
                                           (static_cast<uint64_t>(k0) * n_ + static_cast<uint64_t>(n0) * kFracK);
        const DataCopyParams copy{static_cast<uint16_t>(kBankK / kFracK),
                                  static_cast<uint16_t>((kTileN * kFracK) / 32U),
                                  static_cast<uint16_t>(((strideN - kTileN) * kFracK) / 32U), 0U};
        DataCopy(bL1_[slot * kBBankBytes], wGmI8_[byteOff], copy);
    }

    __aicore__ inline void IssueWeightBank(uint32_t slot, uint32_t k0, uint32_t n0)
    {
        const bool chunked = (n_ > 2048U) && (n_ % 2048U == 0U);
        const uint32_t strideN = chunked ? 2048U : n_;
        const uint64_t byteOff = chunked ?
                                     (static_cast<uint64_t>(n0 / 2048U) * 2048U * k_ +
                                      static_cast<uint64_t>(k0) * 2048U + static_cast<uint64_t>(n0 % 2048U) * kFracK) :
                                     (static_cast<uint64_t>(k0) * n_ + static_cast<uint64_t>(n0) * kFracK);
        const DataCopyExtParams copy{static_cast<uint16_t>(kBankK / kFracK), kTileN * kFracK,
                                     (strideN - kTileN) * kFracK, 0U, 0U};
        DataCopyPad(bL1I32_[slot * (kBBankBytes / sizeof(int32_t))], wGm_[byteOff / sizeof(int32_t)], copy,
                    DataCopyPadExtParams<int32_t>());
    }

    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;

    GlobalTensor<int8_t> xGm_;
    GlobalTensor<float> xScaleGm_;
    GlobalTensor<int32_t> wGm_;
    GlobalTensor<int8_t> wGmI8_;
    GlobalTensor<half> biasGm_;
    GlobalTensor<uint64_t> wScaleGm_;

    LocalTensor<int8_t> aL1_;
    LocalTensor<int32_t> bL1I32_;
    LocalTensor<int8_t> bL1_;
    LocalTensor<uint64_t> scaleL1_;
    LocalTensor<half> outL1_;
    LocalTensor<int8_t> aL0_;
    LocalTensor<int8_t> bL0_;
    LocalTensor<int32_t> cL0_;

    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint64_t fpcSlot0_ = 0ULL;
    uint32_t ringSlot_ = 0U;
    uint32_t k_ = 0U;
    uint32_t n_ = 0U;
    uint32_t maxSubs_ = 4U;
    uint32_t superRows_ = 256U;
    uint32_t subABytes_ = 0U;
    uint32_t activeSubs_ = 0U;
    uint32_t subRows_[kMaxSubs] = {0U, 0U, 0U, 0U};
    uint32_t subPadded_[kMaxSubs] = {0U, 0U, 0U, 0U};
};

// Overlapped direct-Fixpipe epilogue: consumes previous N-panel's outUb[0..subs-1] behind next ComputePanelStream.
template <bool BiasInL1>
struct DirectEpilogue {
    LocalTensor<half> outUb;
    LocalTensor<half> scaleH;
    LocalTensor<half> biasUb;
    LocalTensor<half> biasL1;
    GlobalTensor<half> yGm;
    uint32_t outN = 0U;
    uint32_t scaleStride = 0U;
    uint16_t dstGap = 0U;
    bool mte3Busy[kMaxSubs] = {false, false, false, false};
    bool biasBusy[2] = {false, false};
    uint32_t biasPing = 0U;

    bool pendActive = false;
    uint32_t pendM0 = 0U;
    uint32_t pendN0 = 0U;
    uint32_t pendSubs = 0U;
    uint32_t pendScalePing = 0U;
    uint32_t pendBiasSlot = 0U;
    uint32_t pendNextSub = 0U;
    uint32_t pendSubRows[kMaxSubs] = {0U, 0U, 0U, 0U};

    __aicore__ inline void Init(LocalTensor<half> outUbIn, LocalTensor<half> scaleHIn, LocalTensor<half> biasUbIn,
                                LocalTensor<half> biasL1In, GlobalTensor<half> yGmIn, uint32_t outWidth,
                                uint32_t scaleStrideIn)
    {
        outUb = outUbIn;
        scaleH = scaleHIn;
        biasUb = biasUbIn;
        biasL1 = biasL1In;
        yGm = yGmIn;
        outN = outWidth;
        scaleStride = scaleStrideIn;
        dstGap = static_cast<uint16_t>((outWidth - kTileN) / 16U);
    }

    __aicore__ inline void ConsumeSub(uint32_t s)
    {
        Wait03<PIPE_FIX, PIPE_V>(s);
        if constexpr (BiasInL1) {
            if (s == 0U) {
                Wait67<PIPE_MTE1, PIPE_V>(pendBiasSlot);
            }
        }
        auto ubSlot = outUb[s * kTileElems];
        auto* ubPtr = reinterpret_cast<__ubuf__ half*>(ubSlot.GetPhyAddr());
        auto* scPtr = reinterpret_cast<__ubuf__ half*>(scaleH[pendScalePing * scaleStride + s * kTileM].GetPhyAddr());
        const uint32_t biasOff = BiasInL1 ? (pendBiasSlot * kTileN) : pendN0;
        auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasUb[biasOff].GetPhyAddr());
        const uint32_t rows = pendSubRows[s];
        VF_CALL<EpilogueN128VF>(ubPtr, ubPtr, scPtr, bPtr, static_cast<uint16_t>(rows));
        if constexpr (BiasInL1) {
            if (s + 1U == pendSubs) {
                Set67<PIPE_V, PIPE_MTE1>(pendBiasSlot);
                biasBusy[pendBiasSlot] = true;
            }
        }
        Set03<PIPE_V, PIPE_MTE3>(s);
        Wait03<PIPE_V, PIPE_MTE3>(s);
        const DataCopyParams storeCopy{static_cast<uint16_t>(rows), kTileN / 16U, 0U, dstGap};
        const uint64_t dstOff = static_cast<uint64_t>(pendM0 + s * kTileM) * outN + pendN0;
        DataCopy(yGm[dstOff], ubSlot, storeCopy);
        Set03<PIPE_MTE3, PIPE_FIX>(s);
        mte3Busy[s] = true;
    }

    __aicore__ inline void StepOne()
    {
        if (pendActive && pendNextSub < pendSubs) {
            ConsumeSub(pendNextSub);
            ++pendNextSub;
            if (pendNextSub == pendSubs) {
                pendActive = false;
            }
        }
    }

    __aicore__ inline void DrainAll()
    {
        while (pendActive && pendNextSub < pendSubs) {
            ConsumeSub(pendNextSub);
            ++pendNextSub;
        }
        pendActive = false;
    }

    __aicore__ inline void FixpipeDrainPanel(SuperCube& cube, uint32_t panelIdx, uint32_t m0, uint32_t n0,
                                             uint32_t scalePing)
    {
        DrainAll();
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        cube.LoadFbufScale(panelIdx);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        const uint32_t subs = cube.ActiveSubs();
        for (uint32_t s = 0U; s < subs; ++s) {
            if (mte3Busy[s]) {
                Wait03<PIPE_MTE3, PIPE_FIX>(s);
                mte3Busy[s] = false;
            }
            cube.FixpipeSubToUb(outUb[s * kTileElems], s);
            Set03<PIPE_FIX, PIPE_V>(s);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if constexpr (BiasInL1) {
            const uint32_t bSlot = biasPing;
            biasPing ^= 1U;
            if (biasBusy[bSlot]) {
                Wait67<PIPE_V, PIPE_MTE1>(bSlot);
                biasBusy[bSlot] = false;
            }
            DataCopy(biasUb[bSlot * kTileN], biasL1[n0], kTileN);
            Set67<PIPE_MTE1, PIPE_V>(bSlot);
            pendBiasSlot = bSlot;
        }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        pendActive = true;
        pendM0 = m0;
        pendN0 = n0;
        pendSubs = subs;
        pendScalePing = scalePing;
        pendNextSub = 0U;
        for (uint32_t s = 0U; s < subs; ++s) {
            pendSubRows[s] = cube.SubRows(s);
        }
    }

    __aicore__ inline void Finish()
    {
        DrainAll();
        for (uint32_t s = 0U; s < kMaxSubs; ++s) {
            if (mte3Busy[s]) {
                Wait03<PIPE_MTE3, PIPE_FIX>(s);
                mte3Busy[s] = false;
            }
        }
        if constexpr (BiasInL1) {
            for (uint32_t b = 0U; b < 2U; ++b) {
                if (biasBusy[b]) {
                    Wait67<PIPE_V, PIPE_MTE1>(b);
                    biasBusy[b] = false;
                }
            }
        }
    }
};

} // namespace w8a8_prefill
