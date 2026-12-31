// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software; you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * GdnOutFusedW4a8LocalLM (Kirin X90 dav-l300 Wave-5 v3 Hardware PIPE_FIX L1-Accumulation):
 * Fused GdnRmsNormSiluMulQuant + attention_out W4A8 ([M, 4096] x [4096, 2048], G=128, 0 B weight repack!).
 * - Phase A (RMSNorm + SigmoidGate + Dynamic A8 Quant -> Direct NZ in L1):
 *   * 2-row double-buffered MTE2 streaming (16 KiB rec + 16 KiB z per burst, 4 rows in flight -> 0 MTE2 bubbles!).
 *   * 4x head-unrolled Phase 1 (mean-square), 4x head-unrolled Phase 3 (Norm+Sigmoid+AbsMax),
 *     4x unrolled contiguous quantize + hardware Cast<int8_t> + direct copy_ubuf_to_cbuf NZ scatter.
 *   * Overlaps prior superblock's final nt=15 outL1 -> GM drain inside Phase A (disjoint UB [0..80 KiB) vs [80..88 KiB))!
 * - Phase B (MSuper=192 = 2x96 A-resident 768 KiB + 3-bank 4-group B+S 108 KiB + 4-bank partialL1 96 KiB
 *            + out0/1L1 48 KiB = 1020 KiB <= 1024 KiB L1):
 *   * Hardware PIPE_FIX FP16 L1-accumulation (set_elt_src_para + copy_matrix_cc_to_cbuf eltwiseMode=1) across
 *     g=0..30 into 2 alternating FP16 L1 partial banks per sub-tile, with g=31 writing final accumulated ND sum
 *     directly into acc0Ub_/acc1Ub_ -> ZERO AddAccVecsVF, ZERO raw0/1Ub, 100% bit-exact FP16 left-associative order!
 *   * In-place EpilogueInPlaceN128VF -> 192-cyc UB->L1 (out0/1L1) -> double-buffered 16-row (2x4 KiB) chunkUb_
 *     background GM drain across g=0..30 with ZERO PIPE_V usage and ZERO FIXP stall!
 *   * Balanced tail sub-tile split (128 -> 64+64).
 * - Strict Kirin X90 silicon compliance: KERNEL_TYPE_AIC_ONLY, 0 TPipe, 0 PIPE_ALL, 0 reg-form WAIT_FLAG,
 *   BAR.F bracketing every MOV_L1_TO_FB (<= 2 KiB), mFrac==16 BAR.M drain guard.
 */

#include "kernel_operator.h"
#include "gdn_out_fused_w4a8_tiling.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#else
namespace AscendC {
namespace MicroAPI = AscendC::Reg;
}
#endif

namespace {
using namespace AscendC;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kHeads = 32U;
constexpr uint32_t kHeadDim = 128U;
constexpr uint32_t kK = 4096U;
constexpr uint32_t kN = 2048U;
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGt = kK / kGroupK;                // 32
constexpr uint32_t kK1Total = kK / 32U;               // 128
constexpr uint32_t kTileN = 128U;
constexpr uint32_t kNtTotal = kN / kTileN;            // 16

constexpr uint32_t kAFracM = 16U;
constexpr uint32_t kAFracK = 32U;
constexpr uint32_t kBFracN = 16U;
constexpr uint32_t kBFracK = 64U;
constexpr uint32_t kAFracBytes = kAFracM * kAFracK;   // 512 B
constexpr uint32_t kBFracBytes = 512U;
constexpr uint32_t kInt32PerBFrac = kBFracBytes / sizeof(int32_t); // 128
constexpr uint32_t kK1PerGroup = kGroupK / kAFracK;   // 4
constexpr uint32_t kJPerGroup = kGroupK / kBFracK;    // 2
constexpr uint32_t kTCol = kTileN / kBFracN;          // 8
constexpr uint32_t kN1Total = kN / kBFracN;           // 128

// MSuper = 192 (2x96):
// L1 = 768 KiB (A) + 108 KiB (3x36K 4-group B+S) + 96 KiB (4x24K partialL1_) + 48 KiB (out0/1L1) = 1020 KiB <= 1024 KiB!
constexpr uint32_t kTM = 96U;
constexpr uint32_t kMSuper = 2U * kTM;                // 192
constexpr uint32_t kTileElems = kTM * kTileN;         // 12288 half = 24 KiB
constexpr uint32_t kASubBytes = kTM * kK;             // 384 KiB
constexpr uint32_t kAL0SlotBytes = kTM * kGroupK;     // 12 KiB (2 slots = 24 KiB <= 64 KiB)
constexpr uint32_t kBL0SlotBytes = (kGroupK * kTileN) / 2U; // 8 KiB
constexpr uint32_t kGBank = 4U;                       // 512 K per bank (4 groups; 2x 2 KiB FBUF loads per bank!)
constexpr uint32_t kJBank = kGBank * kJPerGroup;      // 8
constexpr uint32_t kNBanks = 3U;                      // 3 banks = 1536 K resident in L1!
constexpr uint32_t kBanksPerNt = kGt / kGBank;        // 8
constexpr uint32_t kTotalBanks = kBanksPerNt * kNtTotal; // 128
constexpr uint32_t kBBankBytes = kJBank * kTCol * kBFracBytes; // 32 KiB
constexpr uint32_t kSBankElems = kGBank * kTileN;              // 512 uint64 = 4 KiB

// Phase A: 2-row double-buffered rec/z (64 KiB) + 2-row double-buffered xRow (16 KiB) = 80 KiB [0..80 KiB)!
constexpr uint32_t kStageBatch = 2U;
// Phase B background GM drain chunk: 16 rows = 4 KiB (6 chunks per 96-row sub = 12 chunks, double-buffered!)
constexpr uint32_t kOutChunkRows = 16U;

constexpr V::CastTrait kEven{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kOdd{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kRound{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID0); } else { wait_flag(Src, Dst, EVENT_ID1); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID0); } else { set_flag(Src, Dst, EVENT_ID1); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID2); } else { wait_flag(Src, Dst, EVENT_ID3); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID2); } else { set_flag(Src, Dst, EVENT_ID3); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait56(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID5); } else { wait_flag(Src, Dst, EVENT_ID6); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set56(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID5); } else { set_flag(Src, Dst, EVENT_ID6); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait012(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID0); }
    else if (s == 1U) { wait_flag(Src, Dst, EVENT_ID1); }
    else { wait_flag(Src, Dst, EVENT_ID2); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set012(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID0); }
    else if (s == 1U) { set_flag(Src, Dst, EVENT_ID1); }
    else { set_flag(Src, Dst, EVENT_ID2); }
}

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }
__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveRowAddr)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<TPosition::VECCALC, int32_t>(8U);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(buf, gm, copyParams, padParams);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return buf.GetValue(0);
}

// =========================================================================
// Phase A Vector Kernel: 4x Unrolled Exact GdnRmsNormSigmoidQuant -> Contiguous FP16 (for hardware Cast<int8_t>!)
// =========================================================================
__simd_vf__ inline void ProcessGdnRowsVF(__ubuf__ half* xBase, __ubuf__ half* gateBase, __ubuf__ half* gain,
                                         __ubuf__ float* stepOutBase, __ubuf__ float* scratch,
                                         uint16_t rowBatch, float epsilon)
{
    __ubuf__ float* meansBuf = scratch;
    __ubuf__ half* invHalfBuf = reinterpret_cast<__ubuf__ half*>(scratch + 64U);

    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();

    V::RegTensor<half> scalesH, negClamp, oneH;
    V::DataCopy(scalesH, gain);
    V::Duplicate(negClamp, static_cast<half>(-10.5f), hm);
    V::Duplicate(oneH, static_cast<half>(1.0f), hm);

    for (uint16_t row = 0U; row < rowBatch; ++row) {
        __ubuf__ half* x = xBase + static_cast<uint32_t>(row) * kK;
        __ubuf__ half* gate = gateBase + static_cast<uint32_t>(row) * kK;

        // Phase 1: 4x head-unrolled FP32 mean-square across all 32 heads
        for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 4U) {
            const uint32_t off = static_cast<uint32_t>(h) * kHeadDim;
            V::RegTensor<half> x0, x1, x2, x3;
            V::DataCopy(x0, x + off);
            V::DataCopy(x1, x + off + 128U);
            V::DataCopy(x2, x + off + 256U);
            V::DataCopy(x3, x + off + 384U);

            V::RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3, s0, s1, s2, s3;
            V::Cast<float, half, kEven>(e0, x0, hm);
            V::Cast<float, half, kOdd>(o0, x0, hm);
            V::Cast<float, half, kEven>(e1, x1, hm);
            V::Cast<float, half, kOdd>(o1, x1, hm);
            V::Cast<float, half, kEven>(e2, x2, hm);
            V::Cast<float, half, kOdd>(o2, x2, hm);
            V::Cast<float, half, kEven>(e3, x3, hm);
            V::Cast<float, half, kOdd>(o3, x3, hm);

            V::Mul(e0, e0, e0, fm);
            V::Mul(e1, e1, e1, fm);
            V::Mul(e2, e2, e2, fm);
            V::Mul(e3, e3, e3, fm);
            V::Mula(e0, o0, o0, fm);
            V::Mula(e1, o1, o1, fm);
            V::Mula(e2, o2, o2, fm);
            V::Mula(e3, o3, o3, fm);

            V::ReduceSum(s0, e0, fm);
            V::ReduceSum(s1, e1, fm);
            V::ReduceSum(s2, e2, fm);
            V::ReduceSum(s3, e3, fm);

            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h, s0, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 1U, s1, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 2U, s2, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 3U, s3, first);
        }

        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

        // Phase 2: Vectorized 1/sqrt(mean + eps) across all 32 heads in 1 VL32 pass
        {
            V::RegTensor<float> m, root, ones, inv;
            V::RegTensor<half> invH;
            V::DataCopy(m, meansBuf);
            V::Muls(m, m, 1.0f / static_cast<float>(kHeadDim), m32);
            V::Adds(m, m, epsilon, m32);
            V::Sqrt(root, m, m32);
            V::Duplicate(ones, 1.0f, m32);
            V::Div(inv, ones, root, m32);
            V::Cast<half, float, kRound>(invH, inv, m32);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(invHalfBuf, invH, m32);
        }

        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

        // Phase 3: 4x head-unrolled Norm + SigmoidGate + AbsMax
        V::RegTensor<half> maxH0, maxH1, maxH2, maxH3;
        V::Duplicate(maxH0, static_cast<half>(0.0f), hm);
        V::Duplicate(maxH1, static_cast<half>(0.0f), hm);
        V::Duplicate(maxH2, static_cast<half>(0.0f), hm);
        V::Duplicate(maxH3, static_cast<half>(0.0f), hm);

        for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 4U) {
            const uint32_t off = static_cast<uint32_t>(h) * kHeadDim;
            V::RegTensor<half> f0, f1, f2, f3, v0, v1, v2, v3, z0, z1, z2, z3;
            V::RegTensor<half> d0, d1, d2, d3, p0, p1, p2, p3, a0, a1, a2, a3;

            V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f0, invHalfBuf + h);
            V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f1, invHalfBuf + h + 1U);
            V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f2, invHalfBuf + h + 2U);
            V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f3, invHalfBuf + h + 3U);

            V::DataCopy(z0, gate + off);
            V::DataCopy(z1, gate + off + 128U);
            V::DataCopy(z2, gate + off + 256U);
            V::DataCopy(z3, gate + off + 384U);
            V::DataCopy(v0, x + off);
            V::DataCopy(v1, x + off + 128U);
            V::DataCopy(v2, x + off + 256U);
            V::DataCopy(v3, x + off + 384U);

            V::Max(z0, z0, negClamp, hm);
            V::Max(z1, z1, negClamp, hm);
            V::Max(z2, z2, negClamp, hm);
            V::Max(z3, z3, negClamp, hm);
            V::Muls(z0, z0, static_cast<half>(-1.0f), hm);
            V::Muls(z1, z1, static_cast<half>(-1.0f), hm);
            V::Muls(z2, z2, static_cast<half>(-1.0f), hm);
            V::Muls(z3, z3, static_cast<half>(-1.0f), hm);
            V::Exp(d0, z0, hm);
            V::Exp(d1, z1, hm);
            V::Exp(d2, z2, hm);
            V::Exp(d3, z3, hm);

            V::Mul(v0, v0, f0, hm);
            V::Mul(v1, v1, f1, hm);
            V::Mul(v2, v2, f2, hm);
            V::Mul(v3, v3, f3, hm);
            V::Mul(v0, v0, scalesH, hm);
            V::Mul(v1, v1, scalesH, hm);
            V::Mul(v2, v2, scalesH, hm);
            V::Mul(v3, v3, scalesH, hm);

            V::Add(d0, d0, oneH, hm);
            V::Add(d1, d1, oneH, hm);
            V::Add(d2, d2, oneH, hm);
            V::Add(d3, d3, oneH, hm);
            vrec(p0, d0, hm, __cce_simd::MODE_ZEROING);
            vrec(p1, d1, hm, __cce_simd::MODE_ZEROING);
            vrec(p2, d2, hm, __cce_simd::MODE_ZEROING);
            vrec(p3, d3, hm, __cce_simd::MODE_ZEROING);

            V::Mul(v0, v0, p0, hm);
            V::Mul(v1, v1, p1, hm);
            V::Mul(v2, v2, p2, hm);
            V::Mul(v3, v3, p3, hm);

            V::DataCopy(x + off, v0, hm);
            V::DataCopy(x + off + 128U, v1, hm);
            V::DataCopy(x + off + 256U, v2, hm);
            V::DataCopy(x + off + 384U, v3, hm);

            V::Abs(a0, v0, hm);
            V::Abs(a1, v1, hm);
            V::Abs(a2, v2, hm);
            V::Abs(a3, v3, hm);
            V::Max(maxH0, maxH0, a0, hm);
            V::Max(maxH1, maxH1, a1, hm);
            V::Max(maxH2, maxH2, a2, hm);
            V::Max(maxH3, maxH3, a3, hm);
        }

        V::Max(maxH0, maxH0, maxH1, hm);
        V::Max(maxH2, maxH2, maxH3, hm);
        V::Max(maxH0, maxH0, maxH2, hm);

        V::RegTensor<float> even, odd, rowScale, epsTiny, oneF, invQ;
        V::Cast<float, half, kEven>(even, maxH0, hm);
        V::Cast<float, half, kOdd>(odd, maxH0, hm);
        V::Max(even, even, odd, fm);
        V::ReduceMax(rowScale, even, fm);
        V::Muls(rowScale, rowScale, 1.0f / 127.0f, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(stepOutBase + row, rowScale, first);
        V::Duplicate(epsTiny, 1e-30f, first);
        V::Max(rowScale, rowScale, epsTiny, first);
        V::Duplicate(oneF, 1.0f, first);
        V::Div(invQ, oneF, rowScale, first);

        V::RegTensor<half> invTmp, invVec;
        V::Cast<half, float, kRound>(invTmp, invQ, first);
        V::Duplicate<half, V::HighLowPart::LOWEST>(invVec, invTmp, hm);

        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

        // Phase 4: 4x unrolled Mul + contiguous store to gate (for hardware vconv_f162s8!)
        for (uint16_t col = 0U; col < static_cast<uint16_t>(kK); col += 512U) {
            V::RegTensor<half> q0, q1, q2, q3;
            V::DataCopy(q0, x + col);
            V::DataCopy(q1, x + col + 128U);
            V::DataCopy(q2, x + col + 256U);
            V::DataCopy(q3, x + col + 384U);
            V::Mul(q0, q0, invVec, hm);
            V::Mul(q1, q1, invVec, hm);
            V::Mul(q2, q2, invVec, hm);
            V::Mul(q3, q3, invVec, hm);
            V::DataCopy(gate + col, q0, hm);
            V::DataCopy(gate + col + 128U, q1, hm);
            V::DataCopy(gate + col + 256U, q2, hm);
            V::DataCopy(gate + col + 384U, q3, hm);
        }
    }
}

// =========================================================================
// Phase B Vector Kernel: 4x RVEC Unrolled In-Place Epilogue (N=128)
// Hardware PIPE_FIX already accumulated all 32 groups directly into acc!
// =========================================================================
__simd_vf__ inline void EpilogueInPlaceN128VF(__ubuf__ half* acc, __ubuf__ half* scaleH,
                                              __ubuf__ half* bias, uint16_t mRows)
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
        V::DataCopy(acc + base, a0, maskH);
        V::DataCopy(acc + base + 128U, a1, maskH);
        V::DataCopy(acc + base + 256U, a2, maskH);
        V::DataCopy(acc + base + 384U, a3, maskH);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * 128U;
        V::RegTensor<half> s0, a0;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(a0, acc + base);
        V::Mul<half>(a0, a0, s0, maskH);
        V::Add<half>(a0, a0, bVec, maskH);
        V::DataCopy(acc + base, a0, maskH);
    }
}

struct SubTileCtx {
    uint32_t m0;
    uint32_t mAct;
    uint32_t n1t;
    uint32_t mFrac;
};

struct PendingL1Out {
    bool active;
    bool waitMte3ToMte1;
    uint32_t m0;
    uint32_t nt;
    uint32_t mAct;
    uint32_t rowOff;
};
} // namespace

class GdnOutFusedW4a8Kernel {
public:
    __aicore__ inline GdnOutFusedW4a8Kernel() = default;

    __aicore__ inline void Init(GM_ADDR recAddr, GM_ADDR zAddr, GM_ADDR gainAddr,
                                GM_ADDR packedX2Addr, GM_ADDR biasAddr, GM_ADDR x2ScaleAddr,
                                GM_ADDR yAddr, const GdnOutFusedW4a8Tiling& plan, uint32_t liveRows)
    {
        m_ = plan.m;
        liveRows_ = MinU(liveRows, m_);
        eps_ = plan.epsilon;

        recGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(recAddr), static_cast<uint64_t>(m_) * kK);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zAddr), static_cast<uint64_t>(m_) * kK);
        gainGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gainAddr), kHeadDim);
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packedX2Addr),
                              static_cast<uint64_t>(kK / kBFracK) * kN1Total * kInt32PerBFrac);
        biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr), kN);
        x2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleAddr),
                                   static_cast<uint64_t>(kGt) * kN);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(m_) * kN);

        constexpr uint32_t kL1CapBytes = 1024U * 1024U;
        constexpr uint32_t kL0ACapBytes = 64U * 1024U;
        constexpr uint32_t kL0BCapBytes = 64U * 1024U;
        constexpr uint32_t kL0CCapBytes = 128U * 1024U;
        constexpr uint32_t kUbCapBytes = 128U * 1024U;
        constexpr uint32_t kPhaseAUbBytes = 81920U;
        static_assert(2U * kASubBytes + kNBanks * kBBankBytes +
                      kNBanks * kSBankElems * sizeof(uint64_t) +
                      6U * kTileElems * sizeof(half) <= kL1CapBytes,
                      "GdnOutFusedW4a8 L1 overflow");
        static_assert(2U * kAL0SlotBytes <= kL0ACapBytes, "GdnOutFusedW4a8 L0A overflow");
        static_assert(2U * kBL0SlotBytes <= kL0BCapBytes, "GdnOutFusedW4a8 L0B overflow");
        static_assert(2U * kTileElems * sizeof(int32_t) <= kL0CCapBytes, "GdnOutFusedW4a8 L0C overflow");
        static_assert(2U * kTileElems * sizeof(half) <= kPhaseAUbBytes, "GdnOutFusedW4a8 acc UB alias overflow");
        static_assert(4U * (kStageBatch * kK) * sizeof(half) + 2U * (kStageBatch * kK) * sizeof(int8_t) <= kPhaseAUbBytes,
                      "GdnOutFusedW4a8 Phase A UB alias overflow");
        static_assert(kPhaseAUbBytes + 2U * (kOutChunkRows * kTileN) * sizeof(half) +
                      kMSuper * sizeof(float) + kMSuper * sizeof(half) + kHeadDim * sizeof(half) +
                      (2U * kTileN) * sizeof(half) + 80U * sizeof(float) <= kUbCapBytes,
                      "GdnOutFusedW4a8 UB overflow");

        // L1: 768 KiB (A) + 96 KiB (3x32K B) + 12 KiB (3x4K S) + 96 KiB (4x24K partialL1_)
        //     + 48 KiB (out0/1L1) = 1020 KiB <= 1024 KiB!
        aBufL1_ = l1_.Alloc<TPosition::A1, int8_t>(2U * kASubBytes);
        bBufL1I32_ = l1_.Alloc<TPosition::B1, int32_t>((kNBanks * kBBankBytes) / sizeof(int32_t));
        bBufL1_ = bBufL1I32_.ReinterpretCast<int8_t>();
        sBufL1U64_ = l1_.Alloc<TPosition::B1, uint64_t>(kNBanks * kSBankElems);
        partialL1_ = l1_.Alloc<TPosition::B1, half>(4U * kTileElems);
        out0L1_ = l1_.Alloc<TPosition::B1, half>(kTileElems);
        out1L1_ = l1_.Alloc<TPosition::B1, half>(kTileElems);

        // L0A: 24 KiB, L0B: 16 KiB, L0C: 96 KiB
        aBufL0_ = l0a_.Alloc<TPosition::A2, int8_t>(2U * kAL0SlotBytes);
        bBufL0_ = l0b_.Alloc<TPosition::B2, int8_t>(2U * kBL0SlotBytes);
        cBufL0_ = l0c_.Alloc<TPosition::CO1, int32_t>(2U * kTileElems);

        // UB: [0..48 KiB) acc0/1Ub_ + [48..80 KiB) pad (aliased with [0..80 KiB) Phase A!)
        //   + [80..88 KiB) double-buffered chunkUb_[0..1] (2x4 KiB) + 2.1875 KiB aux = 90.1875 KiB <= 118 KiB!
        acc0Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems); //  0..24 KiB
        acc1Ub_ = ub_.Alloc<TPosition::VECCALC, half>(kTileElems); // 24..48 KiB
        phaseAPadUb_ = ub_.Alloc<TPosition::VECCALC, int8_t>(81920U - 2U * kTileElems * sizeof(half)); // 48..80 KiB

        // Phase A views [0..80 KiB): 2-row double-buffered rec/z (64 KiB) + 2-row double-buffered xRow (16 KiB)
        // Completely disjoint from chunkUb_[0..1] [80..88 KiB) -> prior super's nt=15 GM store overlaps Phase A!
        LocalMemAllocator<Hardware::UB> ubA;
        recUb_[0] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);   //  0..16 KiB
        recUb_[1] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);   // 16..32 KiB
        zUb_[0] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);     // 32..48 KiB
        zUb_[1] = ubA.Alloc<TPosition::VECCALC, half>(kStageBatch * kK);     // 48..64 KiB
        xRowUb_[0] = ubA.Alloc<TPosition::VECCALC, int8_t>(kStageBatch * kK);// 64..72 KiB
        xRowUb_[1] = ubA.Alloc<TPosition::VECCALC, int8_t>(kStageBatch * kK);// 72..80 KiB

        chunkUb_[0] = ub_.Alloc<TPosition::VECCALC, half>(kOutChunkRows * kTileN); // 80..84 KiB
        chunkUb_[1] = ub_.Alloc<TPosition::VECCALC, half>(kOutChunkRows * kTileN); // 84..88 KiB
        x1ScaleF_ = ub_.Alloc<TPosition::VECCALC, float>(kMSuper);                 // 0.750 KiB
        x1ScaleH_ = ub_.Alloc<TPosition::VECCALC, half>(kMSuper);                  // 0.375 KiB
        gainUb_ = ub_.Alloc<TPosition::VECCALC, half>(kHeadDim);                   // 0.250 KiB
        biasUb_ = ub_.Alloc<TPosition::VECCALC, half>(2U * kTileN);                // 0.500 KiB
        scratchUb_ = ub_.Alloc<TPosition::VECCALC, float>(80U);                    // 0.3125 KiB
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

        // Load gain ONCE at startup
        DataCopy(gainUb_, gainGm_, kHeadDim);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        // Initialize balanced pipeline flags
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); // bias slot 0
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); // bias slot 1

        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0); // acc0Ub_ ready for FIX at g=31
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1); // acc1Ub_ ready for FIX at g=31

        pend_[0] = {false, false, 0U, 0U, 0U, 0U};
        pend_[1] = {false, false, 0U, 0U, 0U, 0U};
        outL1Mte1ToMte3_[0] = false;
        outL1Mte1ToMte3_[1] = false;
        chunkMte3Pending_[0] = false;
        chunkMte3Pending_[1] = false;
        chunkNextSlot_ = 0U;

        const uint32_t numSupers = CeilDivU(liveRows_, kMSuper);
        for (uint32_t superIdx = 0U; superIdx < numSupers; ++superIdx) {
            ProcessSuperBlock(superIdx);
        }

        FlushAllPendingOut();
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (chunkMte3Pending_[s]) {
                Wait01<PIPE_MTE3, PIPE_MTE1>(s);
                chunkMte3Pending_[s] = false;
            }
        }

        // Drain all balanced pipeline flags
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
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
#error "Unsupported NPU architecture for GdnOutFusedW4a8LocalLM"
#endif
    }

private:
    __aicore__ inline void LoadBBank(uint32_t bank, uint32_t nt, uint32_t bInNt)
    {
        Wait012<PIPE_MTE1, PIPE_MTE2>(bank);
        Wait012<PIPE_FIX, PIPE_MTE2>(bank);
        const uint32_t n0 = nt * kTileN;
        const uint32_t t0 = n0 / kBFracN;
        const uint32_t j0 = bInNt * kJBank;
        const uint64_t bSrcBase = (static_cast<uint64_t>(j0) * kN1Total + t0) * kInt32PerBFrac;
        DataCopyExtParams bParams{static_cast<uint16_t>(kJBank), static_cast<uint32_t>(kTCol * kBFracBytes),
                                  static_cast<uint32_t>((kN1Total - kTCol) * kBFracBytes), 0U, 0U};
        DataCopyPad(bBufL1I32_[(bank * kBBankBytes) / sizeof(int32_t)], x2Gm_[bSrcBase], bParams,
                    DataCopyPadExtParams<int32_t>());

        const DataCopyParams sBurst{
            static_cast<uint16_t>(kGBank),
            static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / 32U),
            static_cast<uint16_t>(((kN - kTileN) * sizeof(uint64_t)) / 32U),
            0U,
        };
        DataCopy(sBufL1U64_[bank * kSBankElems],
                 x2ScaleGm_[static_cast<uint64_t>(bInNt * kGBank) * kN + n0], sBurst);

        Set012<PIPE_MTE2, PIPE_MTE1>(bank);
        Set012<PIPE_MTE2, PIPE_FIX>(bank);
    }

    __aicore__ inline void LoadBiasSlot(uint32_t slot, uint32_t nt)
    {
        Wait56<PIPE_V, PIPE_MTE2>(slot);
        DataCopy(biasUb_[slot * kTileN], biasGm_[nt * kTileN], kTileN);
        Set56<PIPE_MTE2, PIPE_V>(slot);
    }

    __aicore__ inline void LoadL1ToL0A(uint32_t l0Slot, uint32_t aL1ByteOff, uint32_t n1t, uint32_t mFrac)
    {
        LocalTensor<int8_t> aL0 = aBufL0_[l0Slot * kAL0SlotBytes];
        const LoadData2DParams ld{0U, static_cast<uint8_t>(n1t), 1U, 0U, static_cast<uint16_t>(kK1PerGroup - 1U),
                                  false, 0U};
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
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf_, fSrc, 1U, 16U, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0_);
    }

    // Hardware PIPE_FIX FP16 L1-accumulation across all kGt=32 groups (g=0..30 in alternating L1 banks, g=31 -> UB).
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
            Wait01<PIPE_MTE3, PIPE_FIX>(slot);
            copy_matrix_cc_to_ub(acc, c, 0, kTileN, mAct, kTileN, mFrac, 0, 0,
                static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false,
                1U, 0, false, false, false);
            Set01<PIPE_FIX, PIPE_V>(slot);
        }
        Set01<PIPE_FIX, PIPE_M>(slot);
    }

    // Lone trailing sub-tile FIX L1-accumulation (guarded by BAR.F on odd g; even g>0 already BAR.F via FBUF load).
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
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
            copy_matrix_cc_to_ub(acc, c, 0, kTileN, mAct, kTileN, mFrac, 0, 0,
                static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false,
                1U, 0, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        }
        Set01<PIPE_FIX, PIPE_M>(cSlot);
    }

    __aicore__ inline void StoreTileY(const LocalTensor<half>& src, uint32_t m0, uint32_t nt, uint32_t mAct)
    {
        constexpr uint16_t kBlockLen = static_cast<uint16_t>((kTileN * sizeof(half)) / 32U); // 8
        constexpr uint16_t kDstStride = static_cast<uint16_t>(((kN - kTileN) * sizeof(half)) / 32U); // 120
        DataCopyParams p{static_cast<uint16_t>(mAct), kBlockLen, 0U, kDstStride};
        DataCopy(yGm_[static_cast<uint64_t>(m0) * kN + nt * kTileN], src, p);
    }

    // Background double-buffered 16-row outL1 -> chunkUb_[0..1] (32 cyc MTE1) -> GM (640 cyc MTE3), ZERO PIPE_V!
    __aicore__ __attribute__((noinline)) void StepPendingOut()
    {
        uint32_t pick = 2U;
        if (pend_[0].active) {
            pick = 0U;
        } else if (pend_[1].active) {
            pick = 1U;
        } else {
            return;
        }
        PendingL1Out& p = pend_[pick];
        if (p.waitMte3ToMte1) {
            Wait56<PIPE_MTE3, PIPE_MTE1>(pick);
            p.waitMte3ToMte1 = false;
        }
        const uint32_t cSlot = chunkNextSlot_;
        chunkNextSlot_ ^= 1U;
        if (chunkMte3Pending_[cSlot]) {
            Wait01<PIPE_MTE3, PIPE_MTE1>(cSlot);
            chunkMte3Pending_[cSlot] = false;
        }
        const uint32_t cnt = MinU(kOutChunkRows, p.mAct - p.rowOff);
        const LocalTensor<half>& srcL1 = (pick == 0U) ? out0L1_ : out1L1_;
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(chunkUb_[cSlot].GetPhyAddr()),
            reinterpret_cast<__cbuf__ void*>(srcL1[p.rowOff * kTileN].GetPhyAddr()),
            0, 1, static_cast<uint16_t>((cnt * kTileN * sizeof(half)) / 32U), 0, 0);
        Set01<PIPE_MTE1, PIPE_MTE3>(cSlot);

        const uint32_t m0Store = p.m0 + p.rowOff;
        const uint32_t ntStore = p.nt;
        p.rowOff += cnt;
        if (p.rowOff >= p.mAct) {
            p.active = false;
            Set56<PIPE_MTE1, PIPE_MTE3>(pick);
            outL1Mte1ToMte3_[pick] = true;
        }

        Wait01<PIPE_MTE1, PIPE_MTE3>(cSlot);
        StoreTileY(chunkUb_[cSlot], m0Store, ntStore, cnt);
        Set01<PIPE_MTE3, PIPE_MTE1>(cSlot);
        chunkMte3Pending_[cSlot] = true;
    }

    __aicore__ inline void FlushPendingOutSlot(uint32_t slot)
    {
        while (pend_[slot].active) {
            StepPendingOut();
        }
        if (outL1Mte1ToMte3_[slot]) {
            Wait56<PIPE_MTE1, PIPE_MTE3>(slot);
            outL1Mte1ToMte3_[slot] = false;
        }
    }

    __aicore__ inline void FlushAllPendingOut()
    {
        while (pend_[0].active || pend_[1].active) {
            StepPendingOut();
        }
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (outL1Mte1ToMte3_[s]) {
                Wait56<PIPE_MTE1, PIPE_MTE3>(s);
                outL1Mte1ToMte3_[s] = false;
            }
        }
    }

    // Phase A: 2-row double-buffered MTE2 streaming + 4x unrolled Norm+Sigmoid+Quant + hardware Cast<int8_t>
    // + direct copy_ubuf_to_cbuf NZ scatter + overlaps prior superblock's final nt=15 GM drain!
    __aicore__ inline void StageQuantizedAToL1(uint32_t m0Base, uint32_t totalRows,
                                               bool reverse, bool needPrevDrain, const SubTileCtx (&ctxs)[2])
    {
        auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t {
            return reverse ? (kNtTotal - 1U - step) : step;
        };

        auto* gainPtr = reinterpret_cast<__ubuf__ half*>(gainUb_.GetPhyAddr());
        auto* scratchPtr = reinterpret_cast<__ubuf__ float*>(scratchUb_.GetPhyAddr());

        // On superIdx > 0, Phase A [0..80 KiB) aliases acc0/acc1; ensure prior V & MTE3(acc0/1->out0/1L1) done!
        if (needPrevDrain) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            // Ensure prior superblock's MTE1 (LoadL1ToL0A) done reading aBufL1_ before Phase A writes aBufL1_!
            set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
        }

        const uint32_t totalSteps = CeilDivU(totalRows, kStageBatch);

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

        auto loadBatch = [&](uint32_t stepIdx) __aicore__ {
            const uint32_t slot = stepIdx & 1U;
            const uint32_t rOff = stepIdx * kStageBatch;
            const uint32_t rows = MinU(kStageBatch, totalRows - rOff);
            const uint64_t gmOff = static_cast<uint64_t>(m0Base + rOff) * kK;
            Wait01<PIPE_V, PIPE_MTE2>(slot);
            DataCopy(recUb_[slot], recGm_[gmOff], rows * kK);
            DataCopy(zUb_[slot], zGm_[gmOff], rows * kK);
            Set01<PIPE_MTE2, PIPE_V>(slot);
        };

        // Prime 2 batches (4 rows) immediately -> 0 MTE2 bubbles!
        loadBatch(0U);
        if (totalSteps > 1U) {
            loadBatch(1U);
        }
        bool bPrimed = false;

        for (uint32_t s = 0U; s < totalSteps; ++s) {
            const uint32_t slot = s & 1U;
            const uint32_t rOff = s * kStageBatch;
            const uint32_t rows = MinU(kStageBatch, totalRows - rOff);

            if ((s + 2U >= totalSteps) && !bPrimed) {
                // All Phase A GM reads queued -> overlap B[0..2] + Bias[0..1] prefetch with final V + MTE3!
                LoadBBank(0U, ntOf(0U), 0U);
                LoadBiasSlot(0U, ntOf(0U));
                LoadBBank(1U, ntOf(0U), 1U);
                LoadBBank(2U, ntOf(0U), 2U);
                LoadBiasSlot(1U, ntOf(1U));
                bPrimed = true;
            }

            Wait01<PIPE_MTE2, PIPE_V>(slot);
            Wait23<PIPE_MTE3, PIPE_V>(slot);

            auto* xPtr = reinterpret_cast<__ubuf__ half*>(recUb_[slot].GetPhyAddr());
            auto* gPtr = reinterpret_cast<__ubuf__ half*>(zUb_[slot].GetPhyAddr());
            auto* stepPtr = reinterpret_cast<__ubuf__ float*>(x1ScaleF_[rOff].GetPhyAddr());
            VF_CALL<ProcessGdnRowsVF>(xPtr, gPtr, gainPtr, stepPtr, scratchPtr, static_cast<uint16_t>(rows), eps_);
            PipeBarrier<PIPE_V>();
            Cast(xRowUb_[slot], zUb_[slot], RoundMode::CAST_RINT, rows * kK);

            Set01<PIPE_V, PIPE_MTE2>(slot);
            if (s + 2U < totalSteps) {
                loadBatch(s + 2U);
            }

            Set23<PIPE_V, PIPE_MTE3>(slot);
            Wait23<PIPE_V, PIPE_MTE3>(slot);
            for (uint32_t rr = 0U; rr < rows; ++rr) {
                const uint32_t rTotal = rOff + rr;
                const uint32_t sub = (rTotal < ctxs[0].mAct) ? 0U : 1U;
                const uint32_t rInSub = (sub == 0U) ? rTotal : (rTotal - ctxs[0].mAct);
                const uint32_t mFrac = ctxs[sub].mFrac;
                copy_ubuf_to_cbuf(
                    reinterpret_cast<__cbuf__ void*>(aBufL1_[sub * kASubBytes + rInSub * 32U].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ void*>(xRowUb_[slot][rr * kK].GetPhyAddr()),
                    0, static_cast<uint16_t>(kK1Total), 1U, 0U, static_cast<uint16_t>(mFrac - 1U));
            }
            Set23<PIPE_MTE3, PIPE_V>(slot);

            // Overlap prior superblock's final nt=15 outL1 -> GM drain inside Phase A!
            if (pend_[0].active || pend_[1].active) {
                StepPendingOut();
            }
        }

        if (!bPrimed) {
            LoadBBank(0U, ntOf(0U), 0U);
            LoadBiasSlot(0U, ntOf(0U));
            LoadBBank(1U, ntOf(0U), 1U);
            LoadBBank(2U, ntOf(0U), 2U);
            LoadBiasSlot(1U, ntOf(1U));
        }

        PipeBarrier<PIPE_V>();
        Cast(x1ScaleH_, x1ScaleF_, RoundMode::CAST_RINT, totalRows);
        PipeBarrier<PIPE_V>();

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

        // Ensure ALL UB->L1 aBufL1_ writes are visible to MTE1 before GEMM starts
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        // Ensure Phase A V & MTE3 reads of [0..80 KiB) finish before Phase B FIX writes UB
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7);
    }

    __aicore__ inline void ProcessSuperBlock(uint32_t superIdx)
    {
        const uint32_t m0Base = superIdx * kMSuper;
        const uint32_t totalRows = MinU(kMSuper, liveRows_ - m0Base);
        const bool reverse = (superIdx & 1U) != 0U;

        // Balanced pair split for tail superblocks (e.g. 128 -> 64+64!)
        SubTileCtx ctxs[2] = {};
        uint32_t subCount = 1U;
        if (totalRows <= kTM) {
            const uint32_t n1t0 = CeilDivU(totalRows, kAFracM);
            ctxs[0] = {m0Base, totalRows, n1t0, n1t0 * kAFracM};
        } else {
            subCount = 2U;
            const uint32_t mAct0 = (totalRows == kMSuper)
                ? kTM
                : MinU(kTM, CeilDivU(CeilDivU(totalRows, 2U), kAFracM) * kAFracM);
            const uint32_t mAct1 = totalRows - mAct0;
            const uint32_t n1t0 = CeilDivU(mAct0, kAFracM);
            const uint32_t n1t1 = CeilDivU(mAct1, kAFracM);
            ctxs[0] = {m0Base, mAct0, n1t0, n1t0 * kAFracM};
            ctxs[1] = {m0Base + mAct0, mAct1, n1t1, n1t1 * kAFracM};
        }
        const bool isPaired = (subCount == 2U);

        StageQuantizedAToL1(m0Base, totalRows, reverse, (superIdx > 0U), ctxs);

        auto ntOf = [&](uint32_t step) __aicore__ -> uint32_t {
            return reverse ? (kNtTotal - 1U - step) : step;
        };

        auto* acc0Ptr = reinterpret_cast<__ubuf__ half*>(acc0Ub_.GetPhyAddr());
        auto* acc1Ptr = reinterpret_cast<__ubuf__ half*>(acc1Ub_.GetPhyAddr());

        for (uint32_t step = 0U; step < kNtTotal; ++step) {
            const uint32_t nt = ntOf(step);
            const uint32_t bBaseIdx = kBanksPerNt * step;
            const uint32_t bank0 = bBaseIdx % kNBanks;
            const uint32_t biasSlot = step & 1U;
            auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasUb_[biasSlot * kTileN].GetPhyAddr());

            Wait012<PIPE_MTE2, PIPE_MTE1>(bank0);
            Wait012<PIPE_MTE2, PIPE_FIX>(bank0);

            if (isPaired) {
                const SubTileCtx& ctx0 = ctxs[0];
                const SubTileCtx& ctx1 = ctxs[1];
                auto* sc0Ptr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[0U].GetPhyAddr());
                auto* sc1Ptr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[ctx0.mAct].GetPhyAddr());

                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                LoadL1ToL0A(0U, 0U, ctx0.n1t, ctx0.mFrac);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                LoadL1ToL0B(0U, bank0 * kBBankBytes);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                LoadL1ToL0A(1U, kASubBytes, ctx1.n1t, ctx1.mFrac);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

                #pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < kGt; ++g) {
                    const uint32_t bSlot = g & 1U;
                    const uint32_t nextBSlot = bSlot ^ 1U;
                    const uint32_t bInNt = g >> 2U;
                    const uint32_t gInB = g & 3U;
                    const uint32_t curIdx = bBaseIdx + bInNt;
                    const uint32_t curBank = curIdx % kNBanks;

                    // --- sub0 MMAD ---
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    EmitMmad(0U, bSlot, 0U, ctx0.mFrac);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                    if (g + 1U < kGt) {
                        const uint32_t ng = g + 1U;
                        const uint32_t nbInNt = ng >> 2U;
                        const uint32_t ngInB = ng & 3U;
                        const uint32_t nBank = (bBaseIdx + nbInNt) % kNBanks;
                        if (ngInB == 0U) {
                            Wait012<PIPE_MTE2, PIPE_MTE1>(nBank);
                        }
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        LoadL1ToL0A(0U, ng * kGroupK * ctx0.mFrac, ctx0.n1t, ctx0.mFrac);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                        LoadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                        Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                    }

                    if (gInB == 3U) {
                        Set012<PIPE_MTE1, PIPE_MTE2>(curBank);
                    }

                    // --- sub0 FIX (4 FIXes per 1 MOV_L1_TO_FB, hardware L1 accumulation g=0..30, UB write g=31!) ---
                    if ((gInB == 0U) && (bInNt > 0U)) {
                        Wait012<PIPE_MTE2, PIPE_FIX>(curBank);
                    }
                    if ((g & 1U) == 0U) {
                        LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                    } else {
                        set_fpc(fpcSlot1_);
                    }
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    AccumulateGroup<0U>(g, ctx0.mAct, ctx0.mFrac, acc0Ptr);

                    // --- sub1 MMAD (reuses L0B[bSlot]!) ---
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    EmitMmad(1U, bSlot, 1U, ctx1.mFrac);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    Set23<PIPE_M, PIPE_MTE1>(bSlot);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                    if (g + 1U < kGt) {
                        const uint32_t ng = g + 1U;
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        LoadL1ToL0A(1U, kASubBytes + ng * kGroupK * ctx1.mFrac, ctx1.n1t, ctx1.mFrac);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    }

                    // --- sub1 FIX (ZERO MOV_L1_TO_FB!) ---
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                    AccumulateGroup<1U>(g, ctx1.mAct, ctx1.mFrac, acc1Ptr);

                    if (gInB == 3U) {
                        Set012<PIPE_FIX, PIPE_MTE2>(curBank);
                        const uint32_t ni = curIdx + kNBanks;
                        if (ni < kTotalBanks) {
                            LoadBBank(curBank, ntOf(ni / kBanksPerNt), ni % kBanksPerNt);
                        }
                    }

                    // ZERO PIPE_V during g=0..30! Evenly pace outL1 -> GM drain across even g=0..30!
                    if (g < kGt - 1U) {
                        if (((g & 1U) == 0U) && (pend_[0].active || pend_[1].active)) {
                            StepPendingOut();
                        }
                    } else {
                        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                        Wait56<PIPE_MTE2, PIPE_V>(biasSlot);
                        VF_CALL<EpilogueInPlaceN128VF>(acc0Ptr, sc0Ptr, biasPtr, static_cast<uint16_t>(ctx0.mAct));
                        FlushPendingOutSlot(0U);
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        copy_ubuf_to_cbuf(
                            reinterpret_cast<__cbuf__ void*>(out0L1_.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ void*>(acc0Ub_.GetPhyAddr()),
                            0, 1, static_cast<uint16_t>((ctx0.mAct * kTileN * sizeof(half)) / 32U), 0, 0);
                        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                        pend_[0] = {true, true, ctx0.m0, nt, ctx0.mAct, 0U};
                    }
                }

                // Epilogue(sub1) -> out1L1_ (192 cyc UB->L1 -> ZERO MTE3->FIX stall!)
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                VF_CALL<EpilogueInPlaceN128VF>(acc1Ptr, sc1Ptr, biasPtr, static_cast<uint16_t>(ctx1.mAct));
                Set56<PIPE_V, PIPE_MTE2>(biasSlot);
                if (step + 2U < kNtTotal) {
                    LoadBiasSlot(biasSlot, ntOf(step + 2U));
                }
                FlushPendingOutSlot(1U);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                copy_ubuf_to_cbuf(
                    reinterpret_cast<__cbuf__ void*>(out1L1_.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ void*>(acc1Ub_.GetPhyAddr()),
                    0, 1, static_cast<uint16_t>((ctx1.mAct * kTileN * sizeof(half)) / 32U), 0, 0);
                set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
                pend_[1] = {true, true, ctx1.m0, nt, ctx1.mAct, 0U};
            } else {
                // Lone trailing sub-tile (subCount == 1, mAct <= 96)
                const SubTileCtx& ctx = ctxs[0];
                auto* scPtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[0U].GetPhyAddr());

                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                LoadL1ToL0A(0U, 0U, ctx.n1t, ctx.mFrac);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                LoadL1ToL0B(0U, bank0 * kBBankBytes);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

                #pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < kGt; ++g) {
                    const uint32_t slot = g & 1U;
                    const uint32_t nextSlot = slot ^ 1U;
                    const uint32_t bInNt = g >> 2U;
                    const uint32_t gInB = g & 3U;
                    const uint32_t curIdx = bBaseIdx + bInNt;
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
                        const uint32_t nbInNt = ng >> 2U;
                        const uint32_t ngInB = ng & 3U;
                        const uint32_t nBank = (bBaseIdx + nbInNt) % kNBanks;
                        if (ngInB == 0U) {
                            Wait012<PIPE_MTE2, PIPE_MTE1>(nBank);
                        }
                        Wait01<PIPE_M, PIPE_MTE1>(nextSlot);
                        LoadL1ToL0A(nextSlot, ng * kGroupK * ctx.mFrac, ctx.n1t, ctx.mFrac);
                        Set01<PIPE_MTE1, PIPE_M>(nextSlot);
                        Wait23<PIPE_M, PIPE_MTE1>(nextSlot);
                        LoadL1ToL0B(nextSlot, nBank * kBBankBytes + ngInB * kJPerGroup * kTCol * kBFracBytes);
                        Set23<PIPE_MTE1, PIPE_M>(nextSlot);
                    }

                    if (gInB == 3U) {
                        Set012<PIPE_MTE1, PIPE_MTE2>(curBank);
                    }

                    if ((gInB == 0U) && (bInNt > 0U)) {
                        Wait012<PIPE_MTE2, PIPE_FIX>(curBank);
                    }
                    if ((g & 1U) == 0U) {
                        LoadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                    } else {
                        set_fpc(fpcSlot1_);
                    }
                    Wait01<PIPE_M, PIPE_FIX>(slot);
                    AccumulateSingle(g, slot, ctx.mAct, ctx.mFrac, acc0Ptr);

                    if (gInB == 3U) {
                        Set012<PIPE_FIX, PIPE_MTE2>(curBank);
                        const uint32_t ni = curIdx + kNBanks;
                        if (ni < kTotalBanks) {
                            LoadBBank(curBank, ntOf(ni / kBanksPerNt), ni % kBanksPerNt);
                        }
                    }

                    if ((g < kGt - 1U) && ((g & 1U) == 0U) && (pend_[0].active || pend_[1].active)) {
                        StepPendingOut();
                    }
                }

                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                Wait56<PIPE_MTE2, PIPE_V>(biasSlot);
                VF_CALL<EpilogueInPlaceN128VF>(acc0Ptr, scPtr, biasPtr, static_cast<uint16_t>(ctx.mAct));
                Set56<PIPE_V, PIPE_MTE2>(biasSlot);
                if (step + 2U < kNtTotal) {
                    LoadBiasSlot(biasSlot, ntOf(step + 2U));
                }
                FlushPendingOutSlot(0U);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_cbuf(
                    reinterpret_cast<__cbuf__ void*>(out0L1_.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ void*>(acc0Ub_.GetPhyAddr()),
                    0, 1, static_cast<uint16_t>((ctx.mAct * kTileN * sizeof(half)) / 32U), 0, 0);
                set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                pend_[0] = {true, true, ctx.m0, nt, ctx.mAct, 0U};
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
        uint32_t row = liveRows_;
        while (row < m_) {
            const uint32_t batch = MinU(4U, m_ - row);
            DataCopy(yGm_[static_cast<uint64_t>(row) * kN], acc0Ub_, batch * kN);
            row += batch;
        }
        PipeBarrier<PIPE_MTE3>();
    }

    GlobalTensor<half> recGm_, zGm_, gainGm_, biasGm_, yGm_;
    GlobalTensor<int32_t> x2Gm_;
    GlobalTensor<uint64_t> x2ScaleGm_;

    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;
    LocalMemAllocator<Hardware::UB> ub_;

    LocalTensor<int8_t> aBufL1_;
    LocalTensor<int32_t> bBufL1I32_;
    LocalTensor<int8_t> bBufL1_;
    LocalTensor<uint64_t> sBufL1U64_;
    LocalTensor<half> partialL1_;
    LocalTensor<half> out0L1_, out1L1_;
    LocalTensor<int8_t> aBufL0_;
    LocalTensor<int8_t> bBufL0_;
    LocalTensor<int32_t> cBufL0_;

    LocalTensor<half> acc0Ub_, acc1Ub_;
    LocalTensor<int8_t> phaseAPadUb_;
    LocalTensor<half> recUb_[2], zUb_[2];
    LocalTensor<int8_t> xRowUb_[2];
    LocalTensor<half> chunkUb_[2];
    LocalTensor<float> x1ScaleF_;
    LocalTensor<half> x1ScaleH_;
    LocalTensor<half> gainUb_;
    LocalTensor<half> biasUb_;
    LocalTensor<float> scratchUb_;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint64_t fpcSlot0_ = 0ULL;
    uint64_t fpcSlot1_ = 0ULL;
#endif

    uint32_t m_ = 0U;
    uint32_t liveRows_ = 0U;
    float eps_ = 1e-6f;

    PendingL1Out pend_[2] = {};
    bool outL1Mte1ToMte3_[2] = {false, false};
    bool chunkMte3Pending_[2] = {false, false};
    uint32_t chunkNextSlot_ = 0U;
};

extern "C" __global__ __aicore__ void gdn_out_fused_w4a8_local_lm(
    GM_ADDR recurrent, GM_ADDR z, GM_ADDR gain,
    GM_ADDR packedX2, GM_ADDR bias, GM_ADDR x2Scale, GM_ADDR lastLiveRow,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GdnOutFusedW4a8Tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) ||
        (recurrent == nullptr) || (z == nullptr) || (gain == nullptr) ||
        (packedX2 == nullptr) || (bias == nullptr) || (x2Scale == nullptr) ||
        (lastLiveRow == nullptr) || (y == nullptr)) {
        return;
    }
    if ((plan.m < 64U) || (plan.m > 8192U) || ((plan.m % 64U) != 0U) ||
        (plan.n != kN) || (plan.k != kK) || (plan.groupSize != kGroupK)) {
        return;
    }
    const int32_t last = ReadLastLiveRow(lastLiveRow);
    if ((last < 0) || (static_cast<uint32_t>(last) >= plan.m)) {
        return;
    }
    GdnOutFusedW4a8Kernel kernel;
    kernel.Init(recurrent, z, gain, packedX2, bias, x2Scale, y, plan, static_cast<uint32_t>(last) + 1U);
    kernel.Process();
}
