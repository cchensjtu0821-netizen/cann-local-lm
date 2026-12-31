// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_a8_quant.h"
#include "qwen4_hc_common.h"
#include "qwen4_hc_projection_cube.h"
#include "qwen4_hc_residual.h"
#include "qwen4_rms_norm.h"

namespace mhc_decode_nz {
using namespace AscendC;
using namespace qwen4_hc;

constexpr uint32_t MAX_NARROW_ROWS = 4U;

// Prefill-identical pack_w_down_nz layout: [32 K-tiles, 69632] FP16
//   w0: [16 k16, 9 n16, 16, 16] (cols 0..143)
//   w1: [16 k16, 8 n16, 16, 16] (cols 144..255 + inject 0..15)
constexpr uint32_t DOWN_KTILES = 32U;
constexpr uint32_t DOWN_KTILE = 256U;
constexpr uint32_t DOWN_KSUB = 32U;
constexpr uint32_t DOWN_SUBS = DOWN_KTILE / DOWN_KSUB;         // 8
constexpr uint32_t DOWN_TOTAL_STEPS = DOWN_KTILES * DOWN_SUBS; // 256
constexpr uint32_t DOWN_N0 = 144U;
constexpr uint32_t DOWN_N1 = 128U;
constexpr uint32_t DOWN_W0_TILE = DOWN_KTILE * DOWN_N0;            // 36864
constexpr uint32_t DOWN_W1_TILE = DOWN_KTILE * DOWN_N1;            // 32768
constexpr uint32_t DOWN_KTILE_ELEMS = DOWN_W0_TILE + DOWN_W1_TILE; // 69632 (136 KiB)
constexpr uint32_t DOWN_BSTEP0 = DOWN_KSUB * DOWN_N0;              // 4608 (9 KiB)
constexpr uint32_t DOWN_BSTEP1 = DOWN_KSUB * DOWN_N1;              // 4096 (8 KiB)
constexpr uint32_t DOWN_ASTEP = kFractal * DOWN_KSUB;              // 512 (1 KiB)
constexpr uint32_t DOWN_B1_SLOTS = 5U;

// Prefill-identical pack_w_up_ninner_fp16 layout: [512, 256, 16] FP16
//   5 strips {448, 448, 448, 448, 256} x 4 streams, each block [16 k16, strip_n16, 16, 16]
constexpr uint32_t UP_NUM_STRIPS = 5U;
constexpr uint32_t UP_BLOCKS = UP_NUM_STRIPS * kStreams; // 20
constexpr uint32_t UP_NWIDE = 448U;
constexpr uint32_t UP_NTAIL = 256U;
constexpr uint32_t UP_KSUB = 32U;
constexpr uint32_t UP_KSTEPS = kRank / UP_KSUB;             // 8
constexpr uint32_t UP_WIDE_BLK_ELEMS = kRank * UP_NWIDE;    // 114688 (224 KiB)
constexpr uint32_t UP_TAIL_BLK_ELEMS = kRank * UP_NTAIL;    // 65536 (128 KiB)
constexpr uint32_t UP_WIDE_STEP_ELEMS = UP_KSUB * UP_NWIDE; // 14336 (28 KiB)
constexpr uint32_t UP_TAIL_STEP_ELEMS = UP_KSUB * UP_NTAIL; // 8192 (16 KiB)
constexpr uint32_t UP_B1_SLOTS = 4U;

// Local memory static byte offsets (0 TPipe -> 0 reg-WAIT / 0 reg-SET).
// L1 (1024 KiB):
constexpr uint32_t kOffA1Act = 0U;                                                // 8 KiB
constexpr uint32_t kOffA1Norm = kFractal * kRank * sizeof(half);                  // 8 KiB -> 264 KiB
constexpr uint32_t kOffB1Down = kOffA1Norm + kFractal * kResidual * sizeof(half); // 264 KiB -> 944 KiB
constexpr uint32_t kOffB1Up = kOffA1Norm; // 8 KiB -> 904 KiB (reuses a1Norm + b1Down after Stage 2 MTE1 finishes)
static_assert(kOffB1Down + DOWN_B1_SLOTS * DOWN_KTILE_ELEMS * sizeof(half) <= 1024U * 1024U, "L1 down overflow");
static_assert(kOffB1Up + UP_B1_SLOTS * UP_WIDE_BLK_ELEMS * sizeof(half) <= 1024U * 1024U, "L1 up overflow");

// L0A (64 KiB), L0B (64 KiB), L0C (128 KiB):
constexpr uint32_t kL0AElems = kFractal * kRank;       // 4096 halfs (8 KiB)
constexpr uint32_t kL0BSlotElems = UP_WIDE_STEP_ELEMS; // 14336 halfs (28 KiB)
constexpr uint32_t kL0CSlotElems = 16384U;             // 32 KiB per slot (2 slots = 64 KiB <= 128 KiB)
static_assert(2U * kL0BSlotElems * sizeof(half) <= 64U * 1024U, "L0B overflow");
static_assert(2U * kL0CSlotElems * sizeof(half) <= 128U * 1024U, "L0C overflow");

// UB (128 KiB, all 256B-aligned):
constexpr uint32_t kOffUbNorm = 0U;                                          // 64 KiB (4 * 8192 half)
constexpr uint32_t kOffUbLayer = MAX_NARROW_ROWS * kResidual * sizeof(half); // 64..80 KiB (4 * 2048 half)
// Stage 1 overlay:
constexpr uint32_t kOffUbGain = kOffUbLayer + MAX_NARROW_ROWS * kHidden * sizeof(half); // 80..96 KiB
constexpr uint32_t kOffUbGateIn = kOffUbGain + kResidual * sizeof(half);                // 96..96.25 KiB
constexpr uint32_t kOffUbFloatGate = kOffUbGateIn + 256U;                               // 96.25..96.5 KiB
static_assert(kOffUbFloatGate + MAX_NARROW_ROWS * kGateStride * sizeof(float) <= 128U * 1024U, "UB stage1 overflow");
// Stage 2/3/4 overlay:
constexpr uint32_t kUbUpSlotElems = 1920U;            // 3840 B (256B-aligned, >= 4 * 448 = 1792 halfs)
constexpr uint32_t kOffUbUp = kOffUbGain;             // 80..87.5 KiB (2 * 3840 B)
constexpr uint32_t kOffUbDown0 = kOffUbUp;            // 80..81.25 KiB (4 * 144 = 576 halfs = 1152 B)
constexpr uint32_t kOffUbDown1 = kOffUbDown0 + 1280U; // 81.25..82.25 KiB (4 * 128 = 512 halfs = 1024 B)
constexpr uint32_t kOffUbAcc = kOffUbUp + 2U * kUbUpSlotElems * sizeof(half); // 87.5..94.5 KiB (4 * 448 float)
constexpr uint32_t kOffUbProb = kOffUbAcc + MAX_NARROW_ROWS * UP_NWIDE * sizeof(float); // 94.5..96.25 KiB
constexpr uint32_t kOffUbProd = kOffUbProb + UP_NWIDE * sizeof(float);                  // 96.25..98 KiB
static_assert(kOffUbProd + UP_NWIDE * sizeof(float) <= 128U * 1024U, "UB stage4 overflow");
// Stage 5 overlay (non-aliased at [98..107.25 KiB] <= 118 KiB so partial AbsMax overlaps Stage 4):
constexpr uint32_t kOffUbQHalf = kOffUbProd + UP_NWIDE * sizeof(float);        // 98..102 KiB (2048 half)
constexpr uint32_t kOffUbQCode = kOffUbQHalf + kHidden * sizeof(half);         // 102..106 KiB (2 * 2048 int8)
constexpr uint32_t kOffUbQScale = kOffUbQCode + 2U * kHidden * sizeof(int8_t); // 106..106.25 KiB
constexpr uint32_t kOffUbPartialMax = kOffUbQScale + 256U;                     // 106.25..107.25 KiB (4 * 64 float)
static_assert(kOffUbPartialMax + MAX_NARROW_ROWS * kLanes * sizeof(float) <= 118U * 1024U, "UB stage5 overflow");

constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
constexpr uint64_t kConv16 = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(kFractal);

__aicore__ inline uint64_t MakeCcToUbGeom(uint32_t mRows, uint32_t nCols)
{
    return (static_cast<uint64_t>(nCols) << 32U) | (static_cast<uint64_t>(mRows) << 16U) |
           (static_cast<uint64_t>(nCols) << 4U);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncEv0()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncEv6()
{
    set_flag(Src, Dst, EVENT_ID6);
    wait_flag(Src, Dst, EVENT_ID6);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv03(uint32_t s)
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
__aicore__ inline void WaitEv03(uint32_t s)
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
__aicore__ inline void SetEv04(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (s == 3U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else {
        set_flag(Src, Dst, EVENT_ID4);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv04(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (s == 3U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else {
        wait_flag(Src, Dst, EVENT_ID4);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv67(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv67(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}

__aicore__ inline void CopyWDownKTile(LocalTensor<half> b1Down, const GlobalTensor<half>& downGm, uint32_t kt)
{
    const uint32_t ring = kt % DOWN_B1_SLOTS;
    DataCopy(b1Down[ring * DOWN_KTILE_ELEMS], downGm[static_cast<uint64_t>(kt) * DOWN_KTILE_ELEMS],
             DataCopyParams{17U, 256U, 0U, 0U});
    SetEv04<PIPE_MTE2, PIPE_MTE1>(ring);
}

__aicore__ inline void CopyWUpBlock0Early(LocalTensor<half> b1Up, const GlobalTensor<half>& upGm)
{
    DataCopy(b1Up[0U], upGm[0U], DataCopyParams{28U, 256U, 0U, 0U});
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
}

__aicore__ inline void CopyWUpBlock(LocalTensor<half> b1Up, const GlobalTensor<half>& upGm, uint32_t blk)
{
    const uint32_t ring = blk & 3U;
    if (blk < 16U) {
        DataCopy(b1Up[ring * UP_WIDE_BLK_ELEMS], upGm[static_cast<uint64_t>(blk) * UP_WIDE_BLK_ELEMS],
                 DataCopyParams{28U, 256U, 0U, 0U});
    } else {
        const uint64_t gmOff = 16ULL * UP_WIDE_BLK_ELEMS + static_cast<uint64_t>(blk - 16U) * UP_TAIL_BLK_ELEMS;
        DataCopy(b1Up[ring * UP_WIDE_BLK_ELEMS], upGm[gmOff], DataCopyParams{16U, 256U, 0U, 0U});
    }
    SetEv03<PIPE_MTE2, PIPE_MTE1>(ring);
}

__simd_callee__ inline void SiluQuarterSlice(__ubuf__ half* p, V::MaskReg mask)
{
    V::RegTensor<float> scaled;
    V::RegTensor<float> sig;
    Load(scaled, p, mask);
    V::Muls(scaled, scaled, 1.0f / kStreams, mask);
    RoundHalf(scaled, mask);
    Sigmoid(sig, scaled, mask);
    V::Mul(scaled, scaled, sig, mask);
    Store(p, scaled, mask);
}

__aicore__ inline void ApplySiluDownRow(LocalTensor<half> down0Row, LocalTensor<half> down1Row)
{
    auto* p0 = reinterpret_cast<__ubuf__ half*>(down0Row.GetPhyAddr());
    auto* p1 = reinterpret_cast<__ubuf__ half*>(down1Row.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto m64 = V::CreateMask<float>();
        auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
        auto m16 = V::CreateMask<float, V::MaskPattern::VL16>();
        SiluQuarterSlice(p0 + 0U, m64);
        SiluQuarterSlice(p0 + 64U, m64);
        SiluQuarterSlice(p0 + 128U, m16);
        SiluQuarterSlice(p1 + 0U, m64);
        SiluQuarterSlice(p1 + 64U, m32);
        SiluQuarterSlice(p1 + 96U, m16);
    }
}

template <uint32_t Width>
__aicore__ inline void SigmoidFp32(LocalTensor<float> value, LocalTensor<half> logits, float scale)
{
    Cast(value, logits, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Muls(value, value, -scale, Width);
    PipeBarrier<PIPE_V>();
    Exp(value, value, Width);
    PipeBarrier<PIPE_V>();
    Adds(value, value, 1.0f, Width);
    PipeBarrier<PIPE_V>();
    Reciprocal(value, value, Width);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ApplyGatesRow(LocalTensor<half> gateUb)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(gateUb.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto gateMask = V::CreateMask<float, V::MaskPattern::VL16>();
        V::RegTensor<float> gateValues;
        V::RegTensor<float> gateSigmoid;
        Load(gateValues, x, gateMask);
        V::Muls(gateValues, gateValues, 1.0f / kStreams, gateMask);
        RoundHalf(gateValues, gateMask);
        Sigmoid(gateSigmoid, gateValues, gateMask);
        RoundHalf(gateSigmoid, gateMask);
        V::Muls(gateSigmoid, gateSigmoid, 2.0f, gateMask);
        Store(x, gateSigmoid, gateMask);
    }
}

template <bool ResetAcc>
__aicore__ inline void AccumStreamSliceT(LocalTensor<half> normSlice, LocalTensor<half> upSlice,
                                         LocalTensor<float> accUb, uint16_t width)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(normSlice.GetPhyAddr());
    auto* u = reinterpret_cast<__ubuf__ half*>(upSlice.GetPhyAddr());
    auto* acc = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
    const uint16_t step = static_cast<uint16_t>(kLanes);
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        for (uint16_t c = 0U; c < width; c += step) {
            V::RegTensor<float> xVal;
            V::RegTensor<float> upVal;
            V::RegTensor<float> prob;
            Load(xVal, x + c, full);
            Load(upVal, u + c, full);
            Sigmoid(prob, upVal, full);
            RoundHalf(prob, full);
            V::Mul(xVal, xVal, prob, full);
            RoundHalf(xVal, full);
            if constexpr (ResetAcc) {
                V::DataCopy(acc + c, xVal, full);
            } else {
                V::RegTensor<float> sumVal;
                V::DataCopy(sumVal, acc + c);
                V::Add(sumVal, sumVal, xVal, full);
                V::DataCopy(acc + c, sumVal, full);
            }
        }
    }
}

__aicore__ inline void AccumStreamSlice(LocalTensor<half> normSlice, LocalTensor<half> upSlice,
                                        LocalTensor<float> accUb, uint32_t width, bool resetAcc)
{
    const uint16_t w16 = static_cast<uint16_t>(width);
    if (resetAcc) {
        AccumStreamSliceT<true>(normSlice, upSlice, accUb, w16);
    } else {
        AccumStreamSliceT<false>(normSlice, upSlice, accUb, w16);
    }
}

__aicore__ inline void StoreMixedSlice(LocalTensor<half> mixedSlice, LocalTensor<float> accUb, uint32_t width)
{
    auto* out = reinterpret_cast<__ubuf__ half*>(mixedSlice.GetPhyAddr());
    auto* acc = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
    const uint16_t w16 = static_cast<uint16_t>(width);
    const uint16_t step = static_cast<uint16_t>(kLanes);
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        for (uint16_t c = 0U; c < w16; c += step) {
            V::RegTensor<float> val;
            V::DataCopy(val, acc + c);
            V::Muls(val, val, 1.0f / kStreams, full);
            Store(out + c, val, full);
        }
    }
}

// Exact 0-ULP bit-identical prefix AbsMax reduction over cols [0 .. 1792) matching qwen4_a8::QuantizeRow<2048>.
__simd_vf__ inline void AbsMaxPrefix1792VF(__ubuf__ half* row, __ubuf__ float* maxOut)
{
    auto all = V::CreateMask<float>();
    V::RegTensor<float> maximum;
    V::Duplicate(maximum, 0.0f, all);
    for (uint16_t col = 0U; col < 4U * UP_NWIDE; col += static_cast<uint16_t>(kLanes)) {
        V::RegTensor<float> value;
        Load(value, row + col, all);
        V::Abs(value, value, all);
        V::Max(maximum, maximum, value, all);
    }
    V::DataCopy(maxOut, maximum, all);
}

// Exact 0-ULP bit-identical completion of qwen4_a8::QuantizeRow<2048> starting from AbsMaxPrefix1792VF.
__simd_vf__ inline void QuantizeRowFromPrefix1792VF(__ubuf__ half* row, __ubuf__ float* maxPrefix, __ubuf__ half* out,
                                                    __ubuf__ float* step)
{
    auto all = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();
    V::RegTensor<float> maximum;
    V::RegTensor<float> reduced;
    V::RegTensor<float> factor;
    V::DataCopy(maximum, maxPrefix);
    for (uint16_t col = 4U * UP_NWIDE; col < static_cast<uint16_t>(kHidden); col += static_cast<uint16_t>(kLanes)) {
        V::RegTensor<float> value;
        Load(value, row + col, all);
        V::Abs(value, value, all);
        V::Max(maximum, maximum, value, all);
    }
    V::ReduceMax(reduced, maximum, all);
    V::Muls(reduced, reduced, 1.0f / 127.0f, first);
    V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(step, reduced, first);
    V::Duplicate(factor, reduced, all);
    V::Maxs(factor, factor, 1e-30f, all);
    V::RegTensor<float> ones;
    V::RegTensor<float> invFactor;
    V::Duplicate(ones, 1.0f, all);
    V::Div(invFactor, ones, factor, all);
    for (uint16_t col = 0U; col < static_cast<uint16_t>(kHidden); col += static_cast<uint16_t>(2U * kLanes)) {
        V::RegTensor<float> v0;
        V::RegTensor<float> v1;
        V::RegTensor<int16_t> i0;
        V::RegTensor<int16_t> i1;
        V::RegTensor<half> r0;
        V::RegTensor<half> r1;
        Load(v0, row + col, all);
        Load(v1, row + col + kLanes, all);
        V::Mul(v0, v0, invFactor, all);
        V::Mul(v1, v1, invFactor, all);
        V::Cast<int16_t, float, qwen4_a8::kInt16>(i0, v0, all);
        V::Cast<int16_t, float, qwen4_a8::kInt16>(i1, v1, all);
        V::Cast<half, int16_t, qwen4_a8::kHalfInteger>(r0, i0, all);
        V::Cast<half, int16_t, qwen4_a8::kHalfInteger>(r1, i1, all);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(out + col, r0, all);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(out + col + kLanes, r1, all);
    }
}
} // namespace mhc_decode_nz
