// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "mhc_add_rms_norm_down_inject_tiling.h"

#include <cstdint>

using namespace AscendC;

namespace {
namespace Reg = MicroAPI;

constexpr uint32_t kMaxRows = 8192U;
constexpr uint32_t kRowAlign = 32U;
constexpr uint32_t kChannels = 2048U;
constexpr uint32_t kStreams = 4U;
constexpr uint32_t kWidth = kStreams * kChannels;       // 8192
constexpr uint32_t kGateStride = 16U;
constexpr uint32_t kActDim = 256U;
constexpr uint32_t kLanesF32 = 64U;
constexpr uint32_t kLanesF16 = 128U;
constexpr uint32_t kGateChunkRows = 64U;
constexpr float kInvChan = 1.0f / 2048.0f;

// HcDown272 V6 geometry (0 B weight change, 0 BAR.F, 0 reg-form WAIT_FLAG!):
//   - kAKTile = 512 (1024 B burst/row â€” preserves full strided normGm Nd2Nz bandwidth!).
//   - kMaxTileRows = 240 (15*16): 35 tiles @ 8K, L0C = 127.5 KiB <= 128 KiB.
//   - kPinnedKT = 3 (3 x 136 KiB = 408 KiB pinned) + 2 x 68 KiB half-KTile B stream (136 KiB)
//     + 2 x 240 KiB aL1 (480 KiB) = 1024 KiB == 1024 KiB EXACT!
//   - Overlaps HcGates (~25K cyc/tile) with next tile's aL1[0,1] + bStream[0,1] (616 KiB MTE2)!
constexpr uint32_t kKTile = 256U;
constexpr uint32_t kAKTile = 512U;
constexpr uint32_t kKStep = 32U;
constexpr uint32_t kStepsPerKTile = kKTile / kKStep;    // 8
constexpr uint32_t kBSubSteps = 4U;                     // 128 K-cols per streaming B half-tile
constexpr uint32_t kStepsPerASub = kAKTile / kKStep;    // 16
constexpr uint32_t kKTiles = kWidth / kKTile;           // 32
constexpr uint32_t kATiles = kWidth / kAKTile;          // 16
constexpr uint32_t kN0 = 144U;
constexpr uint32_t kN1 = 128U;
constexpr uint32_t kN = kN0 + kN1;                      // 272
constexpr uint32_t kFractal = 16U;
constexpr uint32_t kFracElems = kFractal * kFractal;    // 256
constexpr uint32_t kBTile = kN * kKTile;                // 69632 halfs (136 KiB)
constexpr uint32_t kBStep0 = kN0 * kKStep;              // 4608 halfs (9 KiB)
constexpr uint32_t kBStep1 = kN1 * kKStep;              // 4096 halfs (8 KiB)
constexpr uint32_t kBStepTotal = kN * kKStep;           // 8704 halfs (17 KiB)
constexpr uint32_t kBSub0Elems = kBSubSteps * kBStep0;  // 18432 halfs (36 KiB)
constexpr uint32_t kBSub1Elems = kBSubSteps * kBStep1;  // 16384 halfs (32 KiB)
constexpr uint32_t kBSubElems = kBSub0Elems + kBSub1Elems; // 34816 halfs (68 KiB)
constexpr uint32_t kMaxTileRows = 240U;
constexpr uint32_t kPinnedKT = 3U;
constexpr uint32_t kUnpinnedBSubs = (kKTiles - kPinnedKT) * 2U; // 58 half-tiles
constexpr uint32_t kAL1SlotElems = kMaxTileRows * kAKTile; // 122880 halfs (240 KiB)

// Static on-chip byte offsets (0 TPipe -> 0 reg-form WAIT_FLAG, 0 PIPE_ALL):
// L1 (1024 KiB max; used = 408 + 136 + 480 = 1024 KiB exact!):
constexpr uint32_t kOffBPinL1 = 0U;                                   // 408 KiB (3 x 136 KiB)
constexpr uint32_t kOffBStrL1 = kPinnedKT * kBTile * 2U;              // 136 KiB (2 x 68 KiB)
constexpr uint32_t kOffAL1    = kOffBStrL1 + 2U * kBSubElems * 2U;    // 480 KiB (2 x 240 KiB)
static_assert(kOffAL1 + 2U * kAL1SlotElems * 2U <= 1024U * 1024U, "L1 overflow");

// L0A (64 KiB max; used = 30 KiB), L0B (64 KiB max; used = 34 KiB), L0C (128 KiB max; used = 127.5 KiB):
constexpr uint32_t kL0ASlotElems = kMaxTileRows * kKStep;             // 7680 halfs (15 KiB)
static_assert(2U * kL0ASlotElems * 2U <= 64U * 1024U, "L0A overflow");
static_assert(2U * kBStepTotal * 2U <= 64U * 1024U, "L0B overflow");
static_assert(kMaxTileRows * kN * 2U <= 128U * 1024U, "L0C overflow");

// UB (128 KiB max; used = 122.25 KiB, all 256B-aligned):
constexpr uint32_t kOffGainUb = 0U;                                // 32.00 KiB (8192 float, even/odd deinterleaved)
constexpr uint32_t kOffGateUb = kWidth * sizeof(float);            //  2.00 KiB (64 x 16 half)
constexpr uint32_t kOffStatsUb = kOffGateUb + kGateChunkRows * kGateStride * 2U; // 0.25 KiB (64 float)
constexpr uint32_t kOffWorkUb = kOffStatsUb + 256U;                // 88.00 KiB work area
constexpr uint32_t kOffResUb = kOffWorkUb;                         // 48 KiB (3 x 16 KiB)
constexpr uint32_t kOffNormUb = kOffResUb + 3U * kWidth * 2U;      // 32 KiB (2 x 16 KiB)
constexpr uint32_t kOffDelUb = kOffNormUb + 2U * kWidth * 2U;      //  8 KiB (2 x 4 KiB)
static_assert(kOffDelUb + 2U * kChannels * 2U <= 128U * 1024U, "UB overflow (wbNorm)");

constexpr uint32_t kGateBatch = 32U;
constexpr uint32_t kGbSlotBytes = 36864U;                          // 36 KiB per slot (2 x 36 = 72 KiB <= 88 KiB)
constexpr uint32_t kGbSlotElems = kGbSlotBytes / 2U;               // 18432 halfs
constexpr uint32_t kGbProj0Off = 0U;                               // 32 x 144 = 4608 halfs (9 KiB)
constexpr uint32_t kGbProj1Off = kGateBatch * kN0;                 // 32 x 128 = 4096 halfs (8 KiB)
constexpr uint32_t kGbActOff = kGbProj1Off + kGateBatch * kN1;     // 32 x 256 = 8192 halfs (16 KiB)
constexpr uint32_t kGbGateOff = kGbActOff + kGateBatch * kActDim;  // 32 x 16  =  512 halfs (1 KiB)
static_assert(kGbGateOff + kGateBatch * kGateStride <= kGbSlotElems, "HcGates slot overflow");
static_assert(kOffWorkUb + 2U * kGbSlotBytes <= 128U * 1024U, "UB overflow (HcGates)");

constexpr uint64_t kNoQuantNz2Nd =
    uint64_t{0x800U} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2U);

constexpr Reg::CastTrait kExpand{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_NONE};
constexpr Reg::CastTrait kRound{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_RINT};
constexpr Reg::CastTrait kEvenH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr Reg::CastTrait kOddH2F{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};
constexpr Reg::CastTrait kEvenF2H{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::CAST_RINT};
constexpr Reg::CastTrait kOddF2H{Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};

// Compile-time immediate flag helpers (0 register-form WAIT_FLAG!).
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID0); } else { set_flag(Src, Dst, EVENT_ID1); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID0); } else { wait_flag(Src, Dst, EVENT_ID1); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv012(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID0); }
    else if (s == 1U) { set_flag(Src, Dst, EVENT_ID1); }
    else { set_flag(Src, Dst, EVENT_ID2); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv012(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID0); }
    else if (s == 1U) { wait_flag(Src, Dst, EVENT_ID1); }
    else { wait_flag(Src, Dst, EVENT_ID2); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv23(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID2); } else { set_flag(Src, Dst, EVENT_ID3); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv23(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID2); } else { wait_flag(Src, Dst, EVENT_ID3); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv34(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID3); } else { set_flag(Src, Dst, EVENT_ID4); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv34(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID3); } else { wait_flag(Src, Dst, EVENT_ID4); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv56(uint32_t s)
{
    if (s == 0U) { set_flag(Src, Dst, EVENT_ID5); } else { set_flag(Src, Dst, EVENT_ID6); }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv56(uint32_t s)
{
    if (s == 0U) { wait_flag(Src, Dst, EVENT_ID5); } else { wait_flag(Src, Dst, EVENT_ID6); }
}

template <class T>
__aicore__ inline void CopyContig2D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t elems)
{
    const uint16_t blocks = static_cast<uint16_t>((elems * sizeof(T)) / 32U);
    DataCopy(dst, src, DataCopyParams{1U, blocks, 0U, 0U});
}

template <class T>
__aicore__ inline void CopyContig2D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t elems)
{
    const uint16_t blocks = static_cast<uint16_t>((elems * sizeof(T)) / 32U);
    DataCopy(dst, src, DataCopyParams{1U, blocks, 0U, 0U});
}

// Silicon-safe W_down full K-tile load (for pinned tiles 0..2): 17 x 256 blocks (blockLen=256 < 4096).
__aicore__ inline void CopyWDownKTile(LocalTensor<half> dst, GlobalTensor<half> src)
{
    DataCopy(dst, src, DataCopyParams{17U, 256U, 0U, 0U});
}

// Silicon-safe W_down half K-tile load (68 KiB: 36 KiB N0 + 32 KiB N1, blockLen <= 1152 < 4096).
__aicore__ inline void CopyWDownHalfTile(LocalTensor<half> dst, GlobalTensor<half>& wDownGm,
                                         uint32_t kt, uint32_t halfIdx)
{
    const uint64_t base = static_cast<uint64_t>(kt) * kBTile;
    CopyContig2D(dst[0U], wDownGm[base + static_cast<uint64_t>(halfIdx) * kBSub0Elems], kBSub0Elems);
    CopyContig2D(dst[kBSub0Elems],
                 wDownGm[base + kKTile * kN0 + static_cast<uint64_t>(halfIdx) * kBSub1Elems], kBSub1Elems);
}

__simd_callee__ inline void LoadHalfF32(Reg::RegTensor<float>& v, __ubuf__ half* p, Reg::MaskReg m)
{
    Reg::RegTensor<half> raw;
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(raw, p);
    Reg::Cast<float, half, kExpand>(v, raw, m);
}

__simd_callee__ inline void StoreHalfF32(__ubuf__ half* p, Reg::RegTensor<float>& v, Reg::MaskReg m)
{
    Reg::RegTensor<half> enc;
    Reg::Cast<half, float, kRound>(enc, v, m);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(p, enc, m);
}

__simd_callee__ inline void RefineInverse(Reg::RegTensor<float>& inverse, Reg::RegTensor<float>& mean,
                                          Reg::RegTensor<float>& ones, Reg::MaskReg mask)
{
    Reg::RegTensor<float> reciprocal;
    Reg::RegTensor<float> root;
    Reg::RegTensor<float> correction;
    Reg::RegTensor<float> product;
    Reg::RegTensor<float> residual;
    Reg::RegTensor<float> negative;
    Reg::Div(reciprocal, ones, mean, mask);
    Reg::Sqrt(root, reciprocal, mask);
    Reg::Muls(product, mean, -0.5f, mask);
    Reg::Mul(product, product, root, mask);
    Reg::Duplicate(correction, 1.5f, mask);
    Reg::Mula(correction, product, root, mask);
    Reg::Mul(inverse, root, correction, mask);
    Reg::Duplicate(residual, 1.0f, mask);
    Reg::Muls(negative, mean, -1.0f, mask);
    Reg::Mula(residual, negative, reciprocal, mask);
    Reg::Muls(negative, inverse, -1.0f, mask);
    Reg::Mula(reciprocal, negative, inverse, mask);
    Reg::Mula(residual, mean, reciprocal, mask);
    Reg::Mul(residual, residual, inverse, mask);
    Reg::Duplicate(correction, 0.5f, mask);
    Reg::Mula(inverse, residual, correction, mask);
}

__simd_vf__ inline void WidenAddOneGainVF(__ubuf__ float* dstGain, __ubuf__ half* srcGain)
{
    auto maskF = Reg::CreateMask<float>();
    auto maskH = Reg::CreateMask<half>();
    for (uint16_t c = 0U; c < kWidth; c += kLanesF16) {
        Reg::RegTensor<half> gh;
        Reg::RegTensor<float> gE;
        Reg::RegTensor<float> gO;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, srcGain + c);
        Reg::Cast<float, half, kEvenH2F>(gE, gh, maskH);
        Reg::Cast<float, half, kOddH2F>(gO, gh, maskH);
        Reg::Adds(gE, gE, 1.0f, maskF);
        Reg::Adds(gO, gO, 1.0f, maskF);
        Reg::StoreAlign(dstGain + c, gE, maskF);
        Reg::StoreAlign(dstGain + c + kLanesF32, gO, maskF);
    }
}

__simd_callee__ inline void ScaleNormPass2Packed(__ubuf__ half* normDst, __ubuf__ half* resSrc,
                                                 __ubuf__ float* gainSrc, Reg::RegTensor<float>& invBrc,
                                                 Reg::MaskReg maskF, Reg::MaskReg maskH, Reg::MaskReg evenMaskH)
{
    for (uint16_t c = 0U; c < kChannels; c += 2U * kLanesF16) {
        Reg::RegTensor<half> h0, h1, h0E, h0O, h1E, h1O;
        Reg::RegTensor<float> e0, o0, e1, o1;
        Reg::RegTensor<float> ge0, go0, ge1, go1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h0, resSrc + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h1, resSrc + c + kLanesF16);
        Reg::LoadAlign(ge0, gainSrc + c + 0U);
        Reg::LoadAlign(go0, gainSrc + c + 64U);
        Reg::LoadAlign(ge1, gainSrc + c + 128U);
        Reg::LoadAlign(go1, gainSrc + c + 192U);
        Reg::Cast<float, half, kEvenH2F>(e0, h0, maskH);
        Reg::Cast<float, half, kOddH2F>(o0, h0, maskH);
        Reg::Cast<float, half, kEvenH2F>(e1, h1, maskH);
        Reg::Cast<float, half, kOddH2F>(o1, h1, maskH);
        Reg::Mul(e0, e0, invBrc, maskF);
        Reg::Mul(o0, o0, invBrc, maskF);
        Reg::Mul(e1, e1, invBrc, maskF);
        Reg::Mul(o1, o1, invBrc, maskF);
        Reg::Mul(e0, e0, ge0, maskF);
        Reg::Mul(o0, o0, go0, maskF);
        Reg::Mul(e1, e1, ge1, maskF);
        Reg::Mul(o1, o1, go1, maskF);
        Reg::Cast<half, float, kEvenF2H>(h0E, e0, maskF);
        Reg::Cast<half, float, kOddF2H>(h0O, o0, maskF);
        Reg::Cast<half, float, kEvenF2H>(h1E, e1, maskF);
        Reg::Cast<half, float, kOddF2H>(h1O, o1, maskF);
        Reg::Select(h0, h0E, h0O, evenMaskH);
        Reg::Select(h1, h1E, h1O, evenMaskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(normDst + c, h0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(normDst + c + kLanesF16, h1, maskH);
    }
}

__simd_vf__ inline void ResWbHcNormRowVF(__ubuf__ half* resRow, __ubuf__ half* normRow, __ubuf__ half* delPtr,
                                         __ubuf__ float* gain, __ubuf__ half* gateRow, __ubuf__ float* stats,
                                         float epsilon)
{
    auto maskF = Reg::CreateMask<float>();
    auto maskH = Reg::CreateMask<half>();
    auto vl1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto vl4 = Reg::CreateMask<float, Reg::MaskPattern::VL4>();

    Reg::RegTensor<half> g0, g1, g2, g3;
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g0, gateRow + 0U);
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g1, gateRow + 1U);
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g2, gateRow + 2U);
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g3, gateRow + 3U);

    Reg::RegTensor<float> s0E, s0O, s1E, s1O, s2E, s2O, s3E, s3O;
    Reg::Duplicate(s0E, 0.0f, maskF);
    Reg::Duplicate(s0O, 0.0f, maskF);
    Reg::Duplicate(s1E, 0.0f, maskF);
    Reg::Duplicate(s1O, 0.0f, maskF);
    Reg::Duplicate(s2E, 0.0f, maskF);
    Reg::Duplicate(s2O, 0.0f, maskF);
    Reg::Duplicate(s3E, 0.0f, maskF);
    Reg::Duplicate(s3O, 0.0f, maskF);

    for (uint16_t c = 0U; c < kChannels; c += kLanesF16) {
        Reg::RegTensor<half> dh, r0, r1, r2, r3, t0, t1, t2, t3;
        Reg::RegTensor<float> xE, xO;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(dh, delPtr + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r0, resRow + 0U * kChannels + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r1, resRow + 1U * kChannels + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r2, resRow + 2U * kChannels + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r3, resRow + 3U * kChannels + c);
        Reg::Mul(t0, dh, g0, maskH);
        Reg::Mul(t1, dh, g1, maskH);
        Reg::Mul(t2, dh, g2, maskH);
        Reg::Mul(t3, dh, g3, maskH);
        Reg::Add(r0, r0, t0, maskH);
        Reg::Add(r1, r1, t1, maskH);
        Reg::Add(r2, r2, t2, maskH);
        Reg::Add(r3, r3, t3, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 0U * kChannels + c, r0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 1U * kChannels + c, r1, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 2U * kChannels + c, r2, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 3U * kChannels + c, r3, maskH);

        Reg::Cast<float, half, kEvenH2F>(xE, r0, maskH);
        Reg::Cast<float, half, kOddH2F>(xO, r0, maskH);
        Reg::Mula(s0E, xE, xE, maskF);
        Reg::Mula(s0O, xO, xO, maskF);

        Reg::Cast<float, half, kEvenH2F>(xE, r1, maskH);
        Reg::Cast<float, half, kOddH2F>(xO, r1, maskH);
        Reg::Mula(s1E, xE, xE, maskF);
        Reg::Mula(s1O, xO, xO, maskF);

        Reg::Cast<float, half, kEvenH2F>(xE, r2, maskH);
        Reg::Cast<float, half, kOddH2F>(xO, r2, maskH);
        Reg::Mula(s2E, xE, xE, maskF);
        Reg::Mula(s2O, xO, xO, maskF);

        Reg::Cast<float, half, kEvenH2F>(xE, r3, maskH);
        Reg::Cast<float, half, kOddH2F>(xO, r3, maskH);
        Reg::Mula(s3E, xE, xE, maskF);
        Reg::Mula(s3O, xO, xO, maskF);
    }

    Reg::Add(s0E, s0E, s0O, maskF);
    Reg::Add(s1E, s1E, s1O, maskF);
    Reg::Add(s2E, s2E, s2O, maskF);
    Reg::Add(s3E, s3E, s3O, maskF);
    Reg::ReduceSum(s0O, s0E, maskF);
    Reg::ReduceSum(s1O, s1E, maskF);
    Reg::ReduceSum(s2O, s2E, maskF);
    Reg::ReduceSum(s3O, s3E, maskF);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 0U, s0O, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 1U, s1O, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 2U, s2O, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 3U, s3O, vl1);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> mean4, ones4, inv4;
    Reg::LoadAlign(mean4, stats);
    Reg::Muls(mean4, mean4, kInvChan, vl4);
    Reg::Adds(mean4, mean4, epsilon, vl4);
    Reg::Duplicate(ones4, 1.0f, vl4);
    RefineInverse(inv4, mean4, ones4, vl4);
    Reg::StoreAlign(stats, inv4, vl4);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<int16_t> ar, oneI16, zeroI16;
    Reg::MaskReg evenMaskH;
    Reg::Arange(ar, int16_t(0));
    Reg::Duplicate(oneI16, int16_t(1), maskH);
    Reg::Duplicate(zeroI16, int16_t(0), maskH);
    Reg::And(ar, ar, oneI16, maskH);
    Reg::Compare<int16_t, CMPMODE::EQ>(evenMaskH, ar, zeroI16, maskH);

    for (uint32_t s = 0U; s < kStreams; ++s) {
        const uint32_t off = s * kChannels;
        Reg::RegTensor<float> invBrc;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invBrc, stats + s);
        ScaleNormPass2Packed(normRow + off, resRow + off, gain + off, invBrc, maskF, maskH, evenMaskH);
    }
}

__simd_vf__ inline void HcNormOnlyRowVF(__ubuf__ half* xRow, __ubuf__ half* normRow,
                                        __ubuf__ float* gain, __ubuf__ float* stats, float epsilon)
{
    auto maskF = Reg::CreateMask<float>();
    auto maskH = Reg::CreateMask<half>();
    auto vl1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto vl4 = Reg::CreateMask<float, Reg::MaskPattern::VL4>();

    for (uint32_t s = 0U; s < kStreams; ++s) {
        const uint32_t off = s * kChannels;
        Reg::RegTensor<float> s0, s1, s2, s3;
        Reg::Duplicate(s0, 0.0f, maskF);
        Reg::Duplicate(s1, 0.0f, maskF);
        Reg::Duplicate(s2, 0.0f, maskF);
        Reg::Duplicate(s3, 0.0f, maskF);
        for (uint16_t c = 0U; c < kChannels; c += 2U * kLanesF16) {
            Reg::RegTensor<half> h0, h1;
            Reg::RegTensor<float> e0, o0, e1, o1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h0, xRow + off + c);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h1, xRow + off + c + kLanesF16);
            Reg::Cast<float, half, kEvenH2F>(e0, h0, maskH);
            Reg::Cast<float, half, kOddH2F>(o0, h0, maskH);
            Reg::Cast<float, half, kEvenH2F>(e1, h1, maskH);
            Reg::Cast<float, half, kOddH2F>(o1, h1, maskH);
            Reg::Mula(s0, e0, e0, maskF);
            Reg::Mula(s1, o0, o0, maskF);
            Reg::Mula(s2, e1, e1, maskF);
            Reg::Mula(s3, o1, o1, maskF);
        }
        Reg::Add(s0, s0, s1, maskF);
        Reg::Add(s2, s2, s3, maskF);
        Reg::Add(s0, s0, s2, maskF);
        Reg::ReduceSum(s1, s0, maskF);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + s, s1, vl1);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> mean4, ones4, inv4;
    Reg::LoadAlign(mean4, stats);
    Reg::Muls(mean4, mean4, kInvChan, vl4);
    Reg::Adds(mean4, mean4, epsilon, vl4);
    Reg::Duplicate(ones4, 1.0f, vl4);
    RefineInverse(inv4, mean4, ones4, vl4);
    Reg::StoreAlign(stats, inv4, vl4);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<int16_t> ar, oneI16, zeroI16;
    Reg::MaskReg evenMaskH;
    Reg::Arange(ar, int16_t(0));
    Reg::Duplicate(oneI16, int16_t(1), maskH);
    Reg::Duplicate(zeroI16, int16_t(0), maskH);
    Reg::And(ar, ar, oneI16, maskH);
    Reg::Compare<int16_t, CMPMODE::EQ>(evenMaskH, ar, zeroI16, maskH);

    for (uint32_t s = 0U; s < kStreams; ++s) {
        const uint32_t off = s * kChannels;
        Reg::RegTensor<float> invBrc;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invBrc, stats + s);
        ScaleNormPass2Packed(normRow + off, xRow + off, gain + off, invBrc, maskF, maskH, evenMaskH);
    }
}

__simd_callee__ inline void SiluQuarterF32(__ubuf__ half* dst, __ubuf__ half* src, Reg::MaskReg m)
{
    Reg::RegTensor<float> d;
    Reg::RegTensor<float> e;
    Reg::RegTensor<half> h;
    LoadHalfF32(d, src, m);
    Reg::Muls(d, d, 0.25f, m);
    Reg::Cast<half, float, kRound>(h, d, m);
    Reg::Cast<float, half, kExpand>(d, h, m);
    Reg::Muls(e, d, -1.0f, m);
    Reg::Mins(e, e, 80.0f, m);
    Reg::Exp(e, e, m);
    Reg::Adds(e, e, 1.0f, m);
    Reg::Div(d, d, e, m);
    StoreHalfF32(dst, d, m);
}

__simd_vf__ inline void HcGatesBatchSlotVF(__ubuf__ half* slotBase, uint32_t batchRows)
{
    __ubuf__ half* proj0 = slotBase + kGbProj0Off;
    __ubuf__ half* proj1 = slotBase + kGbProj1Off;
    __ubuf__ half* actOut = slotBase + kGbActOff;
    __ubuf__ half* gateOut = slotBase + kGbGateOff;
    auto m64 = Reg::CreateMask<float>();
    uint32_t c16 = 16U;
    auto m16 = Reg::UpdateMask<float>(c16);
    uint32_t c48 = 48U;
    auto m48 = Reg::UpdateMask<float>(c48);
    uint32_t c4 = 4U;
    auto m4 = Reg::UpdateMask<float>(c4);
    Reg::RegTensor<float> ones;
    Reg::RegTensor<float> zeros;
    Reg::Duplicate(ones, 1.0f, m4);
    Reg::Duplicate(zeros, 0.0f, m16);
    for (uint32_t r = 0U; r < batchRows; ++r) {
        __ubuf__ half* p0 = proj0 + r * kN0;
        __ubuf__ half* p1 = proj1 + r * kN1;
        __ubuf__ half* aOut = actOut + r * kActDim;
        SiluQuarterF32(aOut + 0U, p0 + 0U, m64);
        SiluQuarterF32(aOut + 64U, p0 + 64U, m64);
        SiluQuarterF32(aOut + 128U, p0 + 128U, m16);
        SiluQuarterF32(aOut + 144U, p1 + 0U, m64);
        SiluQuarterF32(aOut + 208U, p1 + 64U, m48);
        Reg::RegTensor<float> g;
        Reg::RegTensor<float> e;
        Reg::RegTensor<half> h;
        Reg::RegTensor<half> enc;
        LoadHalfF32(g, p1 + 112U, m4);
        Reg::Muls(g, g, 0.25f, m4);
        Reg::Cast<half, float, kRound>(h, g, m4);
        Reg::Cast<float, half, kExpand>(g, h, m4);
        Reg::Muls(e, g, -1.0f, m4);
        Reg::Mins(e, e, 80.0f, m4);
        Reg::Exp(e, e, m4);
        Reg::Adds(e, e, 1.0f, m4);
        Reg::Div(g, ones, e, m4);
        Reg::Cast<half, float, kRound>(h, g, m4);
        Reg::Cast<float, half, kExpand>(g, h, m4);
        Reg::Muls(g, g, 2.0f, m4);
        Reg::Select(g, g, zeros, m4);
        Reg::Cast<half, float, kRound>(enc, g, m16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gateOut + r * kGateStride, enc, m16);
    }
}

template <bool Residual>
__aicore__ inline void RunWbHcNdg(GM_ADDR resAddr, GM_ADDR gainAddr, GM_ADDR wDownAddr, GM_ADDR liveAddr,
                                  GM_ADDR delAddr, GM_ADDR prevGatesAddr, GM_ADDR updAddr, GM_ADDR normAddr,
                                  GM_ADDR actAddr, GM_ADDR postGatesAddr, uint32_t totalRows, float epsilon)
{
    GlobalTensor<half> resGm;
    GlobalTensor<half> delGm;
    GlobalTensor<half> prevGatesGm;
    GlobalTensor<half> gainGm;
    GlobalTensor<half> wDownGm;
    GlobalTensor<half> updGm;
    GlobalTensor<half> normGm;
    GlobalTensor<half> actGm;
    GlobalTensor<half> postGatesGm;

    const uint64_t totalRows64 = static_cast<uint64_t>(totalRows);
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(resAddr), totalRows64 * kWidth);
    if constexpr (Residual) {
        delGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delAddr), totalRows64 * kChannels);
        prevGatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(prevGatesAddr), totalRows64 * kGateStride);
        updGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(updAddr), totalRows64 * kWidth);
    } else {
        static_cast<void>(delAddr);
        static_cast<void>(prevGatesAddr);
        static_cast<void>(updAddr);
    }
    gainGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gainAddr), kWidth);
    wDownGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wDownAddr), static_cast<uint64_t>(kKTiles) * kBTile);
    normGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(normAddr), totalRows64 * kWidth);
    actGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(actAddr), totalRows64 * kActDim);
    postGatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(postGatesAddr), totalRows64 * kGateStride);

    // Static local memory views (0 TPipe -> 0 reg-form WAIT_FLAG!).
    LocalTensor<float> gainScrUb(TPosition::VECCALC, kOffGainUb, kWidth);
    LocalTensor<half> prevGSub(TPosition::VECCALC, kOffGateUb, kGateChunkRows * kGateStride);
    LocalTensor<float> statsUb(TPosition::VECCALC, kOffStatsUb, 64U);
    LocalTensor<half> resUb(TPosition::VECCALC, kOffResUb, 3U * kWidth);
    LocalTensor<half> normUb(TPosition::VECCALC, kOffNormUb, 2U * kWidth);
    LocalTensor<half> delUb(TPosition::VECCALC, kOffDelUb, 2U * kChannels);
    LocalTensor<half> workUb(TPosition::VECCALC, kOffWorkUb, 2U * kGbSlotElems);
    LocalTensor<int32_t> liveUb(TPosition::VECCALC, kOffStatsUb, 8U);

    LocalTensor<half> bPinL1(TPosition::B1, kOffBPinL1, kPinnedKT * kBTile);
    LocalTensor<half> bStrL1(TPosition::B1, kOffBStrL1, 2U * kBSubElems);
    LocalTensor<half> aL1(TPosition::A1, kOffAL1, 2U * kAL1SlotElems);
    LocalTensor<half> l0A(TPosition::A2, 0U, 2U * kL0ASlotElems);
    LocalTensor<half> l0B(TPosition::B2, 0U, 2U * kBStepTotal);
    LocalTensor<half> l0C(TPosition::CO1, 0U, kMaxTileRows * kN);

    set_loop3_para(1ULL);

    GlobalTensor<int32_t> liveRowGm;
    liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(liveAddr), 1U);
    DataCopyPad(liveUb, liveRowGm,
                DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const int32_t last = liveUb.GetValue(0);
    const uint32_t liveRows = ((last >= 0) && (static_cast<uint32_t>(last) < totalRows))
        ? (static_cast<uint32_t>(last) + 1U)
        : totalRows;
    const uint32_t activeAligned = ((liveRows + kRowAlign - 1U) / kRowAlign) * kRowAlign;
    const uint32_t activeRows = (activeAligned < totalRows) ? activeAligned : totalRows;

    CopyContig2D(resUb[0U], gainGm, kWidth);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    bool pinnedWaitDone = false;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    VF_CALL<WidenAddOneGainVF>(reinterpret_cast<__ubuf__ float*>(gainScrUb.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ half*>(resUb[0U].GetPhyAddr()));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    PipeBarrier<PIPE_V>();

    uint32_t loadedGateBase = 0xFFFFFFFFU;
    bool resMte3Busy[3] = {false, false, false};
    bool normMte3Busy[2] = {false, false};
    bool delVBusy[2] = {false, false};
    uint32_t wbIdx = 0U;

    auto ensureGateChunk = [&](uint32_t row) __aicore__ {
        if constexpr (!Residual) {
            return;
        }
        const uint32_t gBase = row & ~(kGateChunkRows - 1U);
        if (gBase == loadedGateBase) {
            return;
        }
        if (loadedGateBase != 0xFFFFFFFFU) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        }
        const uint32_t gCount = (activeRows - gBase < kGateChunkRows) ? (activeRows - gBase) : kGateChunkRows;
        CopyContig2D(prevGSub, prevGatesGm[static_cast<uint64_t>(gBase) * kGateStride], gCount * kGateStride);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        loadedGateBase = gBase;
    };

    auto prefetchWbRow = [&](uint32_t row, uint32_t idx) __aicore__ {
        const uint32_t rSl = idx % 3U;
        const uint32_t dSl = idx & 1U;
        if (resMte3Busy[rSl]) {
            WaitEv012<PIPE_MTE3, PIPE_MTE2>(rSl);
            resMte3Busy[rSl] = false;
        }
        if (delVBusy[dSl]) {
            WaitEv56<PIPE_V, PIPE_MTE2>(dSl);
            delVBusy[dSl] = false;
        }
        if constexpr (Residual) {
            CopyContig2D(delUb[dSl * kChannels], delGm[static_cast<uint64_t>(row) * kChannels], kChannels);
        }
        CopyContig2D(resUb[rSl * kWidth], resGm[static_cast<uint64_t>(row) * kWidth], kWidth);
        SetEv56<PIPE_MTE2, PIPE_V>(dSl);
    };

    auto computeEmitWbRow = [&](uint32_t row, uint32_t idx) __aicore__ {
        const uint32_t rSl = idx % 3U;
        const uint32_t dSl = idx & 1U;
        ensureGateChunk(row);
        WaitEv56<PIPE_MTE2, PIPE_V>(dSl);
        if (normMte3Busy[dSl]) {
            WaitEv56<PIPE_MTE3, PIPE_V>(dSl);
            normMte3Busy[dSl] = false;
        }

        auto* rPtr = reinterpret_cast<__ubuf__ half*>(resUb[rSl * kWidth].GetPhyAddr());
        auto* nPtr = reinterpret_cast<__ubuf__ half*>(normUb[dSl * kWidth].GetPhyAddr());
        auto* gPtr = reinterpret_cast<__ubuf__ float*>(gainScrUb.GetPhyAddr());
        auto* stPtr = reinterpret_cast<__ubuf__ float*>(statsUb.GetPhyAddr());
        if constexpr (Residual) {
            auto* dPtr = reinterpret_cast<__ubuf__ half*>(delUb[dSl * kChannels].GetPhyAddr());
            const uint32_t local = row - loadedGateBase;
            auto* gtPtr = reinterpret_cast<__ubuf__ half*>(prevGSub[local * kGateStride].GetPhyAddr());
            VF_CALL<ResWbHcNormRowVF>(rPtr, nPtr, dPtr, gPtr, gtPtr, stPtr, epsilon);
        } else {
            VF_CALL<HcNormOnlyRowVF>(rPtr, nPtr, gPtr, stPtr, epsilon);
        }

        SetEv56<PIPE_V, PIPE_MTE2>(dSl);
        delVBusy[dSl] = true;

        SetEv56<PIPE_V, PIPE_MTE3>(dSl);
        WaitEv56<PIPE_V, PIPE_MTE3>(dSl);
        if constexpr (Residual) {
            CopyContig2D(updGm[static_cast<uint64_t>(row) * kWidth], resUb[rSl * kWidth], kWidth);
            SetEv012<PIPE_MTE3, PIPE_MTE2>(rSl);
            resMte3Busy[rSl] = true;
        }
        CopyContig2D(normGm[static_cast<uint64_t>(row) * kWidth], normUb[dSl * kWidth], kWidth);
        SetEv56<PIPE_MTE3, PIPE_V>(dSl);
        normMte3Busy[dSl] = true;
    };

    auto wbNormBatch = [&](uint32_t startRow, uint32_t count, bool loadPinnedW) __aicore__ {
        if (count == 0U) {
            return;
        }
        ensureGateChunk(startRow);
        prefetchWbRow(startRow, wbIdx);
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t row = startRow + i;
            if (i + 1U < count) {
                prefetchWbRow(row + 1U, wbIdx + 1U);
            }
            if (loadPinnedW && (i < kPinnedKT)) {
                CopyWDownKTile(bPinL1[i * kBTile], wDownGm[static_cast<uint64_t>(i) * kBTile]);
                if (i + 1U == kPinnedKT) {
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
                }
            }
            computeEmitWbRow(row, wbIdx);
            ++wbIdx;
        }
    };

    auto drainWbNorm = [&]() __aicore__ {
        for (uint32_t rSl = 0U; rSl < 3U; ++rSl) {
            if (resMte3Busy[rSl]) {
                WaitEv012<PIPE_MTE3, PIPE_MTE2>(rSl);
                resMte3Busy[rSl] = false;
            }
        }
        for (uint32_t dSl = 0U; dSl < 2U; ++dSl) {
            if (normMte3Busy[dSl]) {
                WaitEv56<PIPE_MTE3, PIPE_V>(dSl);
                normMte3Busy[dSl] = false;
            }
            if (delVBusy[dSl]) {
                WaitEv56<PIPE_V, PIPE_MTE2>(dSl);
                delVBusy[dSl] = false;
            }
        }
    };

    auto prefetchASub = [&](uint32_t row, uint32_t m, uint32_t kaGlob, uint32_t aSlot) __aicore__ {
        Nd2NzParams ndA{};
        ndA.ndNum = 1U;
        ndA.nValue = static_cast<uint16_t>(m);
        ndA.dValue = static_cast<uint16_t>(kAKTile);
        ndA.srcDValue = static_cast<uint16_t>(kWidth);
        ndA.dstNzC0Stride = static_cast<uint16_t>(m);
        ndA.dstNzNStride = 1U;
        DataCopy(aL1[aSlot * kAL1SlotElems],
                 normGm[static_cast<uint64_t>(row) * kWidth + static_cast<uint64_t>(kaGlob) * kAKTile], ndA);
        SetEv01<PIPE_MTE2, PIPE_MTE1>(aSlot);
    };

    auto prefetchBSub = [&](uint32_t bSubIdx, uint32_t bStrSlot) __aicore__ {
        const uint32_t kt = kPinnedKT + (bSubIdx >> 1U);
        const uint32_t halfIdx = bSubIdx & 1U;
        CopyWDownHalfTile(bStrL1[bStrSlot * kBSubElems], wDownGm, kt, halfIdx);
        SetEv23<PIPE_MTE2, PIPE_MTE1>(bStrSlot);
    };

    LoadData2DParams lb0{};
    lb0.repeatTimes = static_cast<uint8_t>(kBStep0 / kFracElems);
    lb0.srcStride = 1U;
    LoadData2DParams lb1{};
    lb1.repeatTimes = static_cast<uint8_t>(kBStep1 / kFracElems);
    lb1.srcStride = 1U;

    const uint32_t firstTileRows = (activeRows < kMaxTileRows) ? activeRows : kMaxTileRows;
    wbNormBatch(0U, firstTileRows, true);

    bool fixMPending = false;
    bool nextTilePrefetched = false;
    bool hcGatesUbBusy = false;

    for (uint32_t row = 0U; row < activeRows; row += kMaxTileRows) {
        const uint32_t m = (activeRows - row < kMaxTileRows) ? (activeRows - row) : kMaxTileRows;
        const uint32_t mFracs = m / kFractal;
        const uint32_t c0Size = m * kN0;
        const uint32_t nextRow = row + m;
        const uint32_t nextM = (nextRow < activeRows)
            ? ((activeRows - nextRow < kMaxTileRows) ? (activeRows - nextRow) : kMaxTileRows)
            : 0U;

        if (!nextTilePrefetched) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            prefetchASub(row, m, 0U, 0U);
            prefetchASub(row, m, 1U, 1U);
            prefetchBSub(0U, 0U);
            prefetchBSub(1U, 1U);
        }
        nextTilePrefetched = false;

        uint32_t nextCursor = nextRow;
        const uint32_t nextEnd = nextRow + nextM;
        const uint32_t rowsPerK = (nextM + kKTiles - 1U) / kKTiles;
        bool wbPrimed = false;

        auto stepOneWb = [&]() __aicore__ {
            if (nextCursor >= nextEnd) {
                return;
            }
            if (!wbPrimed) {
                if (hcGatesUbBusy) {
                    // Wait for previous tile's HcGates final batch to finish using workUb BEFORE wbNorm touches it!
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    hcGatesUbBusy = false;
                }
                ensureGateChunk(nextCursor);
                prefetchWbRow(nextCursor, wbIdx);
                wbPrimed = true;
            }
            const uint32_t r = nextCursor++;
            if (nextCursor < nextEnd) {
                prefetchWbRow(nextCursor, wbIdx + 1U);
            }
            computeEmitWbRow(r, wbIdx);
            ++wbIdx;
        };

        constexpr uint32_t kStepFracs = kKStep / kFractal; // 2
        LoadData2DParams la{};
        la.repeatTimes = static_cast<uint8_t>(kStepFracs);
        la.srcStride = static_cast<uint16_t>(mFracs);
        auto loadStep = [&](uint32_t l0Slot, uint32_t aSlot, uint32_t aSubStep, uint32_t kt, uint32_t step) __aicore__ {
            auto dstA = l0A[l0Slot * kL0ASlotElems];
            auto dstB = l0B[l0Slot * kBStepTotal];
            for (uint32_t r = 0U; r < mFracs; ++r) {
                const uint32_t srcOff = aSlot * kAL1SlotElems +
                                        (aSubStep * kStepFracs * mFracs + r) * kFracElems;
                LoadData(dstA[r * kStepFracs * kFracElems], aL1[srcOff], la);
            }
            if (kt < kPinnedKT) {
                LoadData(dstB, bPinL1[kt * kBTile + step * kBStep0], lb0);
                LoadData(dstB[kBStep0], bPinL1[kt * kBTile + kKTile * kN0 + step * kBStep1], lb1);
            } else {
                const uint32_t bSubIdx = (kt - kPinnedKT) * 2U + (step >> 2U);
                const uint32_t bStrSlot = bSubIdx & 1U;
                const uint32_t locStep = step & (kBSubSteps - 1U);
                const uint32_t baseB = bStrSlot * kBSubElems;
                LoadData(dstB, bStrL1[baseB + locStep * kBStep0], lb0);
                LoadData(dstB[kBStep0], bStrL1[baseB + kBSub0Elems + locStep * kBStep1], lb1);
            }
        };

        if (!pinnedWaitDone) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            pinnedWaitDone = true;
        }
        if (fixMPending) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            fixMPending = false;
        }

        bool l0Used[2] = {false, false};
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        loadStep(0U, 0U, 0U, 0U, 0U);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

        MmadParams mm{};
        mm.m = static_cast<uint16_t>(m);
        mm.k = static_cast<uint16_t>(kKStep);
        constexpr uint32_t kTotalSteps = kKTiles * kStepsPerKTile; // 256
        for (uint32_t kt = 0U; kt < kKTiles; ++kt) {
            uint32_t wbDoneInKt = 0U;
            for (uint32_t step = 0U; step < kStepsPerKTile; ++step) {
                const uint32_t gStep = kt * kStepsPerKTile + step;
                const uint32_t l0Slot = gStep & 1U;
                const uint32_t nL0Slot = l0Slot ^ 1U;
                const uint32_t curKaGlob = gStep / kStepsPerASub;
                const uint32_t curASlot = curKaGlob & 1U;
                const uint32_t curASubStep = gStep & (kStepsPerASub - 1U);

                if ((curASubStep + 1U == kStepsPerASub) && (curKaGlob + 2U < kATiles)) {
                    SetEv01<PIPE_MTE1, PIPE_MTE2>(curASlot);
                    WaitEv01<PIPE_MTE1, PIPE_MTE2>(curASlot);
                    prefetchASub(row, m, curKaGlob + 2U, curASlot);
                }
                if ((kt >= kPinnedKT) && ((step & (kBSubSteps - 1U)) + 1U == kBSubSteps)) {
                    const uint32_t bSubIdx = (kt - kPinnedKT) * 2U + (step >> 2U);
                    if (bSubIdx + 2U < kUnpinnedBSubs) {
                        const uint32_t bStrSlot = bSubIdx & 1U;
                        SetEv23<PIPE_MTE1, PIPE_MTE2>(bStrSlot);
                        WaitEv23<PIPE_MTE1, PIPE_MTE2>(bStrSlot);
                        prefetchBSub(bSubIdx + 2U, bStrSlot);
                    }
                }

                if (gStep + 1U < kTotalSteps) {
                    const uint32_t nGStep = gStep + 1U;
                    const uint32_t nKt = nGStep / kStepsPerKTile;
                    const uint32_t nStep = nGStep & (kStepsPerKTile - 1U);
                    const uint32_t nKaGlob = nGStep / kStepsPerASub;
                    const uint32_t nASlot = nKaGlob & 1U;
                    const uint32_t nASubStep = nGStep & (kStepsPerASub - 1U);

                    if (nASubStep == 0U) {
                        WaitEv01<PIPE_MTE2, PIPE_MTE1>(nASlot);
                    }
                    if ((nKt >= kPinnedKT) && ((nStep & (kBSubSteps - 1U)) == 0U)) {
                        const uint32_t nbSubIdx = (nKt - kPinnedKT) * 2U + (nStep >> 2U);
                        WaitEv23<PIPE_MTE2, PIPE_MTE1>(nbSubIdx & 1U);
                    }
                    if (l0Used[nL0Slot]) {
                        WaitEv34<PIPE_M, PIPE_MTE1>(nL0Slot);
                        l0Used[nL0Slot] = false;
                    }
                    loadStep(nL0Slot, nASlot, nASubStep, nKt, nStep);
                    SetEv34<PIPE_MTE1, PIPE_M>(nL0Slot);
                }

                auto curL0A = l0A[l0Slot * kL0ASlotElems];
                auto curL0B = l0B[l0Slot * kBStepTotal];
                WaitEv34<PIPE_MTE1, PIPE_M>(l0Slot);
                mm.cmatrixInitVal = (gStep == 0U);
                mm.n = static_cast<uint16_t>(kN0);
                Mmad(l0C, curL0A, curL0B, mm);
                mm.n = static_cast<uint16_t>(kN1);
                Mmad(l0C[c0Size], curL0A, curL0B[kBStep0], mm);
                SetEv34<PIPE_M, PIPE_MTE1>(l0Slot);
                l0Used[l0Slot] = true;

                // Delay first wbNorm step by 2 gSteps when previous HcGates final batch is still draining.
                if ((wbDoneInKt < rowsPerK) && (nextCursor < nextEnd) && (!hcGatesUbBusy || (gStep >= 2U))) {
                    stepOneWb();
                    ++wbDoneInKt;
                }
            }
        }
        while (nextCursor < nextEnd) {
            stepOneWb();
        }
        if (hcGatesUbBusy) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            hcGatesUbBusy = false;
        }
        if (l0Used[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
        if (l0Used[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);

        // Drain wbNorm (completes ALL normGm writes for nextRow!), then IMMEDIATELY prefetch next tile's
        // aL1[0,1] (480 KiB) + bStrL1[0,1] (136 KiB) = 616 KiB IN PARALLEL WITH HcGates (~25K cyc)!
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
        drainWbNorm();
        if (nextM > 0U) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            prefetchASub(nextRow, nextM, 0U, 0U);
            prefetchASub(nextRow, nextM, 1U, 1U);
            prefetchBSub(0U, 0U);
            prefetchBSub(1U, 1U);
            nextTilePrefetched = true;
        }

        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID5);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);

        // Direct L0C -> UB double-buffered HcGates (100% overlapped with next tile's 616 KiB MTE2 prefetch!).
        auto* l0CPtr = reinterpret_cast<__cc__ half*>(l0C.GetPhyAddr());
        const uint64_t convM = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(m);
        const uint32_t numBatches = (m + kGateBatch - 1U) / kGateBatch;
        bool gbVFixBusy[2] = {false, false};
        bool gbMte3VBusy[2] = {false, false};

        auto emitCcToUb = [&](uint32_t slot, uint32_t r0, uint32_t bRows) __aicore__ {
            auto dstSlot = workUb[slot * kGbSlotElems];
            const uint64_t geomP0 =
                (static_cast<uint64_t>(kN0) << 32U) | (static_cast<uint64_t>(bRows) << 16U) | (static_cast<uint64_t>(kN0) << 4U);
            const uint64_t geomP1 =
                (static_cast<uint64_t>(kN1) << 32U) | (static_cast<uint64_t>(bRows) << 16U) | (static_cast<uint64_t>(kN1) << 4U);
            copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(dstSlot[kGbProj0Off].GetPhyAddr()),
                                 l0CPtr + r0 * kFractal, geomP0, convM);
            copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(dstSlot[kGbProj1Off].GetPhyAddr()),
                                 l0CPtr + c0Size + r0 * kFractal, geomP1, convM);
            SetEv56<PIPE_FIX, PIPE_V>(slot);
        };

        const uint32_t bRows0 = (m < kGateBatch) ? m : kGateBatch;
        emitCcToUb(0U, 0U, bRows0);
        if (numBatches == 1U) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            fixMPending = true;
        }

        for (uint32_t bi = 0U; bi < numBatches; ++bi) {
            const uint32_t sl = bi & 1U;
            const uint32_t nsl = sl ^ 1U;
            const uint32_t r0 = bi * kGateBatch;
            const uint32_t bRows = (m - r0 < kGateBatch) ? (m - r0) : kGateBatch;
            auto curUb = workUb[sl * kGbSlotElems];

            if (bi + 1U < numBatches) {
                const uint32_t nr0 = (bi + 1U) * kGateBatch;
                const uint32_t nbRows = (m - nr0 < kGateBatch) ? (m - nr0) : kGateBatch;
                if (gbVFixBusy[nsl]) {
                    WaitEv56<PIPE_V, PIPE_FIX>(nsl);
                    gbVFixBusy[nsl] = false;
                }
                emitCcToUb(nsl, nr0, nbRows);
                if (bi + 2U == numBatches) {
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
                    fixMPending = true;
                }
            }

            WaitEv56<PIPE_FIX, PIPE_V>(sl);
            if (gbMte3VBusy[sl]) {
                WaitEv56<PIPE_MTE3, PIPE_V>(sl);
                gbMte3VBusy[sl] = false;
            }
            VF_CALL<HcGatesBatchSlotVF>(reinterpret_cast<__ubuf__ half*>(curUb.GetPhyAddr()), bRows);
            if (bi + 2U < numBatches) {
                SetEv56<PIPE_V, PIPE_FIX>(sl);
                gbVFixBusy[sl] = true;
            }
            SetEv56<PIPE_V, PIPE_MTE3>(sl);
            WaitEv56<PIPE_V, PIPE_MTE3>(sl);
            CopyContig2D(actGm[static_cast<uint64_t>(row + r0) * kActDim], curUb[kGbActOff], bRows * kActDim);
            CopyContig2D(postGatesGm[static_cast<uint64_t>(row + r0) * kGateStride], curUb[kGbGateOff],
                         bRows * kGateStride);
            if (bi + 2U < numBatches) {
                SetEv56<PIPE_MTE3, PIPE_V>(sl);
                gbMte3VBusy[sl] = true;
            }
        }
        if (gbVFixBusy[0]) { wait_flag(PIPE_V, PIPE_FIX, EVENT_ID5); }
        if (gbVFixBusy[1]) { wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6); }
        if (gbMte3VBusy[0]) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); }
        if (gbMte3VBusy[1]) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6); }
        // Defer workUb release to next tile's first wbNorm step so next tile's Cube starts immediately!
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        hcGatesUbBusy = true;
    }

    if (hcGatesUbBusy) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    if (fixMPending) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace

extern "C" __global__ __aicore__ void mhc_add_rms_norm_down_inject_local_lm(
    GM_ADDR residual, GM_ADDR gain, GM_ADDR w_down, GM_ADDR last_live_row, GM_ADDR delta, GM_ADDR prev_gates,
    GM_ADDR updated, GM_ADDR normalized, GM_ADDR hc_act, GM_ADDR post_gates, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MhcAddRmsNormDownInjectTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(t, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) ||
        (t.rows < kRowAlign) || (t.rows > kMaxRows) || ((t.rows % kRowAlign) != 0U) ||
        (residual == nullptr) || (gain == nullptr) || (w_down == nullptr) || (last_live_row == nullptr) ||
        (normalized == nullptr) || (hc_act == nullptr) || (post_gates == nullptr)) {
        return;
    }
    if ((t.hasResidual != 0U) && ((delta == nullptr) || (prev_gates == nullptr) || (updated == nullptr))) {
        return;
    }

    if (t.hasResidual != 0U) {
        RunWbHcNdg<true>(residual, gain, w_down, last_live_row, delta, prev_gates, updated, normalized, hc_act,
                         post_gates, t.rows, t.epsilon);
    } else {
        RunWbHcNdg<false>(residual, gain, w_down, last_live_row, nullptr, nullptr, nullptr, normalized, hc_act,
                          post_gates, t.rows, t.epsilon);
    }
}
