// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Unified M=1 & M=2..4 W4A8 Dense GEMV + LM-Head (K<=4096, N up to 248320):
 * - 6-slot coupled (bL1[6 x 128 KiB], sL1[6 x 16 KiB]) L1 ring-buffer (864 KiB) with MAX_CHUNK_N = 2048.
 * - Prologue aliases aL1 inside bL1 (0 extra L1 overhead); total L1 = 872 KiB (M=1) / 896 KiB (M=4) <= 1024 KiB.
 * - Immediate MTE2 re-issue right after SweepTiles (BEFORE FoldGroupOut) keeps 5-6 units in flight.
 * - Double-buffered partialUb + global uIdx ping-pong eliminates FoldGroupOut V_MTE1 stall and chunk-boundary drain.
 */
#pragma once

#include "kernel_operator.h"

namespace gemv_m1_burst {
using AscendC::DataCopyParams;
using AscendC::FixpipeParamsV220;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LoadData2DParams;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint32_t TILE_N = 256;
constexpr uint32_t GROUP_K = 128;
constexpr uint32_t A_FRAC_M = 16;
constexpr uint32_t A_FRAC_K = 32;
constexpr uint32_t B_FRAC_N = 16;
constexpr uint32_t B_FRAC_K = 64;
constexpr uint32_t B_FRAC_BYTES = 512;
constexpr uint32_t T_ACT = TILE_N / B_FRAC_N; // 16
constexpr uint32_t RING_SLOTS = 6;
constexpr uint32_t SLAB_BYTES = 131072;       // 128 KiB per group slot (2 x 64 KiB)
constexpr uint32_t MAX_CHUNK_N = 2048;

template <HardEvent Ev>
__aicore__ inline void SetRingEv(uint32_t ring)
{
    using namespace AscendC;
    if (ring == 0U) {
        SetFlag<Ev>(EVENT_ID0);
    } else if (ring == 1U) {
        SetFlag<Ev>(EVENT_ID1);
    } else if (ring == 2U) {
        SetFlag<Ev>(EVENT_ID2);
    } else if (ring == 3U) {
        SetFlag<Ev>(EVENT_ID3);
    } else if (ring == 4U) {
        SetFlag<Ev>(EVENT_ID4);
    } else {
        SetFlag<Ev>(EVENT_ID5);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitRingEv(uint32_t ring)
{
    using namespace AscendC;
    if (ring == 0U) {
        WaitFlag<Ev>(EVENT_ID0);
    } else if (ring == 1U) {
        WaitFlag<Ev>(EVENT_ID1);
    } else if (ring == 2U) {
        WaitFlag<Ev>(EVENT_ID2);
    } else if (ring == 3U) {
        WaitFlag<Ev>(EVENT_ID3);
    } else if (ring == 4U) {
        WaitFlag<Ev>(EVENT_ID4);
    } else {
        WaitFlag<Ev>(EVENT_ID5);
    }
}

__aicore__ inline bool CanUseMultiRowContiguousBurst(uint32_t m, uint32_t k, uint32_t n, uint32_t gs)
{
    using namespace AscendC;
    return m >= 1U && m <= 4U && gs == GROUP_K && (k % 256U == 0U) && k <= 4096U &&
           (n >= TILE_N) && (n % TILE_N == 0U);
}

__aicore__ inline void CopyBytes32K(LocalTensor<int8_t> dst, const GlobalTensor<int8_t>& src,
                                    uint64_t srcByteOff, uint32_t bytes)
{
    using namespace AscendC;
    const uint32_t full32k = bytes / 32768U;
    if (full32k > 0U) {
        const DataCopyParams p32k{static_cast<uint16_t>(full32k), 1024, 0, 0};
        DataCopy(dst, src[srcByteOff], p32k);
    }
    const uint32_t rem = bytes - full32k * 32768U;
    if (rem > 0U) {
        const DataCopyParams pRem{1, static_cast<uint16_t>(rem / 32U), 0, 0};
        DataCopy(dst[full32k * 32768U], src[srcByteOff  + static_cast<uint64_t>(full32k) * 32768U], pRem);
    }
}

__aicore__ inline void IssueGroupUnit(
    LocalTensor<int8_t> bL1, LocalTensor<int64_t> sL1,
    const GlobalTensor<int8_t>& x2Gm, const GlobalTensor<int64_t>& x2ScaleGm,
    uint32_t uIdx, uint32_t totalGroups, uint32_t n, uint64_t fullRowBytes)
{
    using namespace AscendC;
    const uint32_t cIdx = uIdx / totalGroups;
    const uint32_t g = uIdx % totalGroups;
    const uint32_t nBase = cIdx * MAX_CHUNK_N;
    const uint32_t chunkN = (n - nBase) < MAX_CHUNK_N ? (n - nBase) : MAX_CHUNK_N;
    const uint32_t ring = uIdx % RING_SLOTS;

    // 1. Scale for group g (<= 16 KiB)
    const uint64_t scOff = static_cast<uint64_t>(g) * n + nBase;
    DataCopy(sL1[ring * MAX_CHUNK_N], x2ScaleGm[scOff], chunkN);
    SetRingEv<HardEvent::MTE2_FIX>(ring);

    // 2. Weights for group g (2 stripes of 64K x chunkN, <= 128 KiB total)
    const uint32_t stripeBytes = (chunkN / B_FRAC_N) * B_FRAC_BYTES;
    const uint64_t offA = static_cast<uint64_t>(2U * g) * fullRowBytes +
                          static_cast<uint64_t>(nBase / B_FRAC_N) * B_FRAC_BYTES;
    if (chunkN == n) {
        CopyBytes32K(bL1[ring * SLAB_BYTES], x2Gm, offA, 2U * stripeBytes);
    } else {
        CopyBytes32K(bL1[ring * SLAB_BYTES], x2Gm, offA, stripeBytes);
        CopyBytes32K(bL1[ring * SLAB_BYTES + stripeBytes], x2Gm, offA + fullRowBytes, stripeBytes);
    }
    SetRingEv<HardEvent::MTE2_MTE1>(ring);
}

constexpr MicroAPI::CastTrait CAST_F32_F16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait CAST_F16_F32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

__aicore__ inline void FinalizeChunkVec(LocalTensor<half> yOut, LocalTensor<float> accUb,
                                        LocalTensor<half> biasUb, float x1s, uint32_t chunkN, uint32_t hasBias)
{
    using namespace AscendC;
    auto* dst = reinterpret_cast<__ubuf__ half*>(yOut.GetPhyAddr());
    auto* acc = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
    auto* bias = reinterpret_cast<__ubuf__ half*>(biasUb.GetPhyAddr());
    const uint16_t n16 = static_cast<uint16_t>(chunkN);
    if (hasBias != 0U) {
        __VEC_SCOPE__ {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t i = 0; i < n16; i += 64U) {
                MicroAPI::RegTensor<float> a, b;
                MicroAPI::RegTensor<half> bh, h;
                MicroAPI::DataCopy(a, acc + i);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(bh, bias + i);
                MicroAPI::Cast<float, half, CAST_F16_F32>(b, bh, all);
                MicroAPI::Muls(a, a, x1s, all);
                MicroAPI::Add(a, a, b, all);
                MicroAPI::Cast<half, float, CAST_F32_F16>(h, a, all);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + i, h, all);
            }
        }
    } else {
        __VEC_SCOPE__ {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t i = 0; i < n16; i += 64U) {
                MicroAPI::RegTensor<float> a;
                MicroAPI::RegTensor<half> h;
                MicroAPI::DataCopy(a, acc + i);
                MicroAPI::Muls(a, a, x1s, all);
                MicroAPI::Cast<half, float, CAST_F32_F16>(h, a, all);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + i, h, all);
            }
        }
    }
}

__aicore__ inline void SweepTiles256(
    LocalTensor<int8_t> aL0, LocalTensor<int8_t> bL1, LocalTensor<int8_t> bL0,
    LocalTensor<int32_t> cL0, LocalTensor<uint64_t> sU64, LocalTensor<half> outL1,
    uint32_t aOff, uint32_t baseA, uint32_t baseB, uint32_t sCurBase, uint32_t outL1Base,
    uint32_t nTiles, const LoadData2DParams& loadB, const FixpipeParamsV220& fixParams)
{
    using namespace AscendC;
    constexpr uint32_t l0bTileBytes = GROUP_K * TILE_N / 2U; // 16 KiB
    for (uint32_t t = 0; t < nTiles; ++t) {
        const uint32_t slot = t & 1U;
        const event_t tEv = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
        const uint32_t colBytes = t * T_ACT * B_FRAC_BYTES;

        WaitFlag<HardEvent::M_MTE1>(tEv);
        LoadData(bL0[slot * l0bTileBytes], bL1[baseA + colBytes], loadB);
        LoadData(bL0[slot * l0bTileBytes + T_ACT * B_FRAC_BYTES], bL1[baseB + colBytes], loadB);
        SetFlag<HardEvent::MTE1_M>(tEv);

        WaitFlag<HardEvent::MTE1_M>(tEv);
        WaitFlag<HardEvent::FIX_M>(tEv);
        auto cTile = cL0[slot * A_FRAC_M * TILE_N];
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cTile.GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aOff),
                 reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + slot * l0bTileBytes),
                 0, static_cast<uint16_t>(A_FRAC_M), static_cast<uint16_t>(GROUP_K),
                 static_cast<uint16_t>(TILE_N), 0, false, false, true);
        SetFlag<HardEvent::M_MTE1>(tEv);
        SetFlag<HardEvent::M_FIX>(tEv);

        if (t >= 1U) {
            const uint32_t prevSlot = slot ^ 1U;
            const event_t prevEv = (prevSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
            auto prevCTile = cL0[prevSlot * A_FRAC_M * TILE_N];
            WaitFlag<HardEvent::M_FIX>(prevEv);
            Fixpipe(outL1[outL1Base + (t - 1U) * TILE_N], prevCTile, sU64[sCurBase + (t - 1U) * TILE_N], fixParams);
            SetFlag<HardEvent::FIX_M>(prevEv);
        }
    }
    const uint32_t lastSlot = (nTiles - 1U) & 1U;
    const event_t lastEv = (lastSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
    auto lastCTile = cL0[lastSlot * A_FRAC_M * TILE_N];
    WaitFlag<HardEvent::M_FIX>(lastEv);
    Fixpipe(outL1[outL1Base + (nTiles - 1U) * TILE_N], lastCTile, sU64[sCurBase + (nTiles - 1U) * TILE_N], fixParams);
    SetFlag<HardEvent::FIX_M>(lastEv);
}

__aicore__ inline void FoldGroupOutMultiRow(
    LocalTensor<float> accUb, LocalTensor<half> partialUb, LocalTensor<half> outL1,
    uint32_t uIdx, uint32_t totalUnits, uint32_t gIdx, uint32_t m, uint32_t chunkN,
    const DataCopyParams& l12ubAllRows)
{
    using namespace AscendC;
    const uint32_t pSlot = uIdx & 1U;
    const event_t pEv = (pSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t slotBase = pSlot * 4U * MAX_CHUNK_N;
    const uint16_t n16 = static_cast<uint16_t>(chunkN);

    if (uIdx >= 2U) {
        WaitFlag<HardEvent::V_MTE1>(pEv);
    }
    WaitFlag<HardEvent::FIX_MTE1>(pEv);
    // Single contiguous L1 -> UB transfer for all m rows (eliminates m-way MTE1<->V lockstep!)
    DataCopy(partialUb[slotBase], outL1[slotBase], l12ubAllRows);
    if (uIdx + 2U < totalUnits) {
        SetFlag<HardEvent::MTE1_FIX>(pEv);
    }
    SetFlag<HardEvent::MTE1_V>(pEv);
    WaitFlag<HardEvent::MTE1_V>(pEv);

    for (uint32_t r = 0; r < m; ++r) {
        auto* acc = reinterpret_cast<__ubuf__ float*>(accUb[r * MAX_CHUNK_N].GetPhyAddr());
        auto* src = reinterpret_cast<__ubuf__ half*>(partialUb[slotBase + r * chunkN].GetPhyAddr());
        if (gIdx == 0U) {
            __VEC_SCOPE__ {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t i = 0; i < n16; i += 64U) {
                    MicroAPI::RegTensor<half> vh;
                    MicroAPI::RegTensor<float> v;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::DataCopy(acc + i, v, all);
                }
            }
        } else {
            __VEC_SCOPE__ {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t i = 0; i < n16; i += 64U) {
                    MicroAPI::RegTensor<half> vh;
                    MicroAPI::RegTensor<float> v, a;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vh, src + i);
                    MicroAPI::Cast<float, half, CAST_F16_F32>(v, vh, all);
                    MicroAPI::DataCopy(a, acc + i);
                    MicroAPI::Add(a, a, v, all);
                    MicroAPI::DataCopy(acc + i, a, all);
                }
            }
        }
    }
    if (uIdx + 2U < totalUnits) {
        SetFlag<HardEvent::V_MTE1>(pEv);
    }
}

__aicore__ void RunMultiRowContiguousL1Burst(GM_ADDR x1Addr, GM_ADDR x2Addr, GM_ADDR biasAddr,
                                             GM_ADDR x1ScaleAddr, GM_ADDR x2ScaleAddr, GM_ADDR yAddr,
                                             uint32_t m, uint32_t k, uint32_t n, uint32_t hasBias)
{
    using namespace AscendC;
    GlobalTensor<int8_t> x1Gm;
    GlobalTensor<int8_t> x2Gm;
    GlobalTensor<half> biasGm;
    GlobalTensor<float> x1ScaleGm;
    GlobalTensor<int64_t> x2ScaleGm;
    GlobalTensor<half> yGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1Addr));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2Addr));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr));
    x1ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleAddr));
    x2ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(x2ScaleAddr));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr));

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    // L1: 96K sL1 (6x16K) + 32K outL1 (2x4x4K) + 768K bL1 (6x128K, aliases aL1 in prologue) = 896 KiB <= 1024 KiB
    auto sL1 = l1.Alloc<TPosition::A1, int64_t, RING_SLOTS * MAX_CHUNK_N>();
    auto outL1 = l1.Alloc<TPosition::C1, half, 2U * 4U * MAX_CHUNK_N>();
    auto bL1 = l1.Alloc<TPosition::B1, int8_t, RING_SLOTS * SLAB_BYTES>();
    auto aL1 = bL1;

    // L0A: 64 KiB, L0B: 2x16 KiB = 32 KiB, L0C: 2x16 KiB = 32 KiB
    auto aL0 = l0a.Alloc<TPosition::A2, int8_t, 4096U * A_FRAC_M>();
    auto bL0 = l0b.Alloc<TPosition::B2, int8_t, 2U * (GROUP_K * TILE_N / 2U)>();
    auto cL0 = l0c.Alloc<TPosition::CO1, int32_t, 2U * A_FRAC_M * TILE_N>();

    // UB: 32K acc (4x8K) + 4K bias + 8K yOut (2x4K) + 32K partial (2x4x4K) + 64B x1Scale = 76.1 KiB <= 128 KiB
    auto accUb = ub.Alloc<float>(4U * MAX_CHUNK_N);
    auto biasUb = ub.Alloc<half>(MAX_CHUNK_N);
    auto yOutUb = ub.Alloc<half>(2U * MAX_CHUNK_N);
    auto partialUb = ub.Alloc<half>(2U * 4U * MAX_CHUNK_N);
    auto x1ScaleUb = ub.Alloc<float>(16U);

    // 1. Load x1[m, k] -> aL1 (aliased in bL1[0..64K]) -> aL0, x1Scale[m] -> scalar array
    DataCopyExtParams x1sP{1, static_cast<uint32_t>(m * sizeof(float)), 0, 0, 0};
    DataCopyPad(x1ScaleUb, x1ScaleGm[0], x1sP, DataCopyPadExtParams<float>());
    SetFlag<HardEvent::MTE2_S>(EVENT_ID7);
    Nd2NzParams nd2nz{};
    nd2nz.ndNum = 1;
    nd2nz.nValue = static_cast<uint16_t>(m);
    nd2nz.dValue = static_cast<uint16_t>(k);
    nd2nz.srcDValue = static_cast<uint16_t>(k);
    nd2nz.dstNzC0Stride = static_cast<uint16_t>(A_FRAC_M);
    nd2nz.dstNzNStride = 1;
    DataCopy(aL1, x1Gm[0], nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
    float x1s[4];
    for (uint32_t r = 0; r < m; ++r) {
        x1s[r] = x1ScaleUb.GetValue(r);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(k / A_FRAC_K);
    loadA.srcStride = 1;
    LoadData(aL0[0], aL1[0], loadA);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);

    const uint32_t totalGroups = k / GROUP_K;
    const uint32_t totalChunks = (n + MAX_CHUNK_N - 1U) / MAX_CHUNK_N;
    const uint32_t totalUnits = totalChunks * totalGroups;
    const uint64_t fullRowBytes = static_cast<uint64_t>(n / B_FRAC_N) * B_FRAC_BYTES;
    auto sU64 = sL1.ReinterpretCast<uint64_t>();

    LoadData2DParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>(T_ACT);
    loadB.srcStride = 1;

    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
    SetFlag<HardEvent::FIX_M>(EVENT_ID3);

    uint32_t issuedUnits = 0;
    const uint32_t initUnits = totalUnits < RING_SLOTS ? totalUnits : RING_SLOTS;
    for (uint32_t u = 0; u < initUnits; ++u) {
        IssueGroupUnit(bL1, sL1, x2Gm, x2ScaleGm, u, totalGroups, n, fullRowBytes);
        ++issuedUnits;
    }

    for (uint32_t cIdx = 0; cIdx < totalChunks; ++cIdx) {
        const uint32_t nBase = cIdx * MAX_CHUNK_N;
        const uint32_t chunkN = (n - nBase) < MAX_CHUNK_N ? (n - nBase) : MAX_CHUNK_N;
        const uint32_t nTiles = chunkN / TILE_N;
        const uint32_t stripeBytes = (chunkN / B_FRAC_N) * B_FRAC_BYTES;
        const DataCopyParams l12ubAllRows{1, static_cast<uint16_t>(m * chunkN * sizeof(half) / 32U), 0, 0};

        FixpipeParamsV220 fixParams{};
        fixParams.mSize = static_cast<uint16_t>(m);
        fixParams.nSize = static_cast<uint16_t>(TILE_N);
        fixParams.srcStride = static_cast<uint16_t>(A_FRAC_M);
        fixParams.dstStride = static_cast<uint32_t>(chunkN);
        fixParams.ndNum = 1;
        fixParams.quantPre = QuantMode_t::VDEQF16;

        if (hasBias != 0U) {
            DataCopy(biasUb, biasGm[nBase], chunkN);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        }

        for (uint32_t g = 0; g < totalGroups; ++g) {
            const uint32_t uIdx = cIdx * totalGroups + g;
            const uint32_t ring = uIdx % RING_SLOTS;
            const uint32_t outSlot = uIdx & 1U;
            const event_t outEv = (outSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            WaitRingEv<HardEvent::MTE2_MTE1>(ring);
            WaitRingEv<HardEvent::MTE2_FIX>(ring);
            if (uIdx >= 2U) {
                WaitFlag<HardEvent::MTE1_FIX>(outEv);
            }

            const uint32_t aOff = g * GROUP_K * A_FRAC_M;
            const uint32_t baseA = ring * SLAB_BYTES;
            const uint32_t baseB = baseA + stripeBytes;
            const uint32_t sCurBase = ring * MAX_CHUNK_N;
            const uint32_t outL1Base = outSlot * 4U * MAX_CHUNK_N;

            SweepTiles256(aL0, bL1, bL0, cL0, sU64, outL1,
                          aOff, baseA, baseB, sCurBase, outL1Base, nTiles, loadB, fixParams);

            SetFlag<HardEvent::FIX_MTE1>(outEv);
            if (uIdx + RING_SLOTS < totalUnits) {
                SetRingEv<HardEvent::MTE1_MTE2>(ring);
                SetRingEv<HardEvent::FIX_MTE2>(ring);
                WaitRingEv<HardEvent::MTE1_MTE2>(ring);
                WaitRingEv<HardEvent::FIX_MTE2>(ring);
                IssueGroupUnit(bL1, sL1, x2Gm, x2ScaleGm, issuedUnits, totalGroups, n, fullRowBytes);
                ++issuedUnits;
            }

            if (g >= 1U) {
                FoldGroupOutMultiRow(accUb, partialUb, outL1, uIdx - 1U, totalUnits, g - 1U, m, chunkN, l12ubAllRows);
            }
        }
        FoldGroupOutMultiRow(accUb, partialUb, outL1, cIdx * totalGroups + totalGroups - 1U,
                             totalUnits, totalGroups - 1U, m, chunkN, l12ubAllRows);

        if (hasBias != 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        }
        for (uint32_t r = 0; r < m; ++r) {
            const uint32_t outIdx = cIdx * m + r;
            const uint32_t ySlot = outIdx & 1U;
            const event_t yEv = (ySlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (outIdx >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(yEv);
            }
            PipeBarrier<PIPE_V>();
            FinalizeChunkVec(yOutUb[ySlot * MAX_CHUNK_N], accUb[r * MAX_CHUNK_N], biasUb, x1s[r], chunkN, hasBias);
            SetFlag<HardEvent::V_MTE3>(yEv);
            WaitFlag<HardEvent::V_MTE3>(yEv);
            DataCopy(yGm[static_cast<uint64_t>(r) * n + nBase], yOutUb[ySlot * MAX_CHUNK_N], chunkN);
            if (outIdx + 2U < totalChunks * m) {
                SetFlag<HardEvent::MTE3_V>(yEv);
            }
        }
        if (hasBias != 0U && cIdx + 1U < totalChunks) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
        }
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
    PipeBarrier<PIPE_MTE3>();
}

}  // namespace gemv_m1_burst
