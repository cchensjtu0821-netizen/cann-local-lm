// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cce_aicore_intrinsics.h>
#include "qwen4_fold64_register_max.h"
#include "qwen4_qk_int8_cube_tiling.h"

namespace qwen4_qk {
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint32_t kQueryHeads = 8;
constexpr uint32_t kQueryPositions = kMaxQueries / kQueryHeads;
constexpr uint32_t kQueryInt8Bytes = kMaxQueries * kWidth;
constexpr uint32_t kQueryInputBytes = kQueryInt8Bytes * sizeof(half);
constexpr uint32_t kQueryCodeBytes = kPlanes * kQueryInt8Bytes;
constexpr uint32_t kQueryHalfBufOffset = kQueryInputBytes + kQueryCodeBytes;
constexpr uint32_t kQueryHalfBufBytes = kQueryInt8Bytes * sizeof(half);
constexpr uint32_t kQueryScaleOffset = kQueryHalfBufOffset + kQueryHalfBufBytes;
constexpr uint32_t kQueryInvScaleOffset = kQueryScaleOffset + kMaxQueries * sizeof(float);
constexpr uint32_t kQueryReduceScratchOffset = kQueryInvScaleOffset + kMaxQueries * sizeof(float);
constexpr uint32_t kQueryReduceStride = 32 / sizeof(float);
constexpr uint32_t kQueryEncodeWorkspaceBytes = kQueryReduceScratchOffset + (kMaxQueries / 2) * kQueryReduceStride * sizeof(float);
static_assert(kPlanes == 2 && kQueryPositions == 8 && kWidth == 256);
static_assert(kQueryEncodeWorkspaceBytes <= 128 * 1024);

constexpr MicroAPI::CastTrait kQeHalfToFloat = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kQeFloatToHalfRint = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kQeFloatToInt32Rint = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kQeInt32ToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};


template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetFlagImmPipe(uint32_t ev)
{
    switch (ev) {
        case 0U: set_flag(Src, Dst, EVENT_ID0); break;
        case 1U: set_flag(Src, Dst, EVENT_ID1); break;
        case 2U: set_flag(Src, Dst, EVENT_ID2); break;
        case 3U: set_flag(Src, Dst, EVENT_ID3); break;
        case 4U: set_flag(Src, Dst, EVENT_ID4); break;
        case 5U: set_flag(Src, Dst, EVENT_ID5); break;
        case 6U: set_flag(Src, Dst, EVENT_ID6); break;
        default: set_flag(Src, Dst, EVENT_ID7); break;
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitFlagImmPipe(uint32_t ev)
{
    switch (ev) {
        case 0U: wait_flag(Src, Dst, EVENT_ID0); break;
        case 1U: wait_flag(Src, Dst, EVENT_ID1); break;
        case 2U: wait_flag(Src, Dst, EVENT_ID2); break;
        case 3U: wait_flag(Src, Dst, EVENT_ID3); break;
        case 4U: wait_flag(Src, Dst, EVENT_ID4); break;
        case 5U: wait_flag(Src, Dst, EVENT_ID5); break;
        case 6U: wait_flag(Src, Dst, EVENT_ID6); break;
        default: wait_flag(Src, Dst, EVENT_ID7); break;
    }
}

template <AscendC::HardEvent Ev>
__aicore__ inline void SetFlagImm(uint32_t ev)
{
    using AscendC::HardEvent;
    if constexpr (Ev == HardEvent::MTE2_V) { SetFlagImmPipe<PIPE_MTE2, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::V_MTE2) { SetFlagImmPipe<PIPE_V, PIPE_MTE2>(ev); }
    else if constexpr (Ev == HardEvent::MTE2_MTE1) { SetFlagImmPipe<PIPE_MTE2, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_MTE2) { SetFlagImmPipe<PIPE_MTE1, PIPE_MTE2>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_V) { SetFlagImmPipe<PIPE_MTE1, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::V_MTE1) { SetFlagImmPipe<PIPE_V, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::V_MTE3) { SetFlagImmPipe<PIPE_V, PIPE_MTE3>(ev); }
    else if constexpr (Ev == HardEvent::MTE3_V) { SetFlagImmPipe<PIPE_MTE3, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_MTE3) { SetFlagImmPipe<PIPE_MTE1, PIPE_MTE3>(ev); }
    else if constexpr (Ev == HardEvent::MTE3_MTE1) { SetFlagImmPipe<PIPE_MTE3, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::MTE3_MTE2) { SetFlagImmPipe<PIPE_MTE3, PIPE_MTE2>(ev); }
    else if constexpr (Ev == HardEvent::MTE2_MTE3) { SetFlagImmPipe<PIPE_MTE2, PIPE_MTE3>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_M) { SetFlagImmPipe<PIPE_MTE1, PIPE_M>(ev); }
    else if constexpr (Ev == HardEvent::M_MTE1) { SetFlagImmPipe<PIPE_M, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::M_FIX) { SetFlagImmPipe<PIPE_M, PIPE_FIX>(ev); }
    else if constexpr (Ev == HardEvent::FIX_M) { SetFlagImmPipe<PIPE_FIX, PIPE_M>(ev); }
    else if constexpr (Ev == HardEvent::FIX_MTE1) { SetFlagImmPipe<PIPE_FIX, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_FIX) { SetFlagImmPipe<PIPE_MTE1, PIPE_FIX>(ev); }
    else if constexpr (Ev == HardEvent::S_V) { SetFlagImmPipe<PIPE_S, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::V_S) { SetFlagImmPipe<PIPE_V, PIPE_S>(ev); }
}

template <AscendC::HardEvent Ev>
__aicore__ inline void WaitFlagImm(uint32_t ev)
{
    using AscendC::HardEvent;
    if constexpr (Ev == HardEvent::MTE2_V) { WaitFlagImmPipe<PIPE_MTE2, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::V_MTE2) { WaitFlagImmPipe<PIPE_V, PIPE_MTE2>(ev); }
    else if constexpr (Ev == HardEvent::MTE2_MTE1) { WaitFlagImmPipe<PIPE_MTE2, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_MTE2) { WaitFlagImmPipe<PIPE_MTE1, PIPE_MTE2>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_V) { WaitFlagImmPipe<PIPE_MTE1, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::V_MTE1) { WaitFlagImmPipe<PIPE_V, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::V_MTE3) { WaitFlagImmPipe<PIPE_V, PIPE_MTE3>(ev); }
    else if constexpr (Ev == HardEvent::MTE3_V) { WaitFlagImmPipe<PIPE_MTE3, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_MTE3) { WaitFlagImmPipe<PIPE_MTE1, PIPE_MTE3>(ev); }
    else if constexpr (Ev == HardEvent::MTE3_MTE1) { WaitFlagImmPipe<PIPE_MTE3, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::MTE3_MTE2) { WaitFlagImmPipe<PIPE_MTE3, PIPE_MTE2>(ev); }
    else if constexpr (Ev == HardEvent::MTE2_MTE3) { WaitFlagImmPipe<PIPE_MTE2, PIPE_MTE3>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_M) { WaitFlagImmPipe<PIPE_MTE1, PIPE_M>(ev); }
    else if constexpr (Ev == HardEvent::M_MTE1) { WaitFlagImmPipe<PIPE_M, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::M_FIX) { WaitFlagImmPipe<PIPE_M, PIPE_FIX>(ev); }
    else if constexpr (Ev == HardEvent::FIX_M) { WaitFlagImmPipe<PIPE_FIX, PIPE_M>(ev); }
    else if constexpr (Ev == HardEvent::FIX_MTE1) { WaitFlagImmPipe<PIPE_FIX, PIPE_MTE1>(ev); }
    else if constexpr (Ev == HardEvent::MTE1_FIX) { WaitFlagImmPipe<PIPE_MTE1, PIPE_FIX>(ev); }
    else if constexpr (Ev == HardEvent::S_V) { WaitFlagImmPipe<PIPE_S, PIPE_V>(ev); }
    else if constexpr (Ev == HardEvent::V_S) { WaitFlagImmPipe<PIPE_V, PIPE_S>(ev); }
}

template<HardEvent Event>
__aicore__ inline void SyncQueryEncode()
{
    SetFlagImm<Event>(0U);
    WaitFlagImm<Event>(0U);
}

class QueryEncodePanel {
public:
    __aicore__ inline void Init(GM_ADDR query, uint32_t parentRows, uint32_t headBase, bool tokenMajor = false)
    {
        using namespace AscendC;
        parentRows_ = parentRows;
        headBase_ = headBase;
        tokenMajor_ = tokenMajor;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(query), static_cast<uint64_t>(2) * kQueryHeads * parentRows * kWidth);
    }

    __aicore__ inline void SetHeadBase(uint32_t headBase)
    {
        headBase_ = headBase;
    }

    __aicore__ inline LocalTensor<float> Pack(LocalTensor<float> work, LocalTensor<int8_t> nz,
                                               uint32_t firstPosition)
    {
        using namespace AscendC;
        auto panel = work.ReinterpretCast<half>();
        auto codes = work.ReinterpretCast<int8_t>()[kQueryInputBytes];
        auto halfBuf = work.ReinterpretCast<half>()[kQueryHalfBufOffset / sizeof(half)];
        auto scales = work[kQueryScaleOffset / sizeof(float)];
        auto invScales = work[kQueryInvScaleOffset / sizeof(float)];
        auto reduceScratch = work[kQueryReduceScratchOffset / sizeof(float)];

        if (tokenMajor_) {
            constexpr uint16_t kKvGroupBlocks = static_cast<uint16_t>((kQueryHeads * kWidth * sizeof(half)) / 32U);
            const DataCopyParams cpTok{static_cast<uint16_t>(kQueryPositions), kKvGroupBlocks, kKvGroupBlocks, 0U};
            const uint64_t qOff = (static_cast<uint64_t>(firstPosition) * (2U * kQueryHeads) + headBase_) * kWidth;
            DataCopy(panel, input_[qOff], cpTok);
        } else {
            for (uint32_t head = 0; head < kQueryHeads; ++head) {
                const uint32_t row = (headBase_ + head) * parentRows_ + firstPosition;
                DataCopy(panel[head * kQueryPositions * kWidth], input_[static_cast<uint64_t>(row) * kWidth], kQueryPositions * kWidth);
            }
        }
        SyncQueryEncode<HardEvent::MTE2_V>();

        constexpr uint32_t kHalfPos = kQueryPositions / 2;
        constexpr uint32_t kHalfRows = kHalfPos * kQueryHeads;
        constexpr uint32_t kHalfElems = kHalfRows * kWidth;
        auto* panelPtr = reinterpret_cast<__ubuf__ half*>(panel.GetPhyAddr());
        auto* highHalfPtr = reinterpret_cast<__ubuf__ half*>(halfBuf.GetPhyAddr());
        auto* lowHalfPtr = highHalfPtr + kHalfElems;
        auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scales.GetPhyAddr());
        auto* invScalePtr = reinterpret_cast<__ubuf__ float*>(invScales.GetPhyAddr());
        const uint16_t posStride = tokenMajor_ ? static_cast<uint16_t>(kQueryHeads * kWidth) : static_cast<uint16_t>(kWidth);
        const uint16_t headStride = tokenMajor_ ? static_cast<uint16_t>(kWidth) : static_cast<uint16_t>(kQueryPositions * kWidth);

        for (uint32_t pass = 0; pass < 2U; ++pass) {
            const uint16_t posBase = static_cast<uint16_t>(pass * kHalfPos);
            const uint16_t rowBase = static_cast<uint16_t>(pass * kHalfRows);
            __VEC_SCOPE__ {
                auto all = MicroAPI::CreateMask<float>();
                auto one = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
                MicroAPI::RegTensor<float> zero, oneV, inv127;
                MicroAPI::Duplicate(zero, 0.0f, all);
                MicroAPI::Duplicate(oneV, 1.0f, all);
                MicroAPI::Duplicate(inv127, 1.0f / 127.0f, all);
                for (uint16_t p = 0; p < static_cast<uint16_t>(kHalfPos); ++p) {
                    const uint16_t pos = posBase + p;
                    for (uint16_t head = 0; head < static_cast<uint16_t>(kQueryHeads); ++head) {
                        const uint16_t localRow = p * static_cast<uint16_t>(kQueryHeads) + head;
                        const uint16_t srcOff = static_cast<uint16_t>(pos * posStride + head * headStride);
                        MicroAPI::RegTensor<half> h0, h1, h2, h3;
                        MicroAPI::RegTensor<float> v0, v1, v2, v3, a0, a1, a2, a3, rmax, sc;
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h0, panelPtr + srcOff);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h1, panelPtr + srcOff + 64);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h2, panelPtr + srcOff + 128);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h3, panelPtr + srcOff + 192);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v0, h0, all);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v1, h1, all);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v2, h2, all);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v3, h3, all);
                        MicroAPI::Abs(a0, v0, all);
                        MicroAPI::Abs(a1, v1, all);
                        MicroAPI::Abs(a2, v2, all);
                        MicroAPI::Abs(a3, v3, all);
                        MicroAPI::Max(a0, a0, a1, all);
                        MicroAPI::Max(a2, a2, a3, all);
                        MicroAPI::Max(a0, a0, a2, all);
                        MicroAPI::ReduceMax(rmax, a0, all);
                        MicroAPI::MaskReg gtZero;
                        MicroAPI::Compare<float, CMPMODE::GT>(gtZero, rmax, zero, all);
                        MicroAPI::Mul(sc, rmax, inv127, all);
                        MicroAPI::Select(sc, sc, oneV, gtZero);
                        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
                            scalePtr + rowBase + localRow, sc, one);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            __VEC_SCOPE__ {
                auto m32 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL32>();
                MicroAPI::RegTensor<float> oneV, scV, invV;
                MicroAPI::Duplicate(oneV, 1.0f, m32);
                MicroAPI::DataCopy(scV, scalePtr + rowBase);
                MicroAPI::Div(invV, oneV, scV, m32);
                MicroAPI::DataCopy(invScalePtr + rowBase, invV, m32);
            }
            PipeBarrier<PIPE_V>();
            __VEC_SCOPE__ {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t p = 0; p < static_cast<uint16_t>(kHalfPos); ++p) {
                    const uint16_t pos = posBase + p;
                    for (uint16_t head = 0; head < static_cast<uint16_t>(kQueryHeads); ++head) {
                        const uint16_t localRow = p * static_cast<uint16_t>(kQueryHeads) + head;
                        const uint16_t srcOff = static_cast<uint16_t>(pos * posStride + head * headStride);
                        const uint16_t dstOff = localRow * static_cast<uint16_t>(kWidth);
                        MicroAPI::RegTensor<float> inv;
                        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(inv, invScalePtr + rowBase + localRow);

                        MicroAPI::RegTensor<half> h0, h1, h2, h3, q0, q1, q2, q3;
                        MicroAPI::RegTensor<float> v0, v1, v2, v3, r0, r1, r2, r3;
                        MicroAPI::RegTensor<int32_t> i0, i1, i2, i3;
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h0, panelPtr + srcOff);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h1, panelPtr + srcOff + 64);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h2, panelPtr + srcOff + 128);
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h3, panelPtr + srcOff + 192);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v0, h0, all);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v1, h1, all);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v2, h2, all);
                        MicroAPI::Cast<float, half, kQeHalfToFloat>(v3, h3, all);
                        MicroAPI::Mul(v0, v0, inv, all);
                        MicroAPI::Mul(v1, v1, inv, all);
                        MicroAPI::Mul(v2, v2, inv, all);
                        MicroAPI::Mul(v3, v3, inv, all);
                        MicroAPI::Cast<int32_t, float, kQeFloatToInt32Rint>(i0, v0, all);
                        MicroAPI::Cast<int32_t, float, kQeFloatToInt32Rint>(i1, v1, all);
                        MicroAPI::Cast<int32_t, float, kQeFloatToInt32Rint>(i2, v2, all);
                        MicroAPI::Cast<int32_t, float, kQeFloatToInt32Rint>(i3, v3, all);
                        MicroAPI::Cast<float, int32_t, kQeInt32ToFloat>(r0, i0, all);
                        MicroAPI::Cast<float, int32_t, kQeInt32ToFloat>(r1, i1, all);
                        MicroAPI::Cast<float, int32_t, kQeInt32ToFloat>(r2, i2, all);
                        MicroAPI::Cast<float, int32_t, kQeInt32ToFloat>(r3, i3, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q0, r0, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q1, r1, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q2, r2, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q3, r3, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(highHalfPtr + dstOff, q0, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(highHalfPtr + dstOff + 64, q1, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(highHalfPtr + dstOff + 128, q2, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(highHalfPtr + dstOff + 192, q3, all);
                        MicroAPI::Sub(v0, v0, r0, all);
                        MicroAPI::Sub(v1, v1, r1, all);
                        MicroAPI::Sub(v2, v2, r2, all);
                        MicroAPI::Sub(v3, v3, r3, all);
                        MicroAPI::Muls(v0, v0, 128.0f, all);
                        MicroAPI::Muls(v1, v1, 128.0f, all);
                        MicroAPI::Muls(v2, v2, 128.0f, all);
                        MicroAPI::Muls(v3, v3, 128.0f, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q0, v0, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q1, v1, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q2, v2, all);
                        MicroAPI::Cast<half, float, kQeFloatToHalfRint>(q3, v3, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(lowHalfPtr + dstOff, q0, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(lowHalfPtr + dstOff + 64, q1, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(lowHalfPtr + dstOff + 128, q2, all);
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(lowHalfPtr + dstOff + 192, q3, all);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(codes[rowBase * kWidth], halfBuf[0], RoundMode::CAST_RINT, kHalfElems);
            Cast(codes[kQueryInt8Bytes + rowBase * kWidth], halfBuf[kHalfElems], RoundMode::CAST_RINT, kHalfElems);
            PipeBarrier<PIPE_V>();
        }

        SyncQueryEncode<HardEvent::V_MTE2>();
        SyncQueryEncode<HardEvent::V_MTE3>();
        constexpr uint16_t columnBlocks = kWidth / 32;
        const DataCopyParams copy{kMaxQueries, 1, columnBlocks - 1, 0};
        for (uint32_t plane = 0; plane < kPlanes; ++plane) {
            for (uint32_t column = 0; column < columnBlocks; ++column) {
                const uint32_t offset = plane * kQueryInt8Bytes;
                DataCopy(nz[offset + column * kMaxQueries * 32], codes[offset + column * 32], copy);
            }
        }
        SyncQueryEncode<HardEvent::MTE3_MTE1>();
        return scales;
    }

private:
    uint32_t parentRows_ = 0U;
    uint32_t headBase_ = 0U;
    bool tokenMajor_ = false;
    GlobalTensor<half> input_;
};
}  // namespace qwen4_qk
