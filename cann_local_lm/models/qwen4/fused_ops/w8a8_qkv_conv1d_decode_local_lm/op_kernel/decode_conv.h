// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "w8a8_projection.h"

// Use the same MicroAPI or Reg namespace as the projection for the shared convolution.
namespace qwen4_narrow_conv_math {
namespace MicroAPI = w8a8::V;
}
#if defined(__has_include) && __has_include("qwen4_decode_qkv_conv_math.h")
#include "qwen4_decode_qkv_conv_math.h"
#else
#include "../../w4a8_qkv_conv1d_decode_local_lm/op_kernel/qwen4_decode_qkv_conv_math.h"
#endif

namespace decode_conv {
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = w8a8::V;

constexpr uint32_t CONV_TILE_N = qwen4_narrow_conv_math::kTile;
constexpr uint32_t CHANNELS = 8192U;
constexpr uint32_t TAPS = 4U;
constexpr uint32_t SLOTS = 4U;
constexpr uint32_t PANEL = TAPS * CONV_TILE_N;
constexpr uint32_t STATE_ELEMS = CHANNELS * TAPS;
constexpr uint32_t LANES_F32 = 64U;
static_assert(CONV_TILE_N == 512U, "Gather indices expect 512 channels per tile");
static_assert(w8a8::kTileN == 128U, "Each vector holds one projection row");

constexpr MicroAPI::CastTrait CAST_F32_F16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT,
};
constexpr MicroAPI::CastTrait CAST_F16_F32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE,
};

__aicore__ inline void ActivateMicro(LocalTensor<half> values, uint32_t count)
{
    using namespace AscendC;
    auto* ptr = reinterpret_cast<__ubuf__ half*>(values.GetPhyAddr());
    const uint16_t chunks = static_cast<uint16_t>(count / LANES_F32);
    __VEC_SCOPE__ {
        auto all = MicroAPI::CreateMask<float>();
        auto allH = MicroAPI::CreateMask<half>();
        MicroAPI::RegTensor<float> ones;
        MicroAPI::Duplicate(ones, 1.0f, all);
        for (uint16_t j = 0; j < chunks; ++j) {
            MicroAPI::RegTensor<half> xH, sH, yH;
            MicroAPI::RegTensor<float> xF, denom, sig;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(xH, ptr + j * LANES_F32);
            MicroAPI::Cast<float, half, CAST_F16_F32>(xF, xH, all);
            MicroAPI::Muls(denom, xF, -1.0f, all);
            MicroAPI::Exp(denom, denom, all);
            MicroAPI::Adds(denom, denom, 1.0f, all);
            MicroAPI::Div(sig, ones, denom, all);
            MicroAPI::Cast<half, float, CAST_F32_F16>(sH, sig, all);
            MicroAPI::Mul(yH, xH, sH, allH);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(ptr + j * LANES_F32, yH, all);
        }
    }
}

__aicore__ inline void BuildConvIndices(LocalTensor<uint32_t> unpackIdx, LocalTensor<uint32_t> packIdx)
{
    using namespace AscendC;
    auto* uDst = reinterpret_cast<__ubuf__ int32_t*>(unpackIdx.GetPhyAddr());
    auto* pDst = reinterpret_cast<__ubuf__ int32_t*>(packIdx.GetPhyAddr());
    for (uint32_t i = 0; i < LANES_F32; ++i) {
        uDst[i] = static_cast<int32_t>(i * 8U);
    }
    for (uint32_t c = 0; c < 16U; ++c) {
        const int32_t b = static_cast<int32_t>(c * 2U);
        pDst[c * 4U + 0U] = b;
        pDst[c * 4U + 1U] = b + 1024;
        pDst[c * 4U + 2U] = b + 2048;
        pDst[c * 4U + 3U] = b + 3072;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    __VEC_SCOPE__ {
        auto all = MicroAPI::CreateMask<int32_t>();
        MicroAPI::RegTensor<int32_t> uBase, uCur, u1, u2, u3;
        MicroAPI::DataCopy(uBase, uDst);
        for (uint16_t k = 0; k < static_cast<uint16_t>(CONV_TILE_N / LANES_F32); ++k) {
            MicroAPI::Adds(uCur, uBase, static_cast<int32_t>(k * 512U), all);
            MicroAPI::Adds(u1, uCur, int32_t{2}, all);
            MicroAPI::Adds(u2, uCur, int32_t{4}, all);
            MicroAPI::Adds(u3, uCur, int32_t{6}, all);
            const uint32_t off = static_cast<uint32_t>(k) * LANES_F32;
            MicroAPI::DataCopy(uDst + 0U * CONV_TILE_N + off, uCur, all);
            MicroAPI::DataCopy(uDst + 1U * CONV_TILE_N + off, u1, all);
            MicroAPI::DataCopy(uDst + 2U * CONV_TILE_N + off, u2, all);
            MicroAPI::DataCopy(uDst + 3U * CONV_TILE_N + off, u3, all);
        }
        MicroAPI::RegTensor<int32_t> pCur;
        MicroAPI::DataCopy(pCur, pDst);
        for (uint16_t k = 1; k < static_cast<uint16_t>(PANEL / LANES_F32); ++k) {
            MicroAPI::Adds(pCur, pCur, int32_t{32}, all);
            MicroAPI::DataCopy(pDst + static_cast<uint32_t>(k) * LANES_F32, pCur, all);
        }
    }
    PipeBarrier<PIPE_V>();
}

} // namespace decode_conv
