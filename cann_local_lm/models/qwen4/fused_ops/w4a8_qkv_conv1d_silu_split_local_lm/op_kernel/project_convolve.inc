// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

namespace qwen4_qkv_conv {
// The raw projection rounds to FP16 before entering the four-frame window.
__aicore__ inline void ProjectConvolveAndActivate(LocalTensor<half> projection, LocalTensor<float> scale,
    LocalTensor<half> bias, LocalTensor<half> history, LocalTensor<half> filter, LocalTensor<half> output,
    uint16_t rows)
{
    constexpr uint16_t lanes = 64;
    constexpr uint16_t columns = TILE_N;
    static_assert(columns % lanes == 0);
    auto* sums = reinterpret_cast<__ubuf__ half*>(projection.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr());
    auto* biases = reinterpret_cast<__ubuf__ half*>(bias.GetPhyAddr());
    auto* weights = reinterpret_cast<__ubuf__ half*>(filter.GetPhyAddr());
    auto* frames = reinterpret_cast<__ubuf__ half*>(history.GetPhyAddr());
    auto* result = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
    __VEC_SCOPE__ {
        auto floats = MicroAPI::CreateMask<float>();
        auto halves = MicroAPI::CreateMask<half>();
        auto inactive = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALLF>();
        MicroAPI::MaskReg values, unused;
        MicroAPI::Interleave<half>(values, unused, halves, inactive);
        MicroAPI::RegTensor<float> ones;
        MicroAPI::Duplicate(ones, 2.0f, floats);
        for (uint16_t column = 0; column < columns; column += lanes) {
            MicroAPI::RegTensor<half> w0, w1, w2, w3, h0, h1, h2, oldest, biasHalf;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(w0, weights + column);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(w1, weights + columns + column);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(w2, weights + 2 * columns + column);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(w3, weights + 3 * columns + column);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h0, frames + columns + column);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h1, frames + 2 * columns + column);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(h2, frames + 3 * columns + column);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(biasHalf, biases + column);
            MicroAPI::RegTensor<float> biasFloat;
            MicroAPI::Cast<float, half, kExpandLanes<MicroAPI::RegLayout::ZERO>>(biasFloat, biasHalf, floats);
            for (uint16_t row = 0; row < rows; ++row) {
                const uint32_t offset = row * columns + column;
                MicroAPI::RegTensor<float> factor, sum;
                MicroAPI::RegTensor<half> sumHalf;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(factor, scales + row);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(sumHalf, sums + offset);
                MicroAPI::Cast<float, half, kExpandLanes<MicroAPI::RegLayout::ZERO>>(sum, sumHalf, floats);
                MicroAPI::Mul(sum, sum, factor, floats);
                MicroAPI::Add(sum, sum, biasFloat, floats);
                MicroAPI::RegTensor<half> raw, conv, product, activated;
                MicroAPI::Cast<half, float, kNarrowLanes<MicroAPI::RegLayout::ZERO>>(raw, sum, floats);
                MicroAPI::Mul(conv, h0, w0, values);
                MicroAPI::MulAddDst(conv, h1, w1, values);
                MicroAPI::MulAddDst(conv, h2, w2, values);
                MicroAPI::MulAddDst(conv, raw, w3, values);
                ActivateLanes<MicroAPI::RegLayout::ZERO>(activated, conv, ones, floats);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(result + offset, activated, floats);
                oldest = h0;
                h0 = h1;
                h1 = h2;
                h2 = raw;
            }
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(frames + column, oldest, floats);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(frames + columns + column, h0, floats);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(frames + 2 * columns + column, h1, floats);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(frames + 3 * columns + column, h2, floats);
        }
    }
}
} // namespace qwen4_qkv_conv
