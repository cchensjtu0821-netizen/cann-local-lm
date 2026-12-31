// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "decode_conv.h"
#include "w8a8_decode_burst.h"

namespace decode_conv {
using namespace AscendC;
constexpr uint32_t kPanelsPerChunk = w8a8::kMaxChunkN / CONV_TILE_N; // 4 panels of 512
constexpr uint32_t kWindowSize = 2U * PANEL + SLOTS * CONV_TILE_N;
constexpr uint32_t kOutputSize = SLOTS * (PANEL + CONV_TILE_N);
// Double-buffered per-panel rawBuf (2 x 2 x 2048 halfs = 16 KiB) keeps total UB <= 103 KiB.
constexpr uint32_t kConvUbBytes = 2U * PANEL * sizeof(uint32_t) +
    (4U * PANEL + kWindowSize + 2U * kOutputSize) * sizeof(half);
static_assert(w8a8::kMaxChunkN == kPanelsPerChunk * CONV_TILE_N && CHANNELS % w8a8::kMaxChunkN == 0U,
              "Each projection chunk must contain complete convolution panels");
static_assert(w8a8::DecodeBurst::kUbBytes + kConvUbBytes <= 128U * 1024U, "Decode UB overflow");

struct ConvOutput {
    GlobalTensor<half> state;
    GlobalTensor<half> filter;
    GlobalTensor<half> y;
    GlobalTensor<half> next;
    LocalTensor<uint32_t> indices;
    LocalTensor<half> rawBuf;
    LocalTensor<half> window;
    LocalTensor<half> outputBuf;

    __aicore__ inline void Init(LocalMemAllocator<Hardware::UB>& ub)
    {
        indices = ub.Alloc<uint32_t>(2U * PANEL);
        rawBuf = ub.Alloc<half>(4U * PANEL);
        window = ub.Alloc<half>(kWindowSize);
        outputBuf = ub.Alloc<half>(2U * kOutputSize);
        BuildConvIndices(indices, indices[PANEL]);
    }

    __aicore__ inline void Prefetch(uint32_t, uint32_t) {}

    __aicore__ inline void Store(w8a8::DecodeChunk& data)
    {
        const uint32_t panels = data.cols / CONV_TILE_N;
        auto weights = window[PANEL + SLOTS * CONV_TILE_N];
        const DataCopyParams storeY{data.rows, CONV_TILE_N / 16U, 0U, (CHANNELS - CONV_TILE_N) / 16U};
        const DataCopyParams storeState{data.rows, PANEL / 16U, 0U, (STATE_ELEMS - PANEL) / 16U};

        // Prime panel 0 state + filter asynchronously.
        IssuePanelMeta(data.base, 0U);
        w8a8::SetPipeEv45<HardEvent::MTE2_V>(0U);

        bool outMte3Busy[2] = {false, false};
        for (uint32_t panel = 0U; panel < panels; ++panel) {
            const uint32_t slot = panel & 1U;
            const uint32_t nextSlot = slot ^ 1U;
            const uint32_t offset = panel * CONV_TILE_N;
            const uint32_t col = data.base + offset;

            if (panel + 1U < panels) {
                if (panel >= 1U) {
                    w8a8::WaitPipeEv45<HardEvent::V_MTE2>(nextSlot);
                }
                IssuePanelMeta(data.base + (panel + 1U) * CONV_TILE_N, nextSlot);
                w8a8::SetPipeEv45<HardEvent::MTE2_V>(nextSlot);
            }

            w8a8::WaitPipeEv45<HardEvent::MTE2_V>(slot);
            auto raw = rawBuf[slot * 2U * PANEL];
            auto checkpoints = outputBuf[slot * kOutputSize];
            auto result = checkpoints[SLOTS * PANEL];
            if (outMte3Busy[slot]) {
                w8a8::WaitBankEv<HardEvent::MTE3_V>(slot);
                outMte3Busy[slot] = false;
            }
            PipeBarrier<PIPE_V>();
            Gather(window, raw, indices, 0, PANEL);
            Gather(weights, raw[PANEL], indices, 0, PANEL);
            if (panel + 2U < panels) {
                w8a8::SetPipeEv45<HardEvent::V_MTE2>(slot);
            }
            data.ProjectTo(window[PANEL], offset, CONV_TILE_N);
            PipeBarrier<PIPE_V>();
            qwen4_narrow_conv_math::Convolve(window[CONV_TILE_N], weights, result, data.rows);
            PipeBarrier<PIPE_V>();
            ActivateMicro(result, data.rows * CONV_TILE_N);
            for (uint32_t row = 0U; row < data.rows; ++row) {
                Gather(checkpoints[row * PANEL], window[(row + 1U) * CONV_TILE_N], indices[PANEL], 0, PANEL);
            }

            w8a8::SetBankEv<HardEvent::V_MTE3>(slot);
            w8a8::WaitBankEv<HardEvent::V_MTE3>(slot);
            DataCopy(y[col], result, storeY);
            DataCopy(next[col * TAPS], checkpoints, storeState);
            w8a8::SetBankEv<HardEvent::MTE3_V>(slot);
            outMte3Busy[slot] = true;
        }
        if (outMte3Busy[0]) {
            w8a8::WaitBankEv<HardEvent::MTE3_V>(0U);
        }
        if (outMte3Busy[1]) {
            w8a8::WaitBankEv<HardEvent::MTE3_V>(1U);
        }
    }

private:
    __aicore__ inline void IssuePanelMeta(uint32_t col, uint32_t slot)
    {
        auto raw = rawBuf[slot * 2U * PANEL];
        DataCopy(raw, state[col * TAPS], PANEL);
        DataCopy(raw[PANEL], filter[col * TAPS], PANEL);
    }
};
} // namespace decode_conv

// NOLINTNEXTLINE(cpp/function-metrics) AscendC kernel ABI requires flat GM_ADDR arguments
extern "C" __global__ __aicore__ void w8a8_qkv_conv1d_decode_local_lm(
    GM_ADDR x1, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale,
    GM_ADDR x2_scale, GM_ADDR state, GM_ADDR filter, GM_ADDR committed_slot, GM_ADDR y, GM_ADDR next_state,
    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace decode_conv;
    REGISTER_TILING_DEFAULT(W8a8DenseTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockNum() == 0U || GetBlockIdx() != 0U || plan.m < 1U || plan.m > SLOTS ||
        plan.k != 2048U || plan.n != CHANNELS) {
        return;
    }
    const int32_t selected = w8a8::ReadInt32(committed_slot);
    if (selected < 0 || selected >= static_cast<int32_t>(SLOTS)) {
        return;
    }
    ConvOutput output;
    const auto stateOffset = static_cast<uint32_t>(selected) * STATE_ELEMS;
    output.state.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state) + stateOffset, STATE_ELEMS);
    output.filter.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filter), STATE_ELEMS);
    output.y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), plan.m * CHANNELS);
    output.next.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(next_state), SLOTS * STATE_ELEMS);

    LocalMemAllocator<Hardware::UB> ub;
    w8a8::DecodeBurst projection;
    projection.Init(ub, {x1, packed_x2, bias, x1_scale, x2_scale, y}, plan);
    output.Init(ub);
    projection.Run(output);
}
