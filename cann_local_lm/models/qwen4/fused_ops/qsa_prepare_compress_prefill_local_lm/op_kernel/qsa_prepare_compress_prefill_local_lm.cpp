// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_prepare.h"
#include "qwen4_compress.h"

extern "C" __global__ __aicore__ void qsa_prepare_compress_prefill_local_lm(
    GM_ADDR qAndGate, GM_ADDR kProjection, GM_ADDR vProjection, GM_ADDR indexProjection,
    GM_ADDR rotary, GM_ADDR qGain, GM_ADDR kGain, GM_ADDR indexGain, GM_ADDR tail,
    GM_ADDR groupRotary, GM_ADDR groupGain, GM_ADDR extent, GM_ADDR lastLiveRow,
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR indexQuery,
    GM_ADDR patches, GM_ADDR checkpoints, GM_ADDR appendInfo, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4QsaPrepareTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    qwen4_prepare::Prepare<false>(qAndGate, kProjection, vProjection, indexProjection, rotary,
        qGain, kGain, indexGain, lastLiveRow, query, key, value, gate, indexQuery, nullptr, plan);
    // Both phases own the full UB. Complete the final stores before recycling the buffers.
    qwen4_hc::Fence<HardEvent::MTE3_MTE2>();
    qwen4_hc::Fence<HardEvent::MTE3_V>();
    qwen4_hc::Fence<HardEvent::MTE3_S>();
    const Qwen4QsaCompressTiling compression{
        plan.rows, plan.rows / qwen4_qsa::kGroupTokens, plan.epsilon, plan.reserved};
    qwen4_compress::Compress(indexProjection, tail, groupRotary, groupGain, extent, lastLiveRow,
        patches, checkpoints, appendInfo, compression, plan.indexStride);
}
