// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "gdn_out_fused_w8a8_tiling.h"
#include "qwen4_gdn_batch_quant.h"
#include "w8a8_prefill_cube.h"

namespace {
using namespace AscendC;
using namespace w8a8_prefill;
using gdn_quant::ProcessGdnBatchVF;

constexpr uint32_t kInput = 4096U;
constexpr uint32_t kOutput = 2048U;
constexpr uint32_t kMinRows = 128U;
constexpr uint32_t kSuperSubs = 3U;
constexpr uint32_t kSuperRows = kSuperSubs * kTileM; // 192 rows resident in L1 (768 KiB)
constexpr uint32_t kNumPanels = kOutput / kTileN;    // 16 N-panels
constexpr uint32_t kBatchesPerPanel = 6U;            // 6 x 2 rows = 12 rows/panel -> 192 rows / 16 panels
constexpr uint32_t kUbBudgetBytes = 118U * 1024U;

static_assert(kOutput * sizeof(half) == kInput, "A8 and FP16 output rows must have equal byte widths");
static_assert(kInput / kBankK == 16U, "K=4096 must span 16 K-banks");
static_assert(kBatchesPerPanel * 2U * kNumPanels == kSuperRows,
              "Each 16-panel N sweep must cover one 192-row supertile");
static_assert(kSuperSubs * kTileM * kInput + kBBanks * kBBankBytes + kOutput * sizeof(uint64_t) +
                      kOutput * sizeof(half) <=
                  1024U * 1024U,
              "GdnOutFusedW8a8 L1 overflow");
// UB: 48 KiB (3x16K outUb) + 64 KiB (2x16K value + 2x16K gate/codes alias) + 0.75 KiB (2x steps)
//   + 0.75 KiB (scale) + 0.5 KiB (2x biasUb) + 0.25 KiB (gain) + 0.375 KiB (scratch) = 114.625 KiB <= 118 KiB
static_assert(kSuperSubs * kTileElems * sizeof(half) + 4U * (2U * kInput) * sizeof(half) +
                      2U * kSuperRows * sizeof(half) + kSuperRows * sizeof(float) + 2U * kTileN * sizeof(half) +
                      128U * sizeof(half) + 96U * sizeof(float) <=
                  kUbBudgetBytes,
              "GdnOutFusedW8a8 UB overflow");

// Fully overlapped 192-row producer: stages next supertile's A8 rows into the untouched future stripe
// of y in GM behind Cube (100% async after supertile 0), aliasing codes[slot] onto gate[slot] after
// ProcessRowNormGate finishes reading gate[slot] and executes V::LocalMemBar.
struct Producer {
    GlobalTensor<half> recurrent;
    GlobalTensor<half> z;
    GlobalTensor<int8_t> codesGm;
    LocalTensor<half> value[2];
    LocalTensor<half> gate[2];
    LocalTensor<half> gain;
    LocalTensor<int8_t> codes[2];
    LocalTensor<float> scale;
    LocalTensor<float> scratch;
    float epsilon = 1e-6f;
    uint32_t ping = 0U;
    bool busy[2] = {false, false};
    uint32_t curBase = 0U;
    uint32_t target = 0U;
    uint32_t produced = 0U;

    __aicore__ inline void Init(LocalMemAllocator<Hardware::UB>& ub, GM_ADDR rec, GM_ADDR zAddr, GM_ADDR gainAddr,
                                GM_ADDR yAddr, uint32_t planM, uint32_t live, float eps)
    {
        epsilon = eps;
        const uint64_t liveElems = static_cast<uint64_t>(live) * kInput;
        recurrent = qwen4_hc::HalfTensor(rec, liveElems);
        z = qwen4_hc::HalfTensor(zAddr, liveElems);
        codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(yAddr), static_cast<uint64_t>(planM) * kInput);
        for (uint32_t i = 0U; i < 2U; ++i) {
            value[i] = ub.Alloc<half>(2U * kInput);
            gate[i] = ub.Alloc<half>(2U * kInput);
            codes[i] = gate[i].ReinterpretCast<int8_t>();
        }
        gain = ub.Alloc<half>(128U);
        scratch = ub.Alloc<float>(96U);
        scale = ub.Alloc<float>(kSuperRows);
        DataCopy(gain, qwen4_hc::HalfTensor(gainAddr, 128U), 128U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    }

    __aicore__ inline void BeginTarget(uint32_t base, uint32_t count)
    {
        curBase = base;
        target = count;
        produced = 0U;
    }

    __aicore__ inline void IssuePair(uint32_t rowInTile)
    {
        const uint32_t slot = ping;
        ping ^= 1U;
        const uint32_t n = (rowInTile + 1U < target) ? 2U : 1U;
        if (busy[slot]) {
            Wait45<PIPE_MTE3, PIPE_MTE2>(slot);
            busy[slot] = false;
        }
        const uint64_t offset = static_cast<uint64_t>(curBase + rowInTile) * kInput;
        DataCopy(value[slot], recurrent[offset], n * kInput);
        DataCopy(gate[slot], z[offset], n * kInput);
        Set45<PIPE_MTE2, PIPE_V>(slot);
        Wait45<PIPE_MTE2, PIPE_V>(slot);
        auto* xPtr = reinterpret_cast<__ubuf__ half*>(value[slot].GetPhyAddr());
        auto* zPtr = reinterpret_cast<__ubuf__ half*>(gate[slot].GetPhyAddr());
        auto* gPtr = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
        auto* cPtr = reinterpret_cast<__ubuf__ int8_t*>(codes[slot].GetPhyAddr());
        auto* sPtr = reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr()) + rowInTile;
        auto* tmp = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr());
        if (n == 2U) {
            VF_CALL<ProcessGdnBatchVF<2U>>(xPtr, zPtr, gPtr, cPtr, sPtr, tmp, epsilon);
        } else {
            VF_CALL<ProcessGdnBatchVF<1U>>(xPtr, zPtr, gPtr, cPtr, sPtr, tmp, epsilon);
        }
        Set45<PIPE_V, PIPE_MTE3>(slot);
        Wait45<PIPE_V, PIPE_MTE3>(slot);
        DataCopy(codesGm[offset], codes[slot], n * kInput);
        Set45<PIPE_MTE3, PIPE_MTE2>(slot);
        busy[slot] = true;
    }

    __aicore__ inline void StepBatch()
    {
        if (produced < target) {
            IssuePair(produced);
            produced += 2U;
        }
    }

    __aicore__ inline void DrainAndWait()
    {
        while (produced < target) {
            IssuePair(produced);
            produced += 2U;
        }
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (busy[s]) {
                Wait45<PIPE_MTE3, PIPE_MTE2>(s);
                busy[s] = false;
            }
        }
    }
};

struct FusedStepper {
    Producer* producer;
    DirectEpilogue<true>* epilogue;

    __aicore__ inline void Step(uint32_t bank)
    {
        // Interleave 6 producer pairs (banks 0,2,5,8,10,13) and 3 epilogue subs (banks 1,6,11).
        if (bank == 0U || bank == 2U || bank == 5U || bank == 8U || bank == 10U || bank == 13U) {
            producer->StepBatch();
        } else if (bank == 1U || bank == 6U || bank == 11U) {
            epilogue->StepOne();
        }
    }
};

struct Projection {
    SuperCube cube;
    Producer producer;
    DirectEpilogue<true> ep;
    LocalTensor<half> output;
    LocalTensor<half> steps;
    LocalTensor<half> biasUb;
    LocalTensor<half> biasL1;
    GlobalTensor<half> y;

    __aicore__ inline void Run(uint32_t live)
    {
        // Preload all weight scales (16 KiB) and biases (4 KiB) into L1 once.
        cube.CacheAllScales();
        cube.CacheAllBias(biasL1);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        ep.Init(output, steps, biasUb, biasL1, y, kOutput, kSuperRows);
        FusedStepper stepper{&producer, &ep};

        // Prime supertile 0 (up to 192 rows) into y[0..firstCount) and scale[0..firstCount).
        const uint32_t firstCount = (live < kSuperRows) ? live : kSuperRows;
        producer.BeginTarget(0U, firstCount);
        producer.DrainAndWait();

        uint32_t curScalePing = 0U;
        for (uint32_t base = 0U; base < live; base += kSuperRows) {
            const uint32_t rem = live - base;
            const uint32_t count = (rem < kSuperRows) ? rem : kSuperRows;

            if (base > 0U) {
                producer.DrainAndWait();
            }
            cube.IssueSuperA<true>(base, count, producer.scale, false);
            cube.PrimePanelRing(0U);
            // Overlap previous supertile's final panel epilogue + GM store with aL1 + bL1 DMA.
            ep.DrainAll();
            cube.FinishSuperA<true>(count, producer.scale, steps[curScalePing * kSuperRows]);

            const uint32_t nextBase = base + kSuperRows;
            if (nextBase < live) {
                const uint32_t nextRem = live - nextBase;
                producer.BeginTarget(nextBase, (nextRem < kSuperRows) ? nextRem : kSuperRows);
            } else {
                producer.BeginTarget(0U, 0U);
            }

            for (uint32_t nt = 0U; nt < kNumPanels; ++nt) {
                const uint32_t n0 = nt * kTileN;
                const bool hasNext = (nt + 1U < kNumPanels);
                const uint32_t nextN0 = hasNext ? ((nt + 1U) * kTileN) : 0U;
                cube.ComputePanelStream(n0, hasNext, nextN0, stepper);
                ep.FixpipeDrainPanel(cube, nt, base, n0, curScalePing);
            }
            curScalePing ^= 1U;
        }
        producer.DrainAndWait();
        ep.Finish();
        PipeBarrier<PIPE_MTE3>();
        cube.DeinitDirectFix();
    }
};
} // namespace

extern "C" __global__ __aicore__ void gdn_out_fused_w8a8_local_lm(GM_ADDR recurrent, GM_ADDR z, GM_ADDR gain,
                                                                  GM_ADDR weight, GM_ADDR bias, GM_ADDR scale,
                                                                  GM_ADDR lastLive, GM_ADDR y, GM_ADDR workspace,
                                                                  GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GdnOutFusedW8a8Tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockIdx() != 0U || plan.m < kMinRows || plan.m > 8192U || plan.m % kMinRows != 0U || plan.k != kInput ||
        plan.n != kOutput || !recurrent || !z || !gain || !weight || !bias || !scale || !lastLive || !y) {
        return;
    }
    const int32_t last = w8a8::ReadInt32(lastLive);
    if (last < 0 || static_cast<uint32_t>(last) >= plan.m) {
        return;
    }
    const uint32_t live = static_cast<uint32_t>(last) + 1U;
    Projection op;
    LocalMemAllocator<Hardware::UB> ub;
    op.output = ub.Alloc<half>(kSuperSubs * kTileElems);
    op.steps = ub.Alloc<half>(2U * kSuperRows);
    op.biasUb = ub.Alloc<half>(2U * kTileN);
    op.y = qwen4_hc::HalfTensor(y, static_cast<uint64_t>(plan.m) * kOutput);
    op.cube.Init<768U, false, kNumPanels, true>(y, nullptr, kInput);
    op.biasL1 = op.cube.AllocateMeta(kOutput);
    op.cube.SetWeight(weight, bias, scale, kOutput);
    op.producer.Init(ub, recurrent, z, gain, y, plan.m, live, plan.epsilon);
    op.Run(live);
}
