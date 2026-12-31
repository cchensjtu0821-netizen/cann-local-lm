// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "w8a8_qkv_conv1d_silu_split_local_lm_tiling.h"
#include "w8a8_prefill_cube.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#else
namespace AscendC {
namespace MicroAPI = AscendC::Reg;
}
#endif

#if defined(__has_include) && __has_include("qwen4_prefill_qkv_projected_epilogue.h")
#include "qwen4_prefill_qkv_projected_epilogue.h"
#else
#include "../../w4a8_qkv_conv1d_silu_split_local_lm/op_kernel/qwen4_prefill_qkv_projected_epilogue.h"
#endif

namespace {
using namespace AscendC;
using namespace w8a8_prefill;
namespace epilogue = qwen4_qkv_epilogue;

constexpr uint32_t kFlagFuseZ = 1U;
constexpr uint32_t kK = 2048U;
constexpr uint32_t kNQkv = 8192U;
constexpr uint32_t kNZ = 4096U;
constexpr uint32_t kHead = 128U;
constexpr uint32_t kQkHeads = 16U;
constexpr uint32_t kValueHeads = 32U;
constexpr uint32_t kQkvHeads = kNQkv / kHead;          // 64
constexpr uint32_t kZHeads = kNZ / kHead;              // 32
constexpr uint32_t kTotalPanels = kQkvHeads + kZHeads; // 96
constexpr uint32_t kChunk = 64U;
constexpr uint32_t kChunkTile = kChunk * kHead; // 8192
constexpr uint32_t kNormRows = 32U;
constexpr uint32_t kConvElems = kHead * 4U; // 512 halfs = 1024 B
constexpr uint32_t kUbBudgetBytes = 118U * 1024U;

// Pipeline L1 budget: 512 KiB (A) + 96 KiB (3x32K B) + 96 KiB (96x1K scales)
//   + 64 KiB (filtersL1) + 24 KiB (biasesL1) + 64 KiB (historyL1) = 856 KiB <= 1024 KiB.
static_assert(512U * 1024U + kBBanks * kBBankBytes + kTotalPanels * kHead * sizeof(uint64_t) +
                      kQkvHeads * kConvElems * sizeof(half) + (kNQkv + kNZ) * sizeof(half) +
                      kQkvHeads * kConvElems * sizeof(half) <=
                  1024U * 1024U,
              "W8a8QkvConv1dSiluSplit pipeline L1 overflow");
// Pipeline UB budget: 64 KiB (4x16K outUb) + 2 KiB (2x histUb) + 2 KiB (2x planes) + 2 KiB (2x stateTile)
//   + 1 KiB (filterTile) + 1 KiB (sums) + 1 KiB (x1ScaleF) + 1 KiB (2x x1ScaleH) + 0.5 KiB (2x biasUb)
//   = 74.5 KiB <= 118 KiB.
static_assert(kMaxSubs * kChunkTile * sizeof(half) + 7U * kConvElems * sizeof(half) + kNormRows * 8U * sizeof(float) +
                      kMaxSubs * kChunk * sizeof(float) + 2U * kMaxSubs * kChunk * sizeof(half) +
                      2U * kHead * sizeof(half) <=
                  kUbBudgetBytes,
              "W8a8QkvConv1dSiluSplit pipeline UB overflow");

struct Weight {
    GM_ADDR packed;
    GM_ADDR bias;
    GM_ADDR scale;
};

class PrefillQkvConv {
public:
    __aicore__ inline void Init(const W8a8QkvConvSiluSplitTiling& plan, GM_ADDR x, GM_ADDR xScale, GM_ADDR state,
                                GM_ADDR filter, GM_ADDR nextState, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR z)
    {
        plan_ = plan;
        const bool pipeline = (plan.flags & kQkvPipeline) != 0U;
        if (pipeline) {
            cube_.Init<512U, false, kTotalPanels, true>(x, xScale, kK);
            filtersL1_ = cube_.AllocateMeta(kQkvHeads * kConvElems);
            biasesL1_ = cube_.AllocateMeta(kNQkv + kNZ);
            historyL1_ = cube_.AllocateMeta(kQkvHeads * kConvElems);
            outUb_ = ub_.Alloc<half>(kMaxSubs * kChunkTile);
            histUb_ = ub_.Alloc<half>(2U * kConvElems);
            planes_ = ub_.Alloc<half>(2U * kConvElems);
            stateTile_ = ub_.Alloc<half>(2U * kConvElems);
            filterTile_ = ub_.Alloc<half>(kConvElems);
            sums_ = ub_.Alloc<float>(kNormRows * 8U);
            x1ScaleF_ = ub_.Alloc<float>(kMaxSubs * kChunk);
            x1ScaleH_ = ub_.Alloc<half>(2U * kMaxSubs * kChunk);
            biasUb_ = ub_.Alloc<half>(2U * kHead);
        } else {
            cube_.Init(x, xScale, kK);
            // Each core owns ceil(64 / coreNum) heads across all chunks (8 KiB on 8-core X90, 64 KiB on 1-core).
            const uint32_t headsPerCore = (kQkvHeads + plan.coreNum - 1U) / plan.coreNum;
            history_ = ub_.Alloc<half>(headsPerCore * kConvElems);
            stateTile_ = ub_.Alloc<half>(kConvElems);
            filterTile_ = ub_.Alloc<half>(kConvElems);
            planes_ = ub_.Alloc<half>(kConvElems);
            sums_ = ub_.Alloc<float>(kNormRows * 8U);
            x1ScaleF_ = ub_.Alloc<float>(kMaxSubs * kChunk);
            x1ScaleH_ = ub_.Alloc<half>(kMaxSubs * kChunk);
            biasUb_ = ub_.Alloc<half>(2U * kHead);
            dotUb_ = ub_.Alloc<half>(kChunkTile);
            outUb_ = ub_.Alloc<half>(kChunkTile);
        }

        state_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state), kQkvHeads * kConvElems);
        filter_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filter), kQkvHeads * kConvElems);
        nextState_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(nextState), kQkvHeads * kConvElems);
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q), static_cast<uint64_t>(plan.m) * kQkHeads * kHead);
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k), static_cast<uint64_t>(plan.m) * kQkHeads * kHead);
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v), static_cast<uint64_t>(plan.m) * kValueHeads * kHead);
        if ((plan.flags & kFlagFuseZ) != 0U) {
            z_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z), static_cast<uint64_t>(plan.m) * kNZ);
        }
    }

    __aicore__ inline void Process(const Weight& qkv, const Weight& z, uint32_t liveRows)
    {
        const uint32_t superM = cube_.SuperRows(); // 256 (4 x 64)
        uint32_t metaPing = 0U;

        for (uint32_t m0 = 0U; m0 < liveRows; m0 += superM) {
            const uint32_t rem = liveRows - m0;
            const uint32_t superCount = (rem < superM) ? rem : superM;
            cube_.LoadSuperA(m0, superCount, x1ScaleF_, x1ScaleH_);
            const uint32_t activeSubs = cube_.ActiveSubs();

            // 1. QKV + Conv1D + SiLU + QK L2Norm + Split
            cube_.SetWeight(qkv.packed, qkv.bias, qkv.scale, kNQkv);
            for (uint32_t head = GetBlockIdx(); head < kQkvHeads; head += plan_.coreNum) {
                const uint32_t n0 = head * kHead;
                const uint32_t convOff = head * kConvElems;
                auto history = history_[(head / plan_.coreNum) * kConvElems];
                auto biasSlot = biasUb_[metaPing * kHead];

                set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                cube_.LoadPanelMeta(n0, metaPing, biasSlot);
                DataCopy(filterTile_, filter_[convOff], kConvElems);
                if (m0 == 0U) {
                    DataCopy(stateTile_, state_[convOff], kConvElems);
                }
                set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                cube_.ComputePanel(n0);

                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                epilogue::Transpose128x4To4x128(filterTile_, planes_);
                if (m0 == 0U) {
                    epilogue::Transpose128x4To4x128(stateTile_, history);
                }

                for (uint32_t s = 0U; s < activeSubs; ++s) {
                    const uint32_t row = m0 + s * kChunk;
                    const uint32_t rows = cube_.SubRows(s);
                    const bool isLast = (row + rows == liveRows);

                    cube_.FixpipeSubToL1(s, metaPing, 0U);
                    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                    cube_.CopyL1ToUb(dotUb_, 0U, rows);
                    set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                    set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);

                    epilogue::FusedProjConv(outUb_, dotUb_, x1ScaleH_[s * kChunk], biasSlot, history, planes_, rows);
                    if (isLast) {
                        epilogue::Transpose4x128To128x4(history, stateTile_);
                    }
                    if (plan_.norm_qk != 0U && head < 2U * kQkHeads) {
                        for (uint32_t start = 0U; start < rows; start += kNormRows) {
                            const uint32_t count = (rows - start < kNormRows) ? rows - start : kNormRows;
                            epilogue::SiluSumSqRange(outUb_, sums_, start, 0U, count);
                            epilogue::NormScaleQuarter(outUb_, sums_, start, count, plan_.q_rms_eps);
                        }
                    } else {
                        epilogue::SiluRange(outUb_, 0U, rows);
                    }
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    StoreHead(outUb_, row, rows, head);
                    if (isLast) {
                        DataCopy(nextState_[convOff], stateTile_, kConvElems);
                    }
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                }

                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                metaPing ^= 1U;
            }

            // 2. Optional fused Z projection reusing the exact same aL1!
            if ((plan_.flags & kFlagFuseZ) != 0U) {
                cube_.SetWeight(z.packed, z.bias, z.scale, kNZ);
                constexpr uint16_t kBlock = 16U;
                const uint16_t zDstGap = static_cast<uint16_t>((kNZ - kHead) / kBlock);

                for (uint32_t col = GetBlockIdx() * kHead; col < kNZ; col += plan_.coreNum * kHead) {
                    auto biasSlot = biasUb_[metaPing * kHead];
                    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    cube_.LoadPanelMeta(col, metaPing, biasSlot);
                    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                    cube_.ComputePanel(col);

                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                    for (uint32_t s = 0U; s < activeSubs; ++s) {
                        const uint32_t row = m0 + s * kChunk;
                        const uint32_t rows = cube_.SubRows(s);

                        cube_.FixpipeSubToL1(s, metaPing, 0U);
                        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                        cube_.CopyL1ToUb(dotUb_, 0U, rows);
                        set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);

                        auto* dotPtr = reinterpret_cast<__ubuf__ half*>(dotUb_.GetPhyAddr());
                        auto* outPtr = reinterpret_cast<__ubuf__ half*>(outUb_.GetPhyAddr());
                        auto* scPtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[s * kChunk].GetPhyAddr());
                        auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasSlot.GetPhyAddr());
                        VF_CALL<EpilogueN128VF>(outPtr, dotPtr, scPtr, bPtr, static_cast<uint16_t>(rows));

                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                        const DataCopyParams copy{static_cast<uint16_t>(rows), kHead / kBlock, 0U, zDstGap};
                        DataCopy(z_[static_cast<uint64_t>(row) * kNZ + col], outUb_, copy);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                    }

                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    metaPing ^= 1U;
                }
            }
        }

        if (liveRows < plan_.m) {
            ZeroQkvChunkTail(liveRows);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    __aicore__ inline void ProcessPipeline(const Weight& qkv, const Weight& z, uint32_t liveRows)
    {
        live_ = liveRows;
        CacheMetadata(qkv, z);
        const uint32_t superM = cube_.SuperRows();
        uint32_t curScalePing = 0U;
        bool scaleFBusy = false;

        for (uint32_t m0 = 0U; m0 < live_; m0 += superM) {
            const uint32_t rem = live_ - m0;
            const uint32_t superCount = (rem < superM) ? rem : superM;

            cube_.SetWeight(qkv.packed, qkv.bias, qkv.scale, kNQkv);
            cube_.IssueSuperA<false>(m0, superCount, x1ScaleF_, scaleFBusy);
            cube_.PrimePanelRing(0U);
            // Overlap previous supertile's final Z panel epilogue with aL1 + QKV panel 0 DMA.
            DrainPending();
            cube_.FinishSuperA<false>(superCount, x1ScaleF_, x1ScaleH_[curScalePing * kMaxSubs * kChunk]);
            scaleFBusy = true;

            for (uint32_t head = 0U; head < kQkvHeads; ++head) {
                const uint32_t n0 = head * kHead;
                const bool hasNext = (head + 1U < kQkvHeads);
                const uint32_t nextN0 = hasNext ? ((head + 1U) * kHead) : 0U;
                cube_.ComputePanelStream(n0, hasNext, nextN0, *this);
                FixpipeDrainPanel(head, m0, curScalePing);
            }

            cube_.SetWeight(z.packed, z.bias, z.scale, kNZ);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            cube_.PrimePanelRing(0U);
            for (uint32_t p = 0U; p < kZHeads; ++p) {
                const uint32_t n0 = p * kHead;
                const bool hasNext = (p + 1U < kZHeads);
                const uint32_t nextN0 = hasNext ? ((p + 1U) * kHead) : 0U;
                cube_.ComputePanelStream(n0, hasNext, nextN0, *this);
                FixpipeDrainPanel(kQkvHeads + p, m0, curScalePing);
            }
            curScalePing ^= 1U;
        }

        DrainPending();
        for (uint32_t s = 0U; s < kMaxSubs; ++s) {
            if (mte3Busy_[s]) {
                Wait03<PIPE_MTE3, PIPE_FIX>(s);
                mte3Busy_[s] = false;
            }
        }
        for (uint32_t b = 0U; b < 2U; ++b) {
            if (metaVBusy_[b]) {
                Wait67<PIPE_V, PIPE_MTE1>(b);
                metaVBusy_[b] = false;
            }
            if (metaHistBusy_[b]) {
                Wait67<PIPE_MTE3, PIPE_MTE1>(b);
                metaHistBusy_[b] = false;
            }
        }
        if (scaleFBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
        if (live_ < plan_.m) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            ZeroQkvChunkTail(live_);
        }
        PipeBarrier<PIPE_MTE3>();
        cube_.DeinitDirectFix();
    }

    // K=2048 has eight banks. Consume one delayed 64-row sub-tile every two banks (0, 2, 4, 6).
    __aicore__ inline void Step(uint32_t bank)
    {
        if (pendActive_ && (bank & 1U) == 0U && pendNextSub_ < pendSubs_) {
            ConsumeSub(pendNextSub_);
            ++pendNextSub_;
            if (pendNextSub_ == pendSubs_) {
                pendActive_ = false;
            }
        }
    }

private:
    __aicore__ inline void CacheMetadata(const Weight& qkv, const Weight& z)
    {
        cube_.SetWeight(qkv.packed, qkv.bias, qkv.scale, kNQkv);
        cube_.CacheAllScales(0U);
        cube_.CacheAllBias(biasesL1_, 0U);
        cube_.SetWeight(z.packed, z.bias, z.scale, kNZ);
        cube_.CacheAllScales(kNQkv);
        cube_.CacheAllBias(biasesL1_, kNQkv);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        for (uint32_t head = 0U; head < kQkvHeads; ++head) {
            const uint32_t offset = head * kConvElems;
            DataCopy(stateTile_, state_[offset], kConvElems);
            DataCopy(filterTile_, filter_[offset], kConvElems);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            epilogue::Transpose128x4To4x128(stateTile_, histUb_);
            epilogue::Transpose128x4To4x128(filterTile_, planes_);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            DataCopy(historyL1_[offset], histUb_, kConvElems);
            DataCopy(filtersL1_[offset], planes_, kConvElems);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
        wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
    }

    __aicore__ inline void DrainPending()
    {
        while (pendActive_ && pendNextSub_ < pendSubs_) {
            ConsumeSub(pendNextSub_);
            ++pendNextSub_;
        }
        pendActive_ = false;
    }

    __aicore__ inline void FixpipeDrainPanel(uint32_t panel, uint32_t m0, uint32_t scalePing)
    {
        DrainPending();
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        cube_.LoadFbufScale(panel);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        const uint32_t subs = cube_.ActiveSubs();
        for (uint32_t s = 0U; s < subs; ++s) {
            if (mte3Busy_[s]) {
                Wait03<PIPE_MTE3, PIPE_FIX>(s);
                mte3Busy_[s] = false;
            }
            cube_.FixpipeSubToUb(outUb_[s * kChunkTile], s);
            Set03<PIPE_FIX, PIPE_V>(s);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        const uint32_t mSlot = metaPing_;
        metaPing_ ^= 1U;
        if (metaVBusy_[mSlot]) {
            Wait67<PIPE_V, PIPE_MTE1>(mSlot);
            metaVBusy_[mSlot] = false;
        }
        if (metaHistBusy_[mSlot]) {
            Wait67<PIPE_MTE3, PIPE_MTE1>(mSlot);
            metaHistBusy_[mSlot] = false;
        }
        DataCopy(biasUb_[mSlot * kHead], biasesL1_[panel * kHead], kHead);
        if (panel < kQkvHeads) {
            const uint32_t convOff = panel * kConvElems;
            DataCopy(planes_[mSlot * kConvElems], filtersL1_[convOff], kConvElems);
            DataCopy(histUb_[mSlot * kConvElems], historyL1_[convOff], kConvElems);
        }
        Set67<PIPE_MTE1, PIPE_V>(mSlot);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        pendActive_ = true;
        pendPanel_ = panel;
        pendM0_ = m0;
        pendSubs_ = subs;
        pendScalePing_ = scalePing;
        pendMetaSlot_ = mSlot;
        pendNextSub_ = 0U;
        for (uint32_t s = 0U; s < subs; ++s) {
            pendSubRows_[s] = cube_.SubRows(s);
        }
    }

    __aicore__ inline void ConsumeSub(uint32_t s)
    {
        const uint32_t row = pendM0_ + s * kChunk;
        const uint32_t rows = pendSubRows_[s];
        const uint32_t mSlot = pendMetaSlot_;
        auto tile = outUb_[s * kChunkTile];
        auto scaleSlice = x1ScaleH_[pendScalePing_ * kMaxSubs * kChunk + s * kChunk];
        auto biasSlot = biasUb_[mSlot * kHead];

        Wait03<PIPE_FIX, PIPE_V>(s);
        if (s == 0U) {
            Wait67<PIPE_MTE1, PIPE_V>(mSlot);
        }
        const bool isLastSub = (s + 1U == pendSubs_);
        if (pendPanel_ < kQkvHeads) {
            const uint32_t convOff = pendPanel_ * kConvElems;
            auto history = histUb_[mSlot * kConvElems];
            auto planes = planes_[mSlot * kConvElems];
            auto state = stateTile_[mSlot * kConvElems];
            // FusedProjConv loads all four input rows before storing that quad.
            epilogue::FusedProjConv(tile, tile, scaleSlice, biasSlot, history, planes, rows);
            const bool isLastRow = (row + rows == live_);
            if (isLastRow) {
                epilogue::Transpose4x128To128x4(history, state);
            }
            if (pendPanel_ < 2U * kQkHeads) {
                for (uint32_t start = 0U; start < rows; start += kNormRows) {
                    const uint32_t count = (rows - start < kNormRows) ? (rows - start) : kNormRows;
                    epilogue::SiluSumSqRange(tile, sums_, start, 0U, count);
                    epilogue::NormScaleQuarter(tile, sums_, start, count, plan_.q_rms_eps);
                }
            } else {
                epilogue::SiluRange(tile, 0U, rows);
            }
            if (isLastSub) {
                Set67<PIPE_V, PIPE_MTE1>(mSlot);
                metaVBusy_[mSlot] = true;
            }
            Set03<PIPE_V, PIPE_MTE3>(s);
            Wait03<PIPE_V, PIPE_MTE3>(s);
            StoreHead(tile, row, rows, pendPanel_);
            if (isLastSub) {
                if (isLastRow) {
                    DataCopy(nextState_[convOff], state, kConvElems);
                } else {
                    DataCopy(historyL1_[convOff], history, kConvElems);
                }
                Set67<PIPE_MTE3, PIPE_MTE1>(mSlot);
                metaHistBusy_[mSlot] = true;
            }
        } else {
            auto* dot = reinterpret_cast<__ubuf__ half*>(tile.GetPhyAddr());
            auto* scPtr = reinterpret_cast<__ubuf__ half*>(scaleSlice.GetPhyAddr());
            auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasSlot.GetPhyAddr());
            VF_CALL<EpilogueN128VF>(dot, dot, scPtr, bPtr, static_cast<uint16_t>(rows));
            if (isLastSub) {
                Set67<PIPE_V, PIPE_MTE1>(mSlot);
                metaVBusy_[mSlot] = true;
            }
            Set03<PIPE_V, PIPE_MTE3>(s);
            Wait03<PIPE_V, PIPE_MTE3>(s);
            constexpr uint16_t gap = static_cast<uint16_t>((kNZ - kHead) / 16U);
            const DataCopyParams copy{static_cast<uint16_t>(rows), kHead / 16U, 0U, gap};
            DataCopy(z_[static_cast<uint64_t>(row) * kNZ + (pendPanel_ - kQkvHeads) * kHead], tile, copy);
        }
        Set03<PIPE_MTE3, PIPE_FIX>(s);
        mte3Busy_[s] = true;
    }

    uint32_t live_ = 0U;
    uint32_t metaPing_ = 0U;
    bool mte3Busy_[kMaxSubs] = {false, false, false, false};
    bool metaVBusy_[2] = {false, false};
    bool metaHistBusy_[2] = {false, false};
    bool pendActive_ = false;
    uint32_t pendPanel_ = 0U;
    uint32_t pendM0_ = 0U;
    uint32_t pendSubs_ = 0U;
    uint32_t pendScalePing_ = 0U;
    uint32_t pendMetaSlot_ = 0U;
    uint32_t pendNextSub_ = 0U;
    uint32_t pendSubRows_[kMaxSubs] = {0U, 0U, 0U, 0U};

    __aicore__ inline void StoreHead(const LocalTensor<half>& out, uint32_t row, uint32_t rows, uint32_t head)
    {
        const uint32_t chunk = row / kChunk;
        const uint32_t intra = (row % kChunk) * kHead;
        if (head < kQkHeads) {
            const uint64_t off = static_cast<uint64_t>(chunk * kQkHeads + head) * kChunkTile + intra;
            DataCopy(q_[off], out, rows * kHead);
        } else if (head < 2U * kQkHeads) {
            const uint64_t off = static_cast<uint64_t>(chunk * kQkHeads + head - kQkHeads) * kChunkTile + intra;
            DataCopy(k_[off], out, rows * kHead);
        } else {
            const uint64_t off = static_cast<uint64_t>(chunk * kValueHeads + head - 2U * kQkHeads) * kChunkTile + intra;
            DataCopy(v_[off], out, rows * kHead);
        }
    }

    __aicore__ inline void ZeroQkvChunkTail(uint32_t liveRows)
    {
        // Downstream GdnResidentPrefillLocalLM only reads chunks [0, AlignUp(liveRows, 64)),
        // and all Z consumers (GdnOutFusedW8a8LocalLM / GdnRmsNormSiluMulQuantLocalLM) clamp to liveRows.
        // Zero only the partial 64-row Q/K/V chunk tail so LoadPair2's 64-row DMA burst sees clean zeros.
        const uint32_t intra = liveRows % kChunk;
        if (intra == 0U) {
            return;
        }
        const uint32_t count = kChunk - intra;
        Duplicate(outUb_, static_cast<half>(0.0f), count * kHead);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        for (uint32_t head = GetBlockIdx(); head < kQkvHeads; head += plan_.coreNum) {
            StoreHead(outUb_, liveRows, count, head);
        }
    }

    W8a8QkvConvSiluSplitTiling plan_{};
    SuperCube cube_;
    LocalMemAllocator<Hardware::UB> ub_;
    LocalTensor<half> history_, histUb_, stateTile_, filterTile_, planes_, x1ScaleH_, biasUb_, dotUb_, outUb_;
    LocalTensor<half> filtersL1_, biasesL1_, historyL1_;
    LocalTensor<float> sums_, x1ScaleF_;
    GlobalTensor<half> state_, filter_, nextState_, q_, k_, v_, z_;
};
} // namespace

extern "C" __global__ __aicore__ void w8a8_qkv_conv1d_silu_split_local_lm(
    GM_ADDR x, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR state, GM_ADDR filter,
    GM_ADDR last_live_row, GM_ADDR z_packed_x2, GM_ADDR z_bias, GM_ADDR z_x2_scale, GM_ADDR q, GM_ADDR next_state,
    GM_ADDR k, GM_ADDR v, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(W8a8QkvConvSiluSplitTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockIdx() >= plan.coreNum || plan.m < kChunk || plan.m > 8192U || plan.m % kChunk != 0U ||
        plan.n != kNQkv || plan.k != kK || x == nullptr || packed_x2 == nullptr || bias == nullptr ||
        x1_scale == nullptr || x2_scale == nullptr || state == nullptr || filter == nullptr ||
        last_live_row == nullptr || q == nullptr || next_state == nullptr || k == nullptr || v == nullptr) {
        return;
    }
    if ((plan.flags & kFlagFuseZ) != 0U &&
        (z_packed_x2 == nullptr || z_bias == nullptr || z_x2_scale == nullptr || z == nullptr)) {
        return;
    }
    const bool pipeline = (plan.flags & kQkvPipeline) != 0U;
    if (pipeline &&
        (plan.m < 256U || plan.m > 8192U || (plan.m % 256U) != 0U || plan.coreNum != 1U || plan.norm_qk != 1U ||
         plan.cache_input != 1U || plan.flags != (kQkvPipeline | kQkvFourSlotsAndZ))) {
        return;
    }
    const int32_t last = w8a8::ReadInt32(last_live_row);
    if (last < 0 || static_cast<uint32_t>(last) >= plan.m) {
        return;
    }
    PrefillQkvConv kernel;
    kernel.Init(plan, x, x1_scale, state, filter, next_state, q, k, v, z);
    const Weight qkvWeight{packed_x2, bias, x2_scale};
    const Weight zWeight{z_packed_x2, z_bias, z_x2_scale};
    if (pipeline) {
        kernel.ProcessPipeline(qkvWeight, zWeight, static_cast<uint32_t>(last) + 1U);
    } else {
        kernel.Process(qkvWeight, zWeight, static_cast<uint32_t>(last) + 1U);
    }
}
