// Build by prepending nd/vec.h. All UB offsets below count FP16 elements.
__simd_vf__ inline void vitAdd(__ubuf__ half* out, __ubuf__ half* x, __ubuf__ half* b) {
    auto m = V::CreateMask<half>();
    for (uint16_t j = 0; j < 6144 / 32; ++j) {
        H a, v, s;
        V::LoadAlign(a, x + 32*j);
        V::LoadAlign(v, b + 32*j);
        V::Add(s, a, v, m);
        V::StoreAlign(out + 32*j, s, m);
    }
}

// Center before accumulating variance. Four independent FP32 partial sums
// shorten the accumulation chains, especially for the 12288-channel bridge.
template<uint16_t W, uint16_t ROWS>
__simd_vf__ inline void vitLayerNorm(__ubuf__ half* out, __ubuf__ half* x, __ubuf__ half* weight) {
    auto m = V::CreateMask<float>();
    for (uint16_t r = 0; r < ROWS; ++r) {
        F a, b, c, d, s, br, mean;
        V::Duplicate(a, 0.f, m); V::Duplicate(b, 0.f, m);
        V::Duplicate(c, 0.f, m); V::Duplicate(d, 0.f, m);
        for (uint16_t j = 0; j < W / 64; ++j) {
            F v0, v1, v2, v3;
            loadHalf(v0, x + r*W + 64*j, m);      loadHalf(v1, x + r*W + 64*j + 16, m);
            loadHalf(v2, x + r*W + 64*j + 32, m); loadHalf(v3, x + r*W + 64*j + 48, m);
            V::Add(a, a, v0, m); V::Add(b, b, v1, m);
            V::Add(c, c, v2, m); V::Add(d, d, v3, m);
        }
        V::Add(a, a, b, m); V::Add(c, c, d, m); V::Add(a, a, c, m);
        V::Reduce<ReduceType::SUM>(s, a, m); V::Duplicate(br, s, m);
        V::Muls(mean, br, 1.f / W, m);
        V::Duplicate(a, 0.f, m); V::Duplicate(b, 0.f, m);
        V::Duplicate(c, 0.f, m); V::Duplicate(d, 0.f, m);
        for (uint16_t j = 0; j < W / 64; ++j) {
            #define VIT_VARIANCE(ACC, OFFSET) { \
                F v, delta, square; loadHalf(v, x + r*W + 64*j + OFFSET, m); \
                V::Sub(delta, v, mean, m); V::Mul(square, delta, delta, m); \
                V::Add(ACC, ACC, square, m); \
            }
            VIT_VARIANCE(a, 0) VIT_VARIANCE(b, 16)
            VIT_VARIANCE(c, 32) VIT_VARIANCE(d, 48)
            #undef VIT_VARIANCE
        }
        V::Add(a, a, b, m); V::Add(c, c, d, m); V::Add(a, a, c, m);
        F stddev, one, inv;
        divisor(stddev, a, 1.f / W, m); // sqrt(sum(delta^2) / W + 1e-6)
        V::Duplicate(one, 1.f, m); V::Div(inv, one, stddev, m);
        for (uint16_t j = 0; j < W / 16; ++j) {
            F v, gamma, beta, delta, normalized, scaled, y;
            loadHalf(v, x + r*W + 16*j, m);
            loadHalf(gamma, weight + 16*j, m); loadHalf(beta, weight + W + 16*j, m);
            V::Sub(delta, v, mean, m); V::Mul(normalized, delta, inv, m);
            V::Mul(scaled, normalized, gamma, m); V::Add(y, scaled, beta, m);
            storeHalf(out + r*W + 16*j, y, m);
        }
    }
}

extern "C" __global__ __aicore__ void kplm_add_norm(GM_ADDR x, GM_ADDR other, GM_ADDR sum,
    GM_ADDR norm, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(td, tiling);
    const uint32_t mode = td.k, lane = GetBlockIdx();
    if (mode > 3 || lane >= 4) return;
    constexpr uint32_t count = 1024*768, large = 12288, tile = 6144;
    GlobalTensor<half> X, B, S, Y;
    X.SetGlobalBuffer((__gm__ half*)x, count);
    B.SetGlobalBuffer((__gm__ half*)other, mode == 3 ? 2*large : (mode == 1 ? 1536 : count));
    S.SetGlobalBuffer((__gm__ half*)sum, count);
    Y.SetGlobalBuffer((__gm__ half*)norm, count);
    AscendC::InitSocState();
    LocalTensor<half> ub(TPosition::VECCALC, 0, 4*large);
    auto p = UB(half, ub);
    if (mode == 3) {
        // [8,4,8,3072] -> [8,8,4,3072]. Each output row gathers four
        // horizontal groups of four adjacent patches from four image rows.
        DataCopy(ub[2*large], B, 2*large);
        for (uint32_t row = lane*16; row < (lane+1)*16; ++row) {
            const uint32_t src = (row/8 * 32 + row%8) * 3072;
            for (uint32_t j = 0; j < 4; ++j)
                DataCopy(ub[j*3072], X[src + j*8*3072], 3072);
            sync1<HardEvent::MTE2_V>();
            vitLayerNorm<12288, 1>(p + large, p, p + 2*large);
            sync1<HardEvent::V_MTE3>();
            DataCopy(S[row*large], ub, large);
            DataCopy(Y[row*large], ub[large], large);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    // Two eight-row slots, each with x, addend and output. The affine
    // parameters are loaded once per core outside these slots.
    if (mode == 1) DataCopy(ub[6*tile], B, 1536);
    constexpr uint32_t tiles = count / (4*tile);
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t slot = i & 1, off = (lane*tiles + i)*tile, base = slot*3*tile;
        if (i >= 2) WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(ub[base], X[off], tile);
        if (mode != 1) DataCopy(ub[base + tile], B[off], tile);
        SetFlag<HardEvent::MTE2_V>(slot); WaitFlag<HardEvent::MTE2_V>(slot);
        if (mode == 1) vitLayerNorm<768, 8>(p + base + 2*tile, p + base, p + 6*tile);
        else vitAdd(p + base + 2*tile, p + base, p + base + tile);
        SetFlag<HardEvent::V_MTE3>(slot); WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(S[off], ub[mode == 1 ? base : base + 2*tile], tile);
        DataCopy(Y[off], ub[base + 2*tile], tile);
        if (i + 2 < tiles) SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    PipeBarrier<PIPE_ALL>();
}
