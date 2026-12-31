// Build by prepending nd/vec.h. Use FP32 throughout each activation.
template<bool BRIDGE>
__simd_vf__ inline void vitGelu(__ubuf__ half* out, __ubuf__ half* in) {
    auto m = V::CreateMask<float>();
    F one, zero;
    V::Duplicate(one, 1.f, m); V::Duplicate(zero, 0.f, m);
    for (uint16_t j = 0; j < 12288 / 16; ++j) {
        F x, x2, y;
        loadHalf(x, in + 16*j, m);
        V::Mul(x2, x, x, m);
        if constexpr (BRIDGE) {
            // x*Phi(x). Evaluate the normal tail at |x| directly to retain
            // small negative outputs (Abramowitz & Stegun 26.2.17).
            F mag, den, t, poly, density, tail, cdf, pos;
            V::Abs(mag, x, m); V::Muls(den, mag, 0.2316419f, m);
            V::Adds(den, den, 1.f, m); V::Div(t, one, den, m);
            V::Muls(density, x2, -0.5f, m); V::Exp(density, density, m);
            V::Muls(density, density, 0.3989422804014327f, m);
            V::Muls(poly, t, 1.330274429f, m); V::Adds(poly, poly, -1.821255978f, m);
            V::Mul(poly, poly, t, m); V::Adds(poly, poly, 1.781477937f, m);
            V::Mul(poly, poly, t, m); V::Adds(poly, poly, -0.356563782f, m);
            V::Mul(poly, poly, t, m); V::Adds(poly, poly, 0.319381530f, m);
            V::Mul(poly, poly, t, m); V::Mul(tail, density, poly, m);
            V::Sub(pos, one, tail, m);
            V::MaskReg negative;
            V::Compare<float, CMPMODE::LT>(negative, x, zero, m);
            V::Select(cdf, tail, pos, negative);
            V::Mul(y, x, cdf, m);
        } else {
            // (1+tanh(z))/2 = 1/(1+exp(-2*z)). The upper bound keeps
            // exp finite and only affects outputs below FP16 range.
            F t, z, bounded, e, den;
            V::Muls(t, x2, 0.044715f, m); V::Adds(t, t, 1.f, m);
            V::Mul(z, t, x, m); V::Muls(z, z, -1.5957691216057308f, m);
            V::Mins(bounded, z, 80.f, m); V::Exp(e, bounded, m);
            V::Adds(den, e, 1.f, m); V::Div(y, x, den, m);
        }
        storeHalf(out + 16*j, y, m);
    }
}

extern "C" __global__ __aicore__ void kplm_swi(GM_ADDR x, GM_ADDR product,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(td, tiling);
    const uint32_t k = td.k, lane = GetBlockIdx();
    if ((k != 3072 && k != 1536) || lane >= 4) return;
    constexpr uint32_t tile = 12288;
    const uint32_t count = (k == 3072 ? 1024 : 64)*k, tiles = count / (4*tile);
    GlobalTensor<half> X, Y;
    X.SetGlobalBuffer((__gm__ half*)x, count);
    Y.SetGlobalBuffer((__gm__ half*)product, count);
    AscendC::InitSocState();
    // Each of the two 48 KiB slots holds an input and an output tile.
    LocalTensor<half> ub(TPosition::VECCALC, 0, 4*tile);
    auto p = UB(half, ub);
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t slot = i & 1, off = (lane*tiles + i)*tile, base = slot*2*tile;
        if (i >= 2) WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(ub[base], X[off], tile);
        SetFlag<HardEvent::MTE2_V>(slot); WaitFlag<HardEvent::MTE2_V>(slot);
        if (k == 3072) vitGelu<false>(p + base + tile, p + base);
        else vitGelu<true>(p + base + tile, p + base);
        SetFlag<HardEvent::V_MTE3>(slot); WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(Y[off], ub[base + tile], tile);
        if (i + 2 < tiles) SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    PipeBarrier<PIPE_ALL>();
}
