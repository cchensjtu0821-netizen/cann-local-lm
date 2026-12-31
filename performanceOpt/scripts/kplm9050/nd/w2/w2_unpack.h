#pragma once
// Include after kernel_operator.h. dav-l510 has 64-byte vector registers.
// Both paths read 64*blocks bytes and write 256*blocks bytes in disjoint UB
// regions. For one 128x128 tile pass blocks=64. The caller owns the fences
// MTE2->V, V->MTE3 (UB->B1), MTE3->MTE1 (B1->B2), and MTE1->M.
namespace KplmW2 {
namespace R = AscendC::Reg;
using B = R::RegTensor<int8_t>;
using U = R::RegTensor<uint32_t>;

// Setting the top six bits gives code-4. Adding 2 produces code-2.
// For two's-complement input apply this mapping twice to flip the sign bit.
template<bool TWOS>
__simd_callee__ inline void decode(B& out, B& in, B& high, R::MaskReg& m) {
    B t;
    R::Or(t, in, high, m);
    if constexpr (TWOS) {
        B biased, neg;
        R::Adds(biased, t, (int8_t)2, m);
        R::Or(neg, biased, high, m);
        R::Adds(out, neg, (int8_t)2, m);
    } else {
        R::Adds(out, t, (int8_t)2, m);
    }
}

template<bool ADJACENT>
__simd_callee__ inline void expand(__ubuf__ int8_t* dst, __ubuf__ int8_t* src, uint16_t blocks) {
    auto m8 = R::CreateMask<int8_t>();
    auto m32 = R::CreateMask<uint32_t>();
    constexpr auto zero = R::GetMaskMergeMode<R::MaskMergeMode::ZEROING>();
    B high;
    R::Duplicate(high, (int8_t)-4, m8);
    for (uint16_t i = 0; i < blocks; ++i) {
        B raw, s1, s2, s3, a, b, c, d;
        R::LoadAlign(raw, src + 64*i);
        // The dav_5161 implementation uses vshrs directly for uint32_t.
        // Only each byte's low two bits survive, so cross-byte bits vanish.
        vshrs((U&)s1, (U&)raw, (int16_t)2, m32, zero);
        vshrs((U&)s2, (U&)raw, (int16_t)4, m32, zero);
        vshrs((U&)s3, (U&)raw, (int16_t)6, m32, zero);
        decode<ADJACENT>(a, raw, high, m8);
        decode<ADJACENT>(b, s1, high, m8);
        decode<ADJACENT>(c, s2, high, m8);
        decode<ADJACENT>(d, s3, high, m8);
        if constexpr (ADJACENT) {
            B ac0, ac1, bd0, bd1;
            R::Interleave(ac0, ac1, a, c);
            R::Interleave(bd0, bd1, b, d);
            R::StoreAlign<int8_t,R::StoreDist::DIST_INTLV_B8>(dst + 256*i, ac0, bd0, m8);
            R::StoreAlign<int8_t,R::StoreDist::DIST_INTLV_B8>(dst + 256*i + 128, ac1, bd1, m8);
        } else {
            R::StoreAlign(dst + 256*i, a, m8);
            R::StoreAlign(dst + 256*i + 64, b, m8);
            R::StoreAlign(dst + 256*i + 128, c, m8);
            R::StoreAlign(dst + 256*i + 192, d, m8);
        }
    }
}

// Repack quant.py's bytes (already in Cube order) without changing scales:
// p = np.frombuffer(raw, dtype='u1').reshape(-1, 64)
// v = np.empty((len(p), 256), dtype='u1')
// for j in range(4): v[:, j::4] = ((p >> (2*j)) & 3) ^ 2
// a,b,c,d = v.reshape(-1,4,64).transpose(1,0,2)
// planes = (a | (b << 2) | (c << 4) | (d << 6)).tobytes()
__simd_vf__ inline void unpack(__ubuf__ int8_t* dst, __ubuf__ int8_t* src, uint16_t blocks) {
    expand<false>(dst, src, blocks);
}

// Direct input from quant.py, adjacent K lanes, signed low pair first.
__simd_vf__ inline void unpackAdjacent(__ubuf__ int8_t* dst, __ubuf__ int8_t* src, uint16_t blocks) {
    expand<true>(dst, src, blocks);
}
} // namespace KplmW2
