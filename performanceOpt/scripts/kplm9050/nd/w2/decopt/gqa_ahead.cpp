// 12 query heads, 6 KV heads, 128 lanes per head. Each core owns three queries.
// The position buffer carries cos[128], sin[128], and a bounded cache index.
__simd_vf__ inline void ropeNorm(__ubuf__ half* out,__ubuf__ half* x,__ubuf__ half* cs, uint32_t query){
    auto m=V::CreateMask<float>(); auto h=V::CreateMask<half>();
    F ss,d;V::Duplicate(ss,0.f,m);
    for(uint16_t i=0;i<8;i++){
        F a,b;loadHalf(a,x+16*i,m);V::Mul(b,a,a,m);V::Add(ss,ss,b,m);
    }
    divisor(d,ss,1.f/128,m);
    for(uint16_t i=0;i<4;i++){
        F a,b,u,v; H l,r,c,s,lc,rs,rc,ls,q1,q2;
        loadHalf(a,x+16*i,m);loadHalf(b,x+64+16*i,m);
        V::Div(u,a,d,m);V::Div(v,b,d,m);V::Cast<half,float,fh>(l,u,m);V::Cast<half,float,fh>(r,v,m);
        V::LoadAlign<half,V::LoadDist::DIST_UNPACK_B16>(c,cs+16*i);
        V::LoadAlign<half,V::LoadDist::DIST_UNPACK_B16>(s,cs+128+16*i);
        V::Mul(lc,l,c,h);V::Mul(rs,r,s,h);V::Mul(rc,r,c,h);V::Mul(ls,l,s,h);
        V::Sub(q1,lc,rs,h);V::Add(q2,rc,ls,h);
        if(query){
            V::Muls(q1,q1,(half)0.0883883476483f,h);V::Muls(q2,q2,(half)0.0883883476483f,h);
        }
        V::StoreAlign<half,V::StoreDist::DIST_PACK_B32>(out+16*i,q1,m);
        V::StoreAlign<half,V::StoreDist::DIST_PACK_B32>(out+64+16*i,q2,m);
    }
}
// The optional path keeps each 128-element head in eight registers. Do not
// reassociate FP32 sums: the two paths should produce identical cached states.
#define HEAD_SLICES(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
__simd_vf__ inline void score(__ubuf__ float* scores,__ubuf__ half* q,__ubuf__ half* keys,uint16_t count){
    auto m=V::CreateMask<float>();
    F neg;V::Duplicate(neg,-10000.f,m);
    V::StoreAlign(scores+((count-1)/16)*16,neg,m);
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_STORE>();
#ifdef KPLM_UNROLL_GQA
    #define READ_QUERY(J) F q##J; loadHalf(q##J,q+16*J,m);
    HEAD_SLICES(READ_QUERY)
    #undef READ_QUERY
#endif
    for(uint16_t i=0;i<count;i++){
        F acc,r; V::Duplicate(acc,0.f,m);
#ifdef KPLM_UNROLL_GQA
        #define DOT_SLICE(J) { F b,u; loadHalf(b,keys+128*i+16*J,m); V::Mul(u,q##J,b,m); V::Add(acc,acc,u,m); }
        HEAD_SLICES(DOT_SLICE)
        #undef DOT_SLICE
#else
        for(uint16_t j=0;j<8;j++){
            F a,b,u;loadHalf(a,q+16*j,m);loadHalf(b,keys+128*i+16*j,m);
            V::Mul(u,a,b,m);V::Add(acc,acc,u,m);
        }
#endif
        V::Reduce<ReduceType::SUM>(r,acc,m);
        V::StoreAlign<float,V::StoreDist::DIST_FIRST_ELEMENT_B32>(scores+i,r,m);
    }
}
__simd_vf__ inline void softmax(__ubuf__ float* scores, uint16_t rows){
    auto m=V::CreateMask<float>();
    F peak,mx,br,acc,total,den;
    V::Duplicate(peak,-10000.f,m);V::Duplicate(acc,0.f,m);
    for(uint16_t i=0;i<rows;i++){
        F a;V::LoadAlign(a,scores+16*i);V::Max(peak,peak,a,m);
    }
    V::Reduce<ReduceType::MAX>(mx,peak,m);V::Duplicate(br,mx,m);
    for(uint16_t i=0;i<rows;i++){
        F a,x,t;V::LoadAlign(a,scores+16*i);V::Sub(x,a,br,m);V::Exp(t,x,m);
        V::Add(acc,acc,t,m);V::StoreAlign(scores+16*i,t,m);
    }
    V::Reduce<ReduceType::SUM>(total,acc,m);V::Duplicate(den,total,m);
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    for(uint16_t i=0;i<rows;i++){
        F t,u;H h;
        V::LoadAlign(t,scores+16*i);V::Div(u,t,den,m);
        V::Cast<half,float,fh>(h,u,m);V::Cast<float,half,hf>(t,h,m);
        V::StoreAlign(scores+16*i,t,m);
    }
}
__simd_vf__ inline void contextVec(__ubuf__ half* out,__ubuf__ float* scores,__ubuf__ half* values,uint16_t count){
    auto m=V::CreateMask<float>();
#ifdef KPLM_UNROLL_GQA
    #define ZERO_ACC(J) F z##J; V::Duplicate(z##J,0.f,m);
    HEAD_SLICES(ZERO_ACC)
    #undef ZERO_ACC
    for(uint16_t i=0;i<count;i++){
        F prob; V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(prob,scores+i);
        #define WEIGHTED_SUM(J) { F val,p; loadHalf(val,values+128*i+16*J,m); V::Mul(p,prob,val,m); V::Add(z##J,z##J,p,m); }
        HEAD_SLICES(WEIGHTED_SUM)
        #undef WEIGHTED_SUM
    }
    #define STORE_ACC(J) storeHalf(out+16*J,z##J,m);
    HEAD_SLICES(STORE_ACC)
    #undef STORE_ACC
#else
    for(uint16_t j=0;j<8;j++){
        F acc;V::Duplicate(acc,0.f,m);
        for(uint16_t i=0;i<count;i++){
            F val,prob,p;loadHalf(val,values+128*i+16*j,m);
            V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(prob,scores+i);
            V::Mul(p,prob,val,m);V::Add(acc,acc,p,m);
        }
        storeHalf(out+16*j,acc,m);
    }
#endif
}
#undef HEAD_SLICES
extern "C" __global__ __aicore__ void kplm_gqa(GM_ADDR qkv,GM_ADDR position,GM_ADDR history,GM_ADDR att,GM_ADDR delta,GM_ADDR workspace,GM_ADDR tiling){
    GlobalTensor<half> X,R,KV,Y,D;
    X.SetGlobalBuffer((__gm__ half*)qkv,3072); R.SetGlobalBuffer((__gm__ half*)position,288);
    KV.SetGlobalBuffer((__gm__ half*)history,393216);Y.SetGlobalBuffer((__gm__ half*)att,1536);
    D.SetGlobalBuffer((__gm__ half*)delta,1536);
    // Four equal lanes. Each lane handles one adjacent Q pair first,
    // then one of Q[8..11]. The last two KV heads are shared across lanes.
    const uint32_t lane=GetBlockIdx();
    if(lane>=4) return;
    AscendC::InitSocState();
    // Byte ranges: [0,2432) params, Q/K inputs, rotated queries and outputs.
    // [2560,4608) two score rows. For up to 224 tokens, K and V occupy
    // disjoint byte ranges [5120,62464) and [62464,119808). Longer
    // histories reuse [5120,70656) and wait for all K consumers first.
    constexpr uint32_t base=2560,window=224,capacity=base+2*window*128;
    static_assert(capacity*2<=120*1024 && 2*window>=256,"GQA UB capacity");
    LocalTensor<half> t(TPosition::VECCALC,0,capacity);
    LocalTensor<float> f(TPosition::VECCALC,2560,512);
    auto buf=t[base];
    DataCopy(t,R,288);sync1<HardEvent::MTE2_S>();
    const uint32_t pos=uint32_t(t.ReinterpretCast<uint16_t>().GetValue(256))&255;
    const bool ahead=pos<window;
    auto values=t[ahead?base+window*128:base];
    for(uint32_t pass=0;pass<2;pass++){
        const uint32_t h=pass?8+lane:2*lane;
        const uint32_t kv=h/2, width=pass?128:256;
        DataCopy(t[320],X[h*128],width);
        DataCopy(t[576],X[1536+kv*128],128);
        sync1<HardEvent::MTE2_V>();
        if(pos)DataCopy(buf,KV[kv*32768],pos*128);
        auto a=UB(half,t);auto bank=UB(half,buf);
        ropeNorm(a+704,a+320,a,1);
        if(!pass)ropeNorm(a+832,a+448,a,1);
        ropeNorm(bank+pos*128,a+576,a,0);
        sync1<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        // The preceding MTE2 -> V event covers keys only. Issue values
        // before score, then wait for them just before the context VF.
        if(ahead){
            if(pos)DataCopy(values,KV[(6+kv)*32768],pos*128);
            DataCopy(values[pos*128],X[2304+kv*128],128);
        }
        // The even Q owner writes each new K and V exactly once.
        if(!(h&1)){sync1<HardEvent::V_MTE3>();DataCopy(D[kv*128],buf[pos*128],128);}
        score(UB(float,f),a+704,bank,pos+1);
        if(!pass)score(UB(float,f)+256,a+832,bank,pos+1);
        if(ahead){
            PipeBarrier<PIPE_V>(); // order score stores before softmax loads
        } else {
            PipeBarrier<PIPE_ALL>(); // finish QK and K delta before K reuse
            DataCopy(values,KV[(6+kv)*32768],pos*128);
            DataCopy(values[pos*128],X[2304+kv*128],128);
        }
        softmax(UB(float,f),(pos+16)/16);
        if(!pass)softmax(UB(float,f)+256,(pos+16)/16);
        sync1<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        contextVec(a+960,UB(float,f),UB(half,values),pos+1);
        if(!pass)contextVec(a+1088,UB(float,f)+256,UB(half,values),pos+1);
        sync1<HardEvent::V_MTE3>();
        DataCopy(Y[h*128],t[960],width);
        if(!(h&1))DataCopy(D[768+kv*128],values[pos*128],128);
        PipeBarrier<PIPE_ALL>();
    }
}
