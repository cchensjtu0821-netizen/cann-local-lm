// Prepend nd/vec.h, as for gqa_static.cpp. Non-causal ViT attention.
// One 16-query tile holds every score in FP32 until the P*V pass.
// Process four queries together so each K or V vector is widened only once.
#define VN_FOUR(M) M(0) M(1) M(2) M(3)
__simd_vf__ inline void vnScores(__ubuf__ float* scores, __ubuf__ half* q,
                                __ubuf__ half* keys) {
    auto m=V::CreateMask<float>();
    for(uint16_t r=0;r<16;r+=4) {
        #define VN_QUERY(R) \
            F q##R##0,q##R##1,q##R##2,q##R##3; \
            loadHalf(q##R##0,q+64*(r+R),m); \
            loadHalf(q##R##1,q+64*(r+R)+16,m); \
            loadHalf(q##R##2,q+64*(r+R)+32,m); \
            loadHalf(q##R##3,q+64*(r+R)+48,m);
        VN_FOUR(VN_QUERY)
        #undef VN_QUERY
        for(uint16_t i=0;i<128;i++) {
            F k0,k1,k2,k3;
            loadHalf(k0,keys+64*i,m);
            loadHalf(k1,keys+64*i+16,m);
            loadHalf(k2,keys+64*i+32,m);
            loadHalf(k3,keys+64*i+48,m);
            #define VN_FIRST(R) F a##R; V::Mul(a##R,q##R##0,k0,m);
            #define VN_SECOND(R) V::MulAddDst(a##R,q##R##1,k1,m);
            #define VN_THIRD(R) V::MulAddDst(a##R,q##R##2,k2,m);
            #define VN_FOURTH(R) V::MulAddDst(a##R,q##R##3,k3,m);
            VN_FOUR(VN_FIRST)
            VN_FOUR(VN_SECOND)
            VN_FOUR(VN_THIRD)
            VN_FOUR(VN_FOURTH)
            #undef VN_FIRST
            #undef VN_SECOND
            #undef VN_THIRD
            #undef VN_FOURTH
            #define VN_DOT(R) { \
                F sum; V::Reduce<ReduceType::SUM>(sum,a##R,m); \
                V::StoreAlign<float,V::StoreDist::DIST_FIRST_ELEMENT_B32>( \
                    scores+1024*(r+R)+i,sum,m); \
            }
            VN_FOUR(VN_DOT)
            #undef VN_DOT
        }
    }
}

__simd_vf__ inline void vnSoftmax(__ubuf__ float* scores) {
    auto m=V::CreateMask<float>();
    for(uint16_t r=0;r<16;r++) {
        auto row=scores+1024*r;
        F peak,mx,high,acc,total,den;
        V::LoadAlign(peak,row);
        for(uint16_t j=1;j<64;j++) {
            F x; V::LoadAlign(x,row+16*j); V::Max(peak,peak,x,m);
        }
        V::Reduce<ReduceType::MAX>(mx,peak,m);
        V::Duplicate(high,mx,m);
        V::Duplicate(acc,0.f,m);
        for(uint16_t j=0;j<64;j++) {
            F x,d,s,e;
            V::LoadAlign(x,row+16*j);
            V::Sub(d,x,high,m);
            V::Muls(s,d,0.125f,m);
            V::Exp(e,s,m);
            V::Add(acc,acc,e,m);
            V::StoreAlign(row+16*j,e,m);
        }
        V::Reduce<ReduceType::SUM>(total,acc,m);
        V::Duplicate(den,total,m);
        V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
        for(uint16_t j=0;j<64;j++) {
            F e,p; V::LoadAlign(e,row+16*j); V::Div(p,e,den,m);
            V::StoreAlign(row+16*j,p,m);
        }
    }
}

template<bool FIRST,bool LAST>
__simd_vf__ inline void vnContext(__ubuf__ half* out, __ubuf__ float* partial,
                                 __ubuf__ float* scores, __ubuf__ half* values) {
    auto m=V::CreateMask<float>();
    for(uint16_t r=0;r<16;r+=4) {
        #define VN_INIT(R) \
            F a##R##0,a##R##1,a##R##2,a##R##3; \
            if constexpr(FIRST) { \
                V::Duplicate(a##R##0,0.f,m); V::Duplicate(a##R##1,0.f,m); \
                V::Duplicate(a##R##2,0.f,m); V::Duplicate(a##R##3,0.f,m); \
            } else { \
                V::LoadAlign(a##R##0,partial+64*(r+R)); \
                V::LoadAlign(a##R##1,partial+64*(r+R)+16); \
                V::LoadAlign(a##R##2,partial+64*(r+R)+32); \
                V::LoadAlign(a##R##3,partial+64*(r+R)+48); \
            }
        VN_FOUR(VN_INIT)
        #undef VN_INIT
        for(uint16_t i=0;i<128;i++) {
            F v0,v1,v2,v3;
            loadHalf(v0,values+64*i,m);
            loadHalf(v1,values+64*i+16,m);
            loadHalf(v2,values+64*i+32,m);
            loadHalf(v3,values+64*i+48,m);
            #define VN_ACC(R) { \
                F p; V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(p,scores+1024*(r+R)+i); \
                V::MulAddDst(a##R##0,p,v0,m); V::MulAddDst(a##R##1,p,v1,m); \
                V::MulAddDst(a##R##2,p,v2,m); V::MulAddDst(a##R##3,p,v3,m); \
            }
            VN_FOUR(VN_ACC)
            #undef VN_ACC
        }
        #define VN_SAVE(R) \
            if constexpr(LAST) { \
                storeHalf(out+64*(r+R),a##R##0,m); \
                storeHalf(out+64*(r+R)+16,a##R##1,m); \
                storeHalf(out+64*(r+R)+32,a##R##2,m); \
                storeHalf(out+64*(r+R)+48,a##R##3,m); \
            } else { \
                V::StoreAlign(partial+64*(r+R),a##R##0,m); \
                V::StoreAlign(partial+64*(r+R)+16,a##R##1,m); \
                V::StoreAlign(partial+64*(r+R)+32,a##R##2,m); \
                V::StoreAlign(partial+64*(r+R)+48,a##R##3,m); \
            }
        VN_FOUR(VN_SAVE)
        #undef VN_SAVE
    }
}
#undef VN_FOUR

__simd_vf__ inline void vnZeroDelta(__ubuf__ half* out) {
    auto m=V::CreateMask<float>();
    F zero; V::Duplicate(zero,0.f,m); storeHalf(out,zero,m);
}

extern "C" __global__ __aicore__ void kplm_gqa(GM_ADDR qkv,GM_ADDR position,GM_ADDR history,GM_ADDR att,GM_ADDR delta,GM_ADDR workspace,GM_ADDR tiling) {
    AscendC::InitSocState();
    GlobalTensor<half> X,Y,D;
    X.SetGlobalBuffer((__gm__ half*)qkv,1024*2304);
    Y.SetGlobalBuffer((__gm__ half*)att,1024*768);
    D.SetGlobalBuffer((__gm__ half*)delta,16);
    constexpr uint32_t Q=16, K=128, Hdim=64, N=1024, span=K*Hdim;
    constexpr auto vec=TPosition::VECCALC;
    // UB: 64 KiB scores, 32 KiB ping/pong, 4 KiB context, 2 KiB each Q and Y.
    constexpr uint32_t panelBase=Q*N*4, ctxBase=panelBase+2*span*2;
    constexpr uint32_t qBase=ctxBase+Q*Hdim*4, yBase=qBase+Q*Hdim*2;
    static_assert(yBase+Q*Hdim*2<=112*1024,"ViT attention UB capacity");
    LocalTensor<float> scores(vec,0,Q*N),partial(vec,ctxBase,Q*Hdim);
    LocalTensor<half> panel(vec,panelBase,2*span),q(vec,qBase,Q*Hdim),out(vec,yBase,Q*Hdim);
    LocalTensor<half> kv(TPosition::A1,0,2*N*Hdim);
    const DataCopyParams readKV(N,4,(2304-Hdim)/16,0);
    const DataCopyParams readQ(Q,4,(2304-Hdim)/16,0);
    const DataCopyParams writeY(Q,4,0,(768-Hdim)/16);
    const uint32_t lane=GetBlockIdx();
    for(uint32_t h=lane;h<12;h+=GetBlockNum()) {
        // Gather the two 128 KiB planes once per head. FIX then streams
        // consecutive 16 KiB panels into UB while V consumes the other slot.
        DataCopy(kv,X[768+h*Hdim],readKV);
        DataCopy(kv[N*Hdim],X[1536+h*Hdim],readKV);
        sync1<HardEvent::MTE2_FIX>();
        SetFlag<HardEvent::V_FIX>(EVENT_ID0);
        SetFlag<HardEvent::V_FIX>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        for(uint32_t row=0;row<N;row+=Q) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(q,X[row*2304+h*Hdim],readQ);
            sync1<HardEvent::MTE2_V>();
            for(uint32_t b=0;b<2*N/K;b++) {
                const uint32_t slot=b&1;
                auto buf=panel[slot*span];
                WaitFlag<HardEvent::V_FIX>(slot);
                // dav-l510's FIX normal DMA uses a byte count with int8_t.
                DataCopy(buf.ReinterpretCast<int8_t>(),kv[b*span].ReinterpretCast<int8_t>(),span*2);
                SetFlag<HardEvent::FIX_V>(slot);
                if(b==N/K) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    PipeBarrier<PIPE_V>();
                    vnSoftmax(UB(float,scores));
                }
                WaitFlag<HardEvent::FIX_V>(slot);
                auto p=UB(float,scores)+(b%(N/K))*K;
                if(b<N/K) {
                    vnScores(p,UB(half,q),UB(half,buf));
                } else {
                    PipeBarrier<PIPE_V>();
                    #define VN_PV(FIRST,LAST) vnContext<FIRST,LAST>( \
                        UB(half,out),UB(float,partial),p,UB(half,buf))
                    if(b==N/K) {
                        VN_PV(true,false);
                    } else if(b+1==2*N/K) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        VN_PV(false,true);
                    } else {
                        VN_PV(false,false);
                    }
                    #undef VN_PV
                }
                SetFlag<HardEvent::V_FIX>(slot);
            }
            sync1<HardEvent::V_MTE3>();
            DataCopy(Y[row*768+h*Hdim],out,writeY);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::V_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::V_FIX>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
    }
    if(lane==0) {
        vnZeroDelta(UB(half,out));
        sync1<HardEvent::V_MTE3>();
        DataCopy(D,out,16);
        PipeBarrier<PIPE_ALL>();
    }
}
