// stage.sh prepends cube.cpp up to its first extern "C" line.
// Each VF processes two prompt rows and two independent 16-channel vectors.
// Their weight scales are identical. The accumulator for each channel still
// visits the groups in ascending order, with a separate FP32 multiply and add.
template<bool FIRST, bool LAST>
__simd_vf__ inline void pfPair(__ubuf__ half* dst, __ubuf__ float* partial,
    __ubuf__ int32_t* z, __ubuf__ half* scales, __ubuf__ float* act,
    uint16_t width, uint16_t groups) {
    auto mask=V::CreateMask<float>();
    F a0,a1;
    if constexpr(LAST) {
        V::LoadAlign(a0,act);
        V::LoadAlign(a1,act+16);
    }
    const uint32_t stride=groups*width;
    for(uint16_t i=0;i<width/32;i++) {
        const uint32_t col=32*i;
        F r00,r01,r10,r11;
        if constexpr(FIRST) {
            V::Duplicate(r00,0.f,mask); V::Duplicate(r01,0.f,mask);
            V::Duplicate(r10,0.f,mask); V::Duplicate(r11,0.f,mask);
        } else {
            V::LoadAlign(r00,partial+col); V::LoadAlign(r01,partial+col+16);
            V::LoadAlign(r10,partial+width+col); V::LoadAlign(r11,partial+width+col+16);
        }
        for(uint16_t j=0;j<groups;j++) {
            const uint32_t at=j*width+col;
            F s0,s1;
            loadHalf(s0,scales+at,mask); loadHalf(s1,scales+at+16,mask);
            #define PF_TERM(R,C) { \
                V::RegTensor<int32_t> w; F f,p; \
                V::LoadAlign(w,z+R*stride+at+C*16); \
                V::Cast<float,int32_t,zf>(f,w,mask); \
                V::Mul(p,s##C,f,mask); V::Add(r##R##C,r##R##C,p,mask); \
            }
            PF_TERM(0,0) PF_TERM(0,1) PF_TERM(1,0) PF_TERM(1,1)
            #undef PF_TERM
        }
        if constexpr(LAST) {
            V::Mul(r00,r00,a0,mask); V::Mul(r01,r01,a0,mask);
            V::Mul(r10,r10,a1,mask); V::Mul(r11,r11,a1,mask);
            storeHalf(dst+col,r00,mask); storeHalf(dst+col+16,r01,mask);
            storeHalf(dst+width+col,r10,mask); storeHalf(dst+width+col+16,r11,mask);
        } else {
            V::StoreAlign(partial+col,r00,mask); V::StoreAlign(partial+col+16,r01,mask);
            V::StoreAlign(partial+width+col,r10,mask); V::StoreAlign(partial+width+col+16,r11,mask);
        }
    }
}

extern "C" __global__ __aicore__ void kplm_pf_bank(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(td,tiling);
    constexpr uint32_t T=6;
    static_assert(T==6 || T==14,"Only the two registered even prompt sizes are supported");
    const uint32_t k=td.k,n=td.n,G=k/128;
    const uint32_t N=n==10240?512:384;
    const uint32_t lane=GetBlockIdx(),cores=GetBlockNum(),tiles=n/N;
    if(lane>=tiles || !((k==1536 && (n==1536 || n==3072 || n==10240)) ||
                        (k==5120 && n==1536))) return;
    const uint32_t offset=k==5120?11403264:(n==3072?0:(n==1536?2359296:3538944));
    GlobalTensor<half> X,Y,S; GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)x,T*k); Y.SetGlobalBuffer((__gm__ half*)y,T*n);
    W.SetGlobalBuffer(((__gm__ int8_t*)packed)+offset,n*(k/2));
    S.SetGlobalBuffer((__gm__ half*)scales,n*G);
    AscendC::InitSocState();

    // A chunk fits both (6 groups x 512) and (8 groups x 384). Two L1
    // chunks each hold all T rows. Two smaller UB slots hold just two rows.
    const uint32_t C=k==1536?6:8, span=C*N;
    constexpr uint32_t Kmax=5120,Nmax=512,spanMax=3072;
    constexpr auto vec=TPosition::VECCALC;
    constexpr uint32_t actBase=6*Kmax, zBase=actBase+T*64;
    constexpr uint32_t scaleBase=zBase+4*spanMax*4, outBase=scaleBase+2*spanMax*2;
    static_assert(outBase+4*Nmax*2<=112*1024,"UB capacity");
    static_assert(T*Nmax*4<=actBase,"FP32 partials reuse quantization scratch");
    LocalTensor<half> xv(vec,0,2*Kmax),s(vec,scaleBase,2*spanMax),out(vec,outBase,4*Nmax);
    LocalTensor<int8_t> xl(vec,4*Kmax,2*Kmax);
    LocalTensor<float> act(vec,actBase,16*T),partial(vec,0,T*Nmax);
    LocalTensor<int32_t> z(vec,zBase,4*spanMax);
    LocalTensor<int8_t> a(TPosition::A1,0,T*Kmax),b(TPosition::B2,0,2*Nmax*128);
    LocalTensor<int32_t> o(TPosition::A1,T*Kmax,2*T*spanMax);
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    const uint16_t step=N/16;
    const LoadData2DDecompParamsV2 load(0,0,step,4,step,step,false,0,3);
    const DataCopyParams storePair(2,step,0,(n-N)/16);
    #define PF_SEED(E) SetFlag<HardEvent::E>(EVENT_ID0);SetFlag<HardEvent::E>(EVENT_ID1)
    PF_SEED(M_MTE2); PF_SEED(V_MTE2); PF_SEED(MTE3_V); PF_SEED(V_FIX);
    #undef PF_SEED
    for(uint32_t r=0;r<T;r++){
        const uint32_t slot=r&1, h=slot*Kmax;
        WaitFlag<HardEvent::V_MTE2>(slot);
        DataCopy(xv[h],X[r*k],k);
        SetFlag<HardEvent::MTE2_V>(slot); WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        quant(UB(int8_t,xl[h]),UB(half,xv[h]),UB(float,act)+16*r,k/16);
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot); WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(a[r*k],xl[h],k);
        SetFlag<HardEvent::MTE3_V>(slot);
    }
    // Allow the first weight load to run before the final quantized row
    // reaches L1. The first MTE2 -> M event then orders all activation reads.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    uint32_t chunk=0,pair=0;
    for(uint32_t t=lane;t<tiles;t+=cores) {
        for(uint32_t g=0;g<G;g+=C) {
            const uint32_t base=(t*G+g)*N,sh=chunk*span,oh=chunk*T*span;
            // The V release from two chunks ago also orders reuse of that
            // chunk's L1 slot, via V -> MTE2 -> M. No separate FIX -> M wait.
            WaitFlag<HardEvent::V_MTE2>(chunk);
            DataCopy(s[sh],S[base],span);
            for(uint32_t j=0;j<C;j++) {
                const uint32_t slot=j&1,bh=slot*Nmax*128;
                WaitFlag<HardEvent::M_MTE2>(slot);
                LoadData(b[bh],W[(base+j*N)*64],load);
                if(t==lane && g==0 && j==0) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE2_M>(slot); WaitFlag<HardEvent::MTE2_M>(slot);
                for(uint32_t r=0;r<T;r++)
                    MmadFix(o[oh+r*span+j*N],a[r*k+(g+j)*128],b[bh],cfg);
                SetFlag<HardEvent::M_MTE2>(slot);
            }
            SetFlag<HardEvent::M_FIX>(chunk); WaitFlag<HardEvent::M_FIX>(chunk);
            for(uint32_t r=0;r<T;r+=2) {
                const uint32_t zh=pair*2*span,yh=pair*2*N;
                WaitFlag<HardEvent::V_FIX>(pair);
                // dav-l510 L1 -> UB copies use byte counts with int8 tensors.
                DataCopy(z[zh].ReinterpretCast<int8_t>(),o[oh+r*span].ReinterpretCast<int8_t>(),2*span*4);
                SetFlag<HardEvent::FIX_V>(pair); WaitFlag<HardEvent::FIX_V>(pair);
                #define PF_REDUCE(FIRST,LAST) pfPair<FIRST,LAST>(UB(half,out[yh]),UB(float,partial)+r*N, \
                    UB(int32_t,z[zh]),UB(half,s[sh]),UB(float,act)+16*r,N,C)
                if(g==0) {
                    PF_REDUCE(true,false);
                } else if(g+C==G) {
                    WaitFlag<HardEvent::MTE3_V>(pair);
                    PF_REDUCE(false,true);
                    SetFlag<HardEvent::V_MTE3>(pair); WaitFlag<HardEvent::V_MTE3>(pair);
                    DataCopy(Y[r*n+t*N],out[yh],storePair);
                    SetFlag<HardEvent::MTE3_V>(pair);
                } else {
                    PF_REDUCE(false,false);
                }
                #undef PF_REDUCE
                SetFlag<HardEvent::V_FIX>(pair);
                pair^=1;
            }
            SetFlag<HardEvent::V_MTE2>(chunk);
            chunk^=1;
        }
    }
    #define PF_DRAIN(E) WaitFlag<HardEvent::E>(EVENT_ID0);WaitFlag<HardEvent::E>(EVENT_ID1)
    PF_DRAIN(M_MTE2); PF_DRAIN(V_MTE2); PF_DRAIN(MTE3_V); PF_DRAIN(V_FIX);
    #undef PF_DRAIN
    PipeBarrier<PIPE_ALL>();
}
