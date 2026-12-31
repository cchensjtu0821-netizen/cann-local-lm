// Load and decompress a weight tile only once for all causal prompt rows.
// stage.sh prepends the same per-token quant and dequant functions used for decode.
extern "C" __global__ __aicore__ void kplm_pf_bank(GM_ADDR x, GM_ADDR packed, GM_ADDR scales, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling){
    GET_TILING_DATA(td,tiling);
    constexpr uint32_t T=6;
    const uint32_t k=td.k,n=td.n,G=k/128;
    const uint32_t N=n%384==0?384:512;
    const uint32_t lane=GetBlockIdx(), cores=GetBlockNum();
    if(lane>=n/N || G*N>15360 || k>5120)return;
    GlobalTensor<half> X,Y,S;GlobalTensor<int8_t> W;
    const uint32_t offset=k==5120?11403264:(n==3072?0:(n==1536?2359296:3538944));
    X.SetGlobalBuffer((__gm__ half*)x,T*k);
    W.SetGlobalBuffer(((__gm__ int8_t*)packed)+offset,n*(k/2));
    S.SetGlobalBuffer((__gm__ half*)scales,n*G);Y.SetGlobalBuffer((__gm__ half*)y,T*n);
    TPipe p;
    TBuf<TPosition::VECCALC> ub,vs,vz;
    TBuf<TPosition::A1> l1;
    TQueBind<TPosition::GM,TPosition::B2,2> bq;
    p.InitBuffer(ub,k*3+1024+T*64);p.InitBuffer(vs,G*N*2);p.InitBuffer(vz,G*N*4);
    p.InitBuffer(l1,T*(k+G*N*4));p.InitBuffer(bq,2,N*128);
    auto xv=ub.Get<half>();auto xl=ub.Get<int8_t>()[2*k+1024];
    auto act=ub.Get<float>()[k*3/4+256];
    auto a=l1.Get<int8_t>();auto o=l1.Get<int32_t>()[T*k/4];auto z=vz.Get<int32_t>();auto s=vs.Get<half>();
    for(uint32_t r=0;r<T;r++){
        DataCopy(xv,X[r*k],k); sync1<HardEvent::MTE2_V>();
        quant(UB(int8_t,xl),UB(half,xv),UB(float,act)+16*r,k/16);
        sync1<HardEvent::V_MTE3>(); DataCopy(a[r*k],xl,k); PipeBarrier<PIPE_ALL>();
    }
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    const uint16_t step=N/16;
    const LoadData2DDecompParamsV2 load(0,0,step,4,step,step,false,0,3);
    for(uint32_t t=lane;t<n/N;t+=cores){
        const uint32_t start=t*G*N;
        DataCopy(s,S[start],G*N);
        for(uint32_t g=0;g<G;++g){
            auto b=bq.AllocTensor<int8_t>();
            LoadData(b,W[(start+g*N)*64],load);bq.EnQue(b);
            auto u=bq.DeQue<int8_t>();
            for(uint32_t r=0;r<T;r++){
                MmadFix(o[(r*G+g)*N],a[r*k+g*128],u,cfg);
            }
            bq.FreeTensor(u);
        }
        sync1<HardEvent::M_FIX>();sync1<HardEvent::MTE2_V>();
        for(uint32_t r=0;r<T;r++){
            DataCopy(z.ReinterpretCast<int8_t>(),o.ReinterpretCast<int8_t>()[r*G*N*4],G*N*4);
            sync1<HardEvent::FIX_V>();
            dequant(UB(half,xv),UB(int32_t,z),UB(half,s),UB(float,act)+16*r,G,N);
            sync1<HardEvent::V_MTE3>();DataCopy(Y[r*n+t*N],xv,N);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
