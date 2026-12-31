extern "C" __global__ __aicore__ void kplm_pf_add_norm(GM_ADDR x,GM_ADDR b,GM_ADDR sum,GM_ADDR norm,GM_ADDR workspace,GM_ADDR tiling){
    constexpr uint32_t T=6;
    GlobalTensor<half> A,B,C,D;
    A.SetGlobalBuffer((__gm__ half*)x,1536*T);B.SetGlobalBuffer((__gm__ half*)b,1536*T);
    C.SetGlobalBuffer((__gm__ half*)sum,1536*T);D.SetGlobalBuffer((__gm__ half*)norm,1536*T);
    TPipe p;TBuf<TPosition::VECCALC> ub;p.InitBuffer(ub,12288);auto a=ub.Get<half>();
    for(uint32_t r=GetBlockIdx();r<T;r+=GetBlockNum()){
        DataCopy(a,A[r*1536],1536);DataCopy(a[1536],B[r*1536],1536);sync1<HardEvent::MTE2_V>();
        auto t=UB(half,a);addNorm(t+3072,t+4608,t,t+1536);
        sync1<HardEvent::V_MTE3>();DataCopy(C[r*1536],a[3072],1536);DataCopy(D[r*1536],a[4608],1536);
        PipeBarrier<PIPE_ALL>();
    }
}
