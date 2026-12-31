extern "C" __global__ __aicore__ void kplm_pf_swi(GM_ADDR gu,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    constexpr uint32_t T=6;
    GlobalTensor<half> X,Y;
    X.SetGlobalBuffer((__gm__ half*)gu,10240*T);Y.SetGlobalBuffer((__gm__ half*)y,5120*T);
    TPipe p;TBuf<TPosition::VECCALC> ub;p.InitBuffer(ub,7680);auto a=ub.Get<half>();
    const uint32_t off=GetBlockIdx()*1280;
    for(uint32_t r=0;r<T;r++){
        DataCopy(a,X[r*10240+off],1280);DataCopy(a[1280],X[r*10240+5120+off],1280);
        sync1<HardEvent::MTE2_V>();
        auto t=UB(half,a);swiglu(t+2560,t,t+1280);
        sync1<HardEvent::V_MTE3>();DataCopy(Y[r*5120+off],a[2560],1280);
        PipeBarrier<PIPE_ALL>();
    }
}
