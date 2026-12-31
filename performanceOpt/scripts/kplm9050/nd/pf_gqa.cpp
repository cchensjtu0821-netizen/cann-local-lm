// Keep the historical keys once per query head. Row r sees only positions [0, base+r].
extern "C" __global__ __aicore__ void kplm_pf_gqa(GM_ADDR qkv,GM_ADDR position,GM_ADDR history,GM_ADDR att,GM_ADDR delta,GM_ADDR workspace,GM_ADDR tiling){
    constexpr uint32_t T=6;
    GlobalTensor<half> X,R,KV,Y,D;
    X.SetGlobalBuffer((__gm__ half*)qkv,T*3072); R.SetGlobalBuffer((__gm__ half*)position,T*288);
    KV.SetGlobalBuffer((__gm__ half*)history,393216);Y.SetGlobalBuffer((__gm__ half*)att,T*1536);
    D.SetGlobalBuffer((__gm__ half*)delta,T*1536);
    TPipe p;TBuf<TPosition::VECCALC> ub;
    constexpr uint32_t bankStart=1024+512*T;
    p.InitBuffer(ub,65536+bankStart*2);auto t=ub.Get<half>();auto f=ub.Get<float>()[512];auto buf=t[bankStart];
    DataCopy(t,R,288);sync1<HardEvent::MTE2_S>();
    const uint32_t base=uint32_t(t.ReinterpretCast<uint16_t>().GetValue(256))&255;
    if(base+T>256)return;
    for(uint32_t h=GetBlockIdx();h<12;h+=GetBlockNum()){
        uint32_t kv=h/2;
        auto a=UB(half,t);auto bank=UB(half,buf);
        if(base)DataCopy(buf,KV[kv*32768],base*128);
        for(uint32_t r=0;r<T;r++){
            uint32_t pos=base+r;
            DataCopy(t,R[r*288],288);
            DataCopy(t[320],X[r*3072+h*128],128);DataCopy(t[448],X[r*3072+1536+kv*128],128);
            sync1<HardEvent::MTE2_V>();
            ropeNorm(a+576,a+320,a,1);ropeNorm(bank+pos*128,a+448,a,0);
            PipeBarrier<PIPE_V>();
            if(!(h&1)){sync1<HardEvent::V_MTE3>();DataCopy(D[r*1536+kv*128],buf[pos*128],128);}
            score(UB(float,f)+256*r,a+576,bank,pos+1);
            PipeBarrier<PIPE_V>();
            softmax(UB(float,f)+256*r,(pos+16)/16);
            PipeBarrier<PIPE_ALL>();
        }
        if(base)DataCopy(buf,KV[(6+kv)*32768],base*128);
        for(uint32_t r=0;r<T;r++){
            uint32_t pos=base+r;
            DataCopy(buf[pos*128],X[r*3072+2304+kv*128],128);
            sync1<HardEvent::MTE2_V>();
            contextVec(a+704,UB(float,f)+256*r,bank,pos+1);
            sync1<HardEvent::V_MTE3>();
            DataCopy(Y[r*1536+h*128],t[704],128);
            if(!(h&1))DataCopy(D[r*1536+768+kv*128],buf[pos*128],128);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
