// One block can do the entire reduction, avoiding an inter-core barrier.
__simd_vf__ inline void addNorm(__ubuf__ half* z,__ubuf__ half* out,__ubuf__ half* a,__ubuf__ half* b) {
    auto m=V::CreateMask<float>();auto h=V::CreateMask<half>();
    F ss,d;V::Duplicate(ss,0.f,m);
    for(uint16_t i=0;i<48;i++){
        H x,y,r;
        V::LoadAlign(x,a+32*i);V::LoadAlign(y,b+32*i);V::Add(r,x,y,h);
        V::StoreAlign(z+32*i,r,h);
    }
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    for(uint16_t i=0;i<96;i++){
        F u,v;loadHalf(u,z+16*i,m);V::Mul(v,u,u,m);V::Add(ss,ss,v,m);
    }
    divisor(d,ss,1.f/1536,m);
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    for(uint16_t i=0;i<96;i++){
        F x,u;loadHalf(x,z+16*i,m);V::Div(u,x,d,m);storeHalf(out+16*i,u,m);
    }
}
extern "C" __global__ __aicore__ void kplm_add_norm(GM_ADDR x,GM_ADDR b,GM_ADDR sum,GM_ADDR norm,GM_ADDR workspace,GM_ADDR tiling){
    if(GetBlockIdx())return;
    GlobalTensor<half> A,B,C,D;
    A.SetGlobalBuffer((__gm__ half*)x,1536);B.SetGlobalBuffer((__gm__ half*)b,1536);
    C.SetGlobalBuffer((__gm__ half*)sum,1536);D.SetGlobalBuffer((__gm__ half*)norm,1536);
    // Four 1536-element FP16 vectors hold both operands, the sum and the norm.
    AscendC::InitSocState();
    LocalTensor<half> a(TPosition::VECCALC,0,6144);
    DataCopy(a,A,1536);DataCopy(a[1536],B,1536);sync1<HardEvent::MTE2_V>();
    auto t=UB(half,a); addNorm(t+3072,t+4608,t,t+1536);
    sync1<HardEvent::V_MTE3>();DataCopy(C,a[3072],1536);DataCopy(D,a[4608],1536);
    PipeBarrier<PIPE_ALL>();
}
