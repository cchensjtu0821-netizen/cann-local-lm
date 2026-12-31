from pathlib import Path
p=Path('gemv/op_host/kplm_w4_gemv.cpp')
s=p.read_text()
a=s.index('    const gert::StorageShape*');b=s.index('    tiling.SaveToBuffer')
s=s[:a]+'''    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* sc = context->GetInputShape(2);
    if (!x || !w || !sc) return ge::GRAPH_FAILED;
    const auto& xs=x->GetStorageShape();
    const auto& ws=w->GetStorageShape();
    const auto& ss=sc->GetStorageShape();
    if (xs.GetDimNum()!=2 || ws.GetDimNum()!=2 || ss.GetDimNum()!=2) return ge::GRAPH_FAILED;
    int64_t k=xs.GetDim(1), n=ws.GetDim(0);
    if (xs.GetDim(0)!=1 || k<128 || k>8192 || k%128 || n<64 || n>262144 || n%64 ||
        ws.GetDim(1)!=k/2 || ss.GetDim(0)!=n || ss.GetDim(1)!=k/128) return ge::GRAPH_FAILED;
    tiling.set_k(k);
    tiling.set_n(n);
    context->SetBlockDim(4);
'''+s[b:]
s=s.replace('    *y_shape = *x1_shape;', '''    const auto* w=context->GetInputShape(1);
    if (!w || !x1_shape || !y_shape || w->GetDimNum()!=2 || x1_shape->GetDimNum()!=2) return GRAPH_FAILED;
    *y_shape = *x1_shape;
    y_shape->SetDim(1,w->GetDim(0));''')
p.write_text(s)
p=Path('gemv/op_host/kplm_w4_gemv_tiling.h')
p.write_text(p.read_text().replace('  TILING_DATA_FIELD_DEF(uint32_t, size);','  TILING_DATA_FIELD_DEF(uint32_t, k);\n  TILING_DATA_FIELD_DEF(uint32_t, n);'))
