from pathlib import Path
p=Path("gemv/op_host/kplm_w4_gemv.cpp")
s=p.read_text()
s='\n'.join(l for l in s.splitlines() if 'debug.h' not in l and 'fprintf(stderr,"in tiler' not in l and 'registered sizes' not in l)+'\n'
s=s.replace('xs.GetDimNum()!=2 ||','(xs.GetDimNum()!=2 && xs.GetDimNum()!=3) ||').replace('int64_t k=xs.GetDim(1)','int64_t k=xs.GetDim(xs.GetDimNum()-1)').replace('xs.GetDim(0)!=1 ||','xs.GetShapeSize()!=k ||')
s=s.replace('x1_shape->GetDimNum()!=2)', '(x1_shape->GetDimNum()!=2 && x1_shape->GetDimNum()!=3))').replace('y_shape->SetDim(1,','y_shape->SetDim(x1_shape->GetDimNum()-1,')
s=s.replace('    std::set_terminate(report);fprintf(stderr,"type(in)=%d\\n",int(context->GetInputDataType(0)));context->','    context->')
p.write_text(s)
