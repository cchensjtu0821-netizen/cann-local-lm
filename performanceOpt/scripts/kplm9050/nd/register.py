"""Generate the boilerplate for the packed-weight and fixed-shape ND operators on the private kit."""
from pathlib import Path
import sys,json
base=Path(__file__).resolve().parent
kit=Path('/home/admin/kplm_random_1b/nd9050/tools/platform/kirin9050')
p=kit/'ops/impl/custom'
names={'KplmBank':('kplm_bank',{'x':0,'packed':0,'scales':0},{'y':0}),
       'KplmAddNorm':('kplm_add_norm', {'hidden':1536,'skip':1536},{'sum':1536,'norm':1536}),
       'KplmSwi':('kplm_swi',{'gu':10240},{'product':5120}),
       'KplmGqa':('kplm_gqa',{'qkv':3072,'position':288,'history':393216},{'att':1536,'delta':1536})}
for original,(stem,inputs,outputs) in list(names.items()):
    names[original.replace('Kplm','KplmPf')]=(stem.replace('kplm_','kplm_pf_'), inputs, outputs)
    names[original.replace('Kplm','KplmWide')]=(stem.replace('kplm_','kplm_wide_'), inputs, outputs)
# The W4 bytes are transported unchanged in FP16 storage containers here.
# The kernels reinterpret them as signed packed nibbles, never as FP values.
head_inputs={'x':1536,'packed':84480*384,'scales':84480*12}
if (base/'prefetch_head.cpp').is_file():
    names['KplmPrefetchHead']=('kplm_prefetch_head',{'residual':1536,**head_inputs},{'scores':84480})
if (base/'prefetch_down.cpp').is_file():
    names['KplmPrefetchDown']=('kplm_prefetch_down',dict(prod=5120,bank=7667712,down_sc=61440,head_q=84480*384),{'ffn':1536})
if (base/'head_pick.cpp').is_file() and (base/'head_merge.cpp').is_file():
    names['KplmHeadPick']=('kplm_head_pick',head_inputs,{'local_best':64})
    names['KplmHeadDebug']=('kplm_head_debug',head_inputs,{'local_best':64,'scores':84480})
    names['KplmHeadMerge']=('kplm_head_merge',{'local_best':64},{'winner':16})
shared=Path('../build')
out=Path('/home/admin/kplm_random_1b/ndbuild')
info=(shared/'aic-kirin9050-ops-info.ini').read_text()
proto=(shared/'op_proto.h').read_text().split('HIAI_REG_OP(')[0]
code='''#include "kit_registration.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/register.h"
'''
for op,(stem,inputs,outputs) in names.items():
    tokens=14 if op.startswith('KplmWide') else 6 if op.startswith('KplmPf') else 1
    info+='\n['+op+']\n'
    proto+='HIAI_REG_OP('+op+')\n'
    args=checks=sets=''
    for io,types in [('input',inputs),('output',outputs)]:
        for j,(a,width) in enumerate(types.items()):
            flags=dict(name=a,dtype='float16',format='ND',shape='all',paramType='required')
            info+=''.join(f'{io}{j}.{k}={v}\n' for k,v in flags.items())
            proto+=f'.HIAI_{io.upper()}({a}, TensorType({{ALL}}))\n'
            args+=f'this->{io.title()}("{a}").ParamType(REQUIRED).DataType({{ge::DT_FLOAT16}}).Format({{ge::FORMAT_ND}});\n'
            size=width if a=='history' else width*tokens
            if io=='input':checks+=f'if(!ctx->GetInputShape({j})||ctx->GetInputShape({j})->GetStorageShape().GetShapeSize()!={size})return ge::GRAPH_FAILED;\n'
            else:sets+=f'{{auto z=c->GetOutputShape({j}); if(!z)return ge::GRAPH_FAILED; z->SetDimNum(2);z->SetDim(0,{tokens});z->SetDim(1,{width});}}\n'
    proto+='.HIAI_OP_END()\n'
    info+='dynamicCompileStatic.flag=true\ndynamicFormat.flag=false\ndynamicRankSupport.flag=true\ndynamicShapeSupport.flag=true\nneedCheckSupport.flag=false\nprecision_reduce.flag=true\nopFile.value='+stem+'\nopInterface.value='+stem+'\n'
    if op.endswith('Bank'):
        checks='''const auto& w=ctx->GetInputShape(1)->GetStorageShape();
        const auto& sc=ctx->GetInputShape(2)->GetStorageShape();
        if(sc.GetDimNum()!=2)return ge::GRAPH_FAILED;
        int64_t rows=sc.GetDim(0),cols=sc.GetDim(1)*128;
        if(w.GetShapeSize()!=7667712 || ctx->GetInputShape(0)->GetStorageShape().GetShapeSize()!=cols ||
           !((cols==1536&&(rows==1536||rows==3072||rows==10240)) || (cols==5120&&rows==1536)))return ge::GRAPH_FAILED;'''
        sets='''auto z=c->GetOutputShape(0);auto sc=c->GetInputShape(2);
        if(!z||!sc||sc->GetDimNum()!=2)return ge::GRAPH_FAILED;
        z->SetDimNum(2);z->SetDim(0,1);z->SetDim(1,sc->GetDim(0));'''
        checks=checks.replace('!=cols',f'!=cols*{tokens}')
        sets=sets.replace('SetDim(0,1)',f'SetDim(0,{tokens})')
    code+='''
namespace optiling {
BEGIN_TILING_DATA_DEF(OPNAME'TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(OPNAME, OPNAME'TilingData)
struct Register'OPNAME { Register'OPNAME(){
    TilingDataClassFactory::GetInstance().RecordTilingDataClassName("OPNAME","OPNAME'TilingData");
}};
static Register'OPNAME reg'OPNAME;
static ge::graphStatus tiling'OPNAME(gert::TilingContext* ctx){
  CHECKS
  OPNAME'TilingData d;d.set_k(0);d.set_n(0);
  ctx->SetBlockDim(CORES);
  d.SaveToBuffer(ctx->GetRawTilingData()->GetData(),ctx->GetRawTilingData()->GetCapacity());
  ctx->GetRawTilingData()->SetDataSize(d.GetDataSize());ctx->GetWorkspaceSizes(1)[0]=0;return ge::GRAPH_SUCCESS;
}
}
namespace ge {
static ge::graphStatus shape'OPNAME(gert::InferShapeContext*c){
  SETS
  return GRAPH_SUCCESS;
}
static ge::graphStatus type'OPNAME(gert::InferDataTypeContext*c){
  for(int i=0;i<NUMOUT;i++)c->SetOutputDataType(i,DT_FLOAT16);return GRAPH_SUCCESS;
}
}
namespace ops {
class OPNAME : public OpDef {
public:
  explicit OPNAME(const char* name): OpDef(name) {
    ARGS
    this->SetInferShape(ge::shape'OPNAME);this->SetInferDataType(ge::type'OPNAME);
    this->AICore().SetTiling(optiling::tiling'OPNAME);this->AICore().AddConfig("kirin9050");
  }
};
OP_ADD(OPNAME);
}
namespace domi {
REGISTER_CUSTOM_OP("OPNAME").FrameworkType(ONNX).OriginOpType("OPNAME").ParseParamsByOperatorFn(AutoMappingByOpFn);
}
'''.replace("'","").replace('OPNAME',op).replace('d.set_k(0);d.set_n(0);','d.set_k(cols);d.set_n(rows);' if op.endswith('Bank') else 'd.set_k(0);d.set_n(0);').replace('SETS',sets).replace('ARGS',args).replace('CHECKS',checks).replace('NUMOUT',str(len(outputs))).replace('CORES','1' if op in ('KplmAddNorm','KplmHeadMerge') else '4')
proto=(shared/'op_proto.h').read_text().split('.HIAI_OP_END()')[0]+'.HIAI_OP_END()\n'+proto[proto.index('HIAI_REG_OP('):]+'}\n#endif\n'
(out/'aic-kirin9050-ops-info.ini').write_text(info)
(out/'register.cpp').write_text(code)
(p/'op_proto.h').write_text(proto)
if len(sys.argv)>1:
    s=Path('../adapter.py').read_text()
    for stem,_,_ in list(names.values())+[('kplm_w4_gemv',{}, {})]:
        exec(s.replace('/custom9050/','/nd9050/').replace('kplm_w4_gemv.py',stem+'.py'),{})
