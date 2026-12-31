from pathlib import Path
import sys, numpy as np, onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
from pack import ROOT,OUT
idx=int(sys.argv[1]); name='g%02d'%idx
src=OUT/name
assert (src/'ready').exists()
def weights(tag,n,k):
    u=np.fromfile(src/(tag+'.i4'),dtype=np.int8).reshape(n,k//2)
    sc=np.fromfile(src/(tag+'.f16'),dtype='<f2').reshape(n,k//128)
    return [nh.from_array(u,tag+'.int4'),nh.from_array(sc,tag+'.scale')]
if idx==28:
    args=weights('head',84480,1536)
    g=h.make_graph([h.make_node('KplmW4Gemv',['hidden']+[a.name for a in args],['logits'],name='lm_head')],'head',
        [h.make_tensor_value_info('hidden',T.FLOAT16,[1,1536])],[h.make_tensor_value_info('logits',T.FLOAT16,[1,84480])],args)
    m=h.make_model(g,opset_imports=[h.make_opsetid('',12)],ir_version=7)
else:
    m=onnx.load(ROOT/'decode_0/model.onnx')
    tags={(1536,3072):"qkv",(1536,1536):"out",(1536,10240):"gu",(5120,1536):"down"}
    for i in reversed(range(len(m.graph.initializer))):
        a=m.graph.initializer[i]; dims=tuple(a.dims)
        if dims not in tags:continue
        tag=tags.pop(dims); k,n=dims
        node,=[z for z in m.graph.node if z.op_type=='MatMul' and z.input[1]==a.name]
        node.name=tag; node.op_type='KplmW4Gemv'
        args=weights(tag,n,k)
        del node.input[1:]; node.input.extend(a.name for a in args)
        del m.graph.initializer[i]; m.graph.initializer.extend(args)
    assert not tags
onnx.save(m,sys.argv[2])
