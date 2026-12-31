"""Build non-overlapping NPU subgraphs. The last projection prepares QKV
for the following layer using that layer's distinct weights."""
import sys
import onnx
from onnx import helper as h,TensorProto as T,numpy_helper as nh
from pack import ROOT,OUT
from pathlib import Path
import numpy as np
idx=int(sys.argv[1])
m=onnx.load(ROOT/'decode_0/model.onnx')
g=m.graph
def vi(name,d):return h.make_tensor_value_info(name,T.FLOAT,d)
def emit(graph,filename):
    q=h.make_model(graph,opset_imports=list(m.opset_import),ir_version=m.ir_version)
    onnx.save(q,filename)
def weights(l,tag,n,k):
    src=OUT/('g%02d'%l); assert (src/'ready').exists()
    w=np.fromfile(src/(tag+'.i4'),dtype=np.int8).reshape(n,k//2)
    s=np.fromfile(src/(tag+'.f16'),dtype='<f2').reshape(n,k//128)
    return [nh.from_array(w,tag+'.int4'),nh.from_array(s,tag+'.scale')]
def normalize(nodes,prefix,source):
    out=[]
    for node in nodes:
        n=onnx.NodeProto();n.CopyFrom(node)
        n.name=prefix+node.name
        for j,k in enumerate(n.input):
            if k=='hidden':n.input[j]=source
            elif k and k not in init:n.input[j]=prefix+k
        for j,k in enumerate(n.output):n.output[j]=prefix+k
        out.append(n)
    return out
init={p.name:p for p in g.initializer}
orig=list(g.node)
assert [orig[i].op_type for i in [14,80,95,100]]==['MatMul']*4 and orig[-1].output[0]=='y'
size={'qkv':(3072,1536),'out':(1536,1536),'gu':(10240,1536),'down':(1536,5120)}
if idx==28:
    nodes=orig[:14]
    args=weights(28,'head',84480,1536)
    nodes.append(h.make_node('KplmW4Gemv',[orig[14].input[0]]+[a.name for a in args],['logits'],name='lm_head'))
    inputs=[g.input[0]]
    outputs=[vi('logits',[1,1,84480])]
elif idx==30:
    # Shared graph. Each layer keeps its own KV input buffers in NNRT.
    nodes=[z for z in orig[:15] if z.name=='Transpose_token_4']+orig[15:80]
    inputs=[vi(orig[14].output[0],[1,1,3072])]+list(g.input[1:])
    outputs=[vi(orig[80].input[0],[1,1,1536])]+list(g.output[1:])
    for node in nodes:
        for j,a in enumerate(node.input):
            if a==orig[14].output[0]:node.input[j]='qkv_in'
        for j,a in enumerate(node.output):
            if a==orig[80].input[0]:node.output[j]='att'
    inputs[0].name='qkv_in';outputs[0].name='att'
elif idx==29:
    nodes=orig[:15]
    nodes[-1].output[0]='qkv_out'
    inputs=[g.input[0]];outputs=[vi('qkv_out',[1,1,3072])]
else:
    nodes=orig[80:]
    nodes[0].input[0]='att'
    inputs=[g.input[0],vi('att',[1,1,1536])]
    outputs=[g.output[0]]
    if idx<27:
        tail=normalize(orig[:15],'next_','y')
        tail[-1].output[0]='qkv_out'
        nodes+=tail
        outputs.append(vi('qkv_out',[1,1,3072]))
extra=args if idx==28 else []
if idx not in (28,30):
    for node in nodes:
        if node.op_type!='MatMul': continue
        k,n=init[node.input[1]].dims
        tag=next(name for name,shape in size.items() if shape==(n,k))
        layer=0 if idx==29 else idx+(tag=='qkv')
        args=weights(layer,tag,n,k);extra+=args
        node.name=tag;node.op_type='KplmW4Gemv';del node.input[1:];node.input.extend(p.name for p in args)
live={v.name for v in outputs}
pruned=[]
for z in reversed(nodes):
    if live.intersection(z.output):
        pruned.append(z);live.update(z.input)
nodes=pruned[::-1]
needed={a for z in nodes for a in z.input}
missing=needed-{a for z in nodes for a in z.output}-set(init)-{a.name for a in extra+inputs}-{""}
assert not missing,missing
const=[v for k,v in init.items() if k in needed]+extra
emit(h.make_graph(nodes,'part%d'%idx,inputs,outputs,const),sys.argv[2])
