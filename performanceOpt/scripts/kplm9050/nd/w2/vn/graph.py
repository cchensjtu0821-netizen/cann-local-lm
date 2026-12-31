"""Export the patch graph, shared ViT block and bridge. All inputs use ND."""
import sys,shlex
import numpy as np
from pathlib import Path
import onnx
from onnx import helper as h,TensorProto as T,numpy_helper as nh
name,kind=sys.argv[1:3]
nodes=[];inputs={};const=[]
def inp(label,m,n):
    assert label not in inputs
    inputs[label]=[m,n];return label
def op(kind,ins,*outs):
    nodes.append(h.make_node('Kplm'+kind,ins,list(outs),name='op_'+outs[0]))
    return outs[0]
def proj(x,label,k,n):
    w=inp(label+'_w',n,k//2)
    # S8 raw weights in opaque FP16 storage. Two codes per half.
    aux=inp(label+'_aux',2,n)
    return op('Bank',[x,w,aux],label)
def ln(x,label,n=768):
    op('AddNorm',[x,inp(label+'_aux',1,n*2)],label+'_sum',label)
    return label
def plus(x,r,label):
    return op('AddNorm',[x,r],label,label+'_copy')
if kind=='patch':
    x=op('PfSwi',[inp('image',3,512*512)],'patchrows')
    y=proj(x,'patch',768,768)
    z=plus(y,inp('pos',1024,768),'final')
    result={z:[1024,768]}
elif kind=='block':
    x=inp('hidden',1024,768)
    y=ln(x,'ln1')
    qkv=proj(y,'qkv',768,2304)
    if name.startswith('vnf'):
        def native(typ,src,out,**attrs):
            nodes.append(h.make_node(typ,src,[out],name='op_'+out,**attrs))
            return out
        def reshape(x,n,shape):
            const.append(nh.from_array(np.array(shape,dtype='int64'),n+'_shape'))
            return native('Reshape',[x,n+'_shape'],n)
        nodes.append(h.make_node('Split',[qkv],['q','k','v'],axis=1,split=[768,768,768],name='split_qkv'))
        for t in ('q','k','v'):
            x0=reshape(t,t+'_r',[1,1024,12,64])
            native('Transpose',[x0],t+'_t',perm=[0,2,3,1] if t=='k' else [0,2,1,3])
        const.append(nh.from_array(np.array([0.125],dtype='<f2'),'inv_sqrt'))
        scaled=native('Mul',['q_t','inv_sqrt'],'q_scaled')
        dots=native('MatMul',[scaled,'k_t'],'dots')
        prob=native('Softmax',[dots],'prob',axis=3)
        ctx=native('MatMul',[prob,'v_t'],'ctx')
        att=reshape(native('Transpose',[ctx],'ctx_t',perm=[0,2,1,3]),'att',[1024,768])
    else:
        for key in ('p0','p1'):const.append(nh.from_array(np.zeros([1,16],'<f2'),key))
        att=op('Gqa',[qkv,'p0','p1'],'att','dummy')
    proj1=proj(att,'out',768,768)
    res1=plus(x,proj1,'res1')
    inp2=ln(res1,'ln2')
    h1=proj(inp2,'fc1',768,3072)
    a=op('Swi',[h1],'gelu')
    h2=proj(a,'fc2',3072,768)
    result={plus(res1,h2,'final'):[1024,768]}
elif kind=='bridge':
    post=ln(inp('hidden',1024,768),'post')
    merged=ln(post,'merge',12288)
    h1=proj(merged,'fc1',12288,1536)
    a=op('Swi',[h1],'gelu')
    result={proj(a,'final',1536,1536):[64,1536]}
elif kind=='test':
    result={proj(inp('patchrows',1024,768),'final',768,768):[1024,768]}
else:raise ValueError(kind)
def io(d):return [h.make_tensor_value_info(k,T.FLOAT16,s) for k,s in d.items()]
def types(d):return ';'.join(k+':FP16' for k in d)
g=h.make_graph(nodes,name,io(inputs),io(result),const)
m=h.make_model(g,opset_imports=[h.make_opsetid('',12)],ir_version=7)
onnx.save(m,name+'.onnx')
args=dict(shapes=';'.join(k+':'+','.join(map(str,s)) for k,s in inputs.items()),ins=types(inputs),outs=types(result))
Path(name+'.args').write_text(''.join(k+'='+shlex.quote(v)+'\n' for k,v in args.items()))
print(name,len(nodes),'nodes',len(inputs),'inputs')
