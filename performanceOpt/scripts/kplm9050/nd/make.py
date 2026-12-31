import sys,shlex
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h,TensorProto as T,numpy_helper as nh
def save(name,inputs,outputs,nodes,params):
    def value(k,shape):return h.make_tensor_value_info(k,T.FLOAT16,shape)
    def io(d):return [value(k,s) for k,s in d.items()]
    m=h.make_model(h.make_graph(nodes,name,io(inputs),io(outputs),params),opset_imports=[h.make_opsetid('',12)],ir_version=7)
    onnx.save(m,name+'.onnx')
    def types(d):return ';'.join(k+':FP16' for k in d)
    vals=dict(shapes=';'.join(k+':'+','.join(map(str,s)) for k,s in inputs.items()),ins=types(inputs),outs=types(outputs))
    Path(name+'.args').write_text(''.join(k+'='+shlex.quote(v)+'\n' for k,v in vals.items()))
def bench(name,repeat=1,seed=907):
    r=np.random.default_rng(seed)
    w=r.integers(0,256,(128,64),dtype=np.uint8).view('int8')
    s=np.ones((128,1),np.float16)
    nodes=[]
    for i in range(repeat):nodes.append(h.make_node('KplmW4Gemv',['x' if i==0 else 'x'+str(i),'packed','scales'],['x'+str(i+1)],name='linear'+str(i)))
    save(name,{'x':[1,128]},{'x'+str(repeat):[1,128]},nodes,[nh.from_array(w,'packed'),nh.from_array(s,'scales')])
if __name__=='__main__':
    name,mode=sys.argv[1:3]
    if mode=='bench':bench(name,*map(int,sys.argv[3:]))
    elif mode=='ddrread':
        assert name.startswith('ddrread')
        ins={'ctrl':[1,1536]}
        outs={}
        ops=[]
        for i in range(8):
            ins[f'mem{i}']=[84480,384]
            outs[f'y{i}']=[1,64]
            ops.append(h.make_node('KplmHeadPick',['ctrl',f'mem{i}','aux'],[f'y{i}'],name=f'scan{i}'))
        save(name,ins,outs,ops,[nh.from_array(np.ones((84480,12),np.float16),'aux')])
    elif mode=='streamprobe':
        assert name.startswith('stream')
        ins={'input':[1,1536],'control':[1536,12]}
        ops=[]
        for i in range(28):
            ins[f'bank{i}']=[1,4992,1536]
            ops.append(h.make_node('KplmBank',['input' if not i else f'v{i}','bank'+str(i),'control'],[f'v{i+1}'],name=f'scan{i}'))
        save(name,ins,{'v28':[1,1536]},ops,[])
    elif mode=='proj':
        from layout import weights,dims
        key=sys.argv[3]
        w,s=weights(28 if key=='head' else 0,key)
        n,k=dims[key]
        save(name,{'x':[1,k]},{'y':[1,n]},[h.make_node('KplmW4Gemv',['x','q','scale'],['y'],name='proj')],[nh.from_array(w,'q'),nh.from_array(s,'scale')])
    elif mode=='head':
        from layout import weights
        w,s=weights(28,'head')
        save(name,{'x':[1,1536]},{'logits':[1,84480]},[h.make_node('KplmAddNorm',['x','zero'],['copy_x','normalized'],name='norm'),h.make_node('KplmW4Gemv',['normalized','q','scale'],['logits'],name='head')],[nh.from_array(w,'q'),nh.from_array(s,'scale'),nh.from_array(np.zeros((1,1536),'<f2'),'zero')])
    elif mode=='stack':
        from stack import build
        build(name,*map(int,sys.argv[3:]))
