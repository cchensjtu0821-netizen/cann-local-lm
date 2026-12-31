"""Export a contiguous decoder range. Stream weight initializers to bound peak memory."""
import sys,shlex
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h,TensorProto as T,numpy_helper as nh
from layout import weights,dims
def varint(n,minbytes=1):
    out=[]
    while n>127 or len(out)<minbytes-1:
        out.append(n&127|128);n>>=7
    return bytes(out+[n])
def plan(start,depth,head):
    assert start>=0 and depth>=1 and start+depth<=28
    if head:assert start+depth==28
    for i in range(start,start+depth):
        for key in ('qkv','out','gu','down'):yield i,key
    if head:yield 28,'head'
def build(name,start,depth,head,external=0,tokens=1,head_mode=0):
    assert 0<=external<=depth
    assert head_mode in (0,1,2,3,4,5) and (head_mode==0 or (tokens==1 and head and start+depth==28))
    if head_mode in (4,5):assert external==depth==28
    if tokens != 1:
        assert tokens in (6,14) and not head and external == depth
    inputs={'hidden':[tokens,1536],'position':[tokens,288]}
    outputs={'logits':[1,84480]} if head else {'final':[tokens,1536]}
    if head_mode in (2,3):outputs={'winner':[1,16]}
    def ios(src):return [h.make_tensor_value_info(k,T.FLOAT16,v) for k,v in src.items()]
    nodes=[]
    def op(kind,ins,outs):
        prefix={1:'Kplm',6:'KplmPf',14:'KplmWide'}[tokens]
        nodes.append(h.make_node(prefix+kind,ins,outs,name='op_'+outs[0]))
    def proj(i,key,x,y):
        prefix=f'w{i}_{key}'
        if i<start+external:
            op('Bank',[x,'bank'+str(i-start),prefix+'_s'],[y]);return
        op('W4Gemv',[x,prefix+'_q',prefix+'_s'],[y])
    op('AddNorm',['hidden','zero'],['copy_in','norm_in'])
    skip='hidden';norm='norm_in'
    for i in range(start,start+depth):
        j=i-start
        def n(s):return s+str(j)
        inputs[n('past')]=[1,12,256,128];outputs[n('delta')]=[tokens,1536]
        proj(i,'qkv',norm,n('qkv'))
        op('Gqa',[n('qkv'),'position',n('past')],[n('att'),n('delta')])
        proj(i,'out',n('att'),n('out'))
        op('AddNorm',[skip,n('out')],[n('res'),n('post')])
        proj(i,'gu',n('post'),n('gu'))
        op('Swi',[n('gu')],[n('prod')])
        if head_mode in (4,5) and j+1==depth:
            op('PrefetchDown',[n('prod'),n('bank'),'w27_down_s','w28_head_q'],[n('ffn')])
        else:
            proj(i,'down',n('prod'),n('ffn'))
        skip=n('next') if j+1<depth or head else 'final'
        norm=n('norm')
        if head_mode in (1,4,5) and j+1==depth:
            op('PrefetchHead',[n('res'),n('ffn'),'w28_head_q','w28_head_s'],['logits'])
        else:
            op('AddNorm',[n('res'),n('ffn')],[skip,norm])
    if head_mode in (2,3):
        debug=head_mode==3
        op('HeadDebug' if debug else 'HeadPick',[norm,'w28_head_q','w28_head_s'],
           ['local_best','logits'] if debug else ['local_best'])
        op('HeadMerge',['local_best'],['winner'])
        if debug:outputs['logits']=[1,84480]
    elif head and head_mode==0:
        proj(28,'head',norm,'logits')
    for j in range(external):inputs["bank"+str(j)]=[1,4992,1536]
    if head_mode==5:inputs["w28_head_q"]=[84480,384]
    graph=h.make_graph(nodes,name,ios(inputs),ios(outputs),[nh.from_array(np.zeros((tokens,1536),'<f2'),'zero')])
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',12)],ir_version=7)
    model.ClearField('graph')
    with open(name+'.onnx','wb') as f:
        f.write(model.SerializeToString()+varint(7*8+2))
        pos=f.tell();f.write(bytes(5));f.write(graph.SerializeToString())
        for i,key in plan(start,depth,head):
            for kind,tensor in zip('qs',weights(i,key)):
                if kind=='q' and (i<start+external or (i==28 and head_mode==5)):continue
                if i==28 and kind=='q' and head_mode:
                    tensor=tensor.view('<f2')
                msg=nh.from_array(tensor,f'w{i}_{key}_{kind}').SerializeToString()
                f.write(varint(5*8+2)+varint(len(msg)));f.write(msg);del msg
        size=f.tell()-pos-5;f.seek(pos);f.write(varint(size,5))
    def types(d):return ';'.join(k+':FP16' for k in d)
    vals=dict(shapes=';'.join(k+':'+','.join(map(str,s)) for k,s in inputs.items()),ins=types(inputs),outs=types(outputs))
    Path(name+'.args').write_text(''.join(k+'='+shlex.quote(v)+'\n' for k,v in vals.items()))
    print('model',name,size,'bytes',len(nodes),'nodes',flush=True)
