from pathlib import Path
import numpy as np,onnx
from onnx import helper as h,TensorProto as t,numpy_helper as nh
K,N=1536,1536
path=Path('/home/admin/kplm_random_1b/w4a8_omg/p90/group_u/q.onnx')
# Use a standalone synthetic projection at the real decoder shape.
rng=np.random.default_rng(9050)
w=rng.uniform(-1/np.sqrt(K),1/np.sqrt(K),(N,K)).astype(np.float32)
s=(np.abs(w.reshape(N,-1,128)).max(axis=2)/7).astype(np.float16)
q=np.clip(np.rint(w.reshape(N,-1,128)/s[:,:,None]),-8,7).astype(np.int8).reshape(N,K)
# Physical layout [N//128,K//4,128] of little-endian 16-bit lane packs.
assert N%128==0 and K%128==0
v=(q.astype(np.uint16)&15).reshape(N//128,128,K//4,4).transpose(0,2,1,3)
u=(v[...,0]|(v[...,1]<<4)|(v[...,2]<<8)|(v[...,3]<<12)).astype('<u2')
packed=np.ascontiguousarray(u).view(np.int8).reshape(N,K//2)
tiles=s.reshape(N//128,128,-1).transpose(0,2,1).copy().reshape(N,K//128)
x=(((np.arange(K)%127)-63)/64).astype(np.float16)
ref=np.einsum('ngi,gi,ng->n',q.reshape(N,-1,128).astype(np.float32),x.reshape(-1,128).astype(np.float32),s.astype(np.float32))
ref.astype(np.float32).tofile("ref.bin")
x.tofile("x.bin")
g=h.make_graph([h.make_node("KplmW4Gemv",["x","packed","scales"],["y"],name="proj")],"test",[h.make_tensor_value_info('x',t.FLOAT16,[1,K])],[h.make_tensor_value_info('y',t.FLOAT16,[1,N])],[nh.from_array(packed,"packed"),nh.from_array(tiles,"scales")])
onnx.save(h.make_model(g,opset_imports=[h.make_opsetid('',12)],ir_version=7),'proj.onnx')
