import sys
out=sys.argv[1] if len(sys.argv)>1 else 'folded.onnx'
import numpy as np, onnxruntime as ort, json,hashlib
from pathlib import Path
src=Path('../deep_mobi/decode_0')
fix=src/'cpu_fixture_7'
meta=json.loads((fix/'io.json').read_text())
assert hashlib.sha256((src/'model.onnx').read_bytes()).hexdigest()==meta['onnx_sha256']
s=ort.SessionOptions()
s.intra_op_num_threads=1
s.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
s.optimized_model_filepath=out
sess=ort.InferenceSession(str(src/'model.onnx'),s,providers=['CPUExecutionProvider'])
feed={a['name']:np.fromfile(fix/a['file'],dtype='<f4').reshape(a['shape']) for a in meta['inputs']}
ref=sess.run(None,feed)
del sess
s=ort.SessionOptions()
s.intra_op_num_threads=1
sess=ort.InferenceSession(out,s,providers=['CPUExecutionProvider'])
for a,y,z in zip(meta['outputs'],ref,sess.run(None,feed),strict=True):
 old=np.fromfile(fix/a['file'],dtype='<f4').reshape(a['shape'])
 print(a['name'],np.max(np.abs(y-z)),np.max(np.abs(z-old)))
 np.testing.assert_allclose(z,old,atol=2e-5)
