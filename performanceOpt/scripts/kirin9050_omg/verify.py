"""Validate Kirin9050 build and generate a fixture for the phone."""
import hashlib,json,sys,shutil,os
from pathlib import Path
import numpy as np
import onnxruntime as ort

scripts = Path(__file__).resolve().parent
base = scripts.parents[1] / 'outputs/kirin9050_omg'
mobi = Path(os.environ.get('MOBIINFER_REPO', scripts.parents[3] / 'Mobiinfer-HarmonyOS'))
sys.path.insert(0, str(mobi / 'transformers/llm/export/plugin_quant_visual_matmul_route_v1'))
from build_kirin_offline import validate_compile_log
def check(test,msg):
    if not test: raise ValueError(msg)
def sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        return h.hexdigest()
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n")

d=base/sys.argv[1]
log=(d/'compile.log').read_text()
validate_compile_log(log)
check('soc_ver: kirin9050,' in log and 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in log,'target or partition mismatch')
with (d/'model.omc').open('rb') as f:check(f.read(4)==b'IMOD','bad header')
g,=json.loads((d/'graph.json').read_text())['graph']
ops=g['op']
core,=[n for n in ops if n['type']=='GraphOp']
attrs={a['key']:a['value'] for a in core['attr']}
check(attrs['cl_name']['s']=='NPUCL' and attrs['graphop_weight_size']['i']>0,'NPU subgraph')
check(all(n['type'] in {'Data','CastT','GraphOp','NetOutput'} for n in ops),'unexpected operators')
data={n['name']:n['output_desc'][0] for n in ops if n['type']=='Data'}
ins=[(s.split(':')[0],data[s.split(':')[0]]) for s in g['input']]
end,=[n for n in ops if n['type']=='NetOutput']
outs=[(t['name'],t) for t in end['input_desc']]
src=base.parent/'deep_mobi/decode_0/cpu_fixture_7'
info=json.loads((src/'io.json').read_text())
check(info['synthetic'] and sha(src.parent/'model.onnx')==info['onnx_sha256'],'wrong source')
fix=d/'fixture'
fix.mkdir(exist_ok=True)
def record(side,index,a,port,array):
    name,desc=port
    check(name==a['name'] and desc['dtype']==2 and desc['shape']['dim']==a['shape']==list(array.shape),'unexpected port '+name)
    raw=array.astype('<f2')
    check(np.isfinite(raw).all(),'not finite')
    path=fix/f'{side}_{index}_{name}.bin'
    raw.tofile(path)
    a.update(index=index,file=path.name,sha256=sha(path),bytes=path.stat().st_size)
    return raw.astype('<f4')

feed={}
for i,(a,port) in enumerate(zip(info['inputs'],ins,strict=True)):
    x=np.fromfile(src/a['file'],dtype='<f4').reshape(a['shape'])
    feed[a['name']]=record('input',i,a,port,x)
check(np.array_equal(np.flatnonzero(feed['mask']==0),[0,1,2,3,4,5,6,256]),'mask')
opt=ort.SessionOptions()
opt.intra_op_num_threads=1
sess=ort.InferenceSession(str(d/'model.onnx'),opt,providers=['CPUExecutionProvider'])
expected=sess.run([a['name'] for a in info['outputs']],feed)
for i,(a,port,x) in enumerate(zip(info['outputs'],outs,expected,strict=True)):
    record('ref',i,a,port,x)
info.update(source='deep_mobi/decode_0/model.onnx',folded_sha256=sha(d/'model.onnx'),
            dtype='float16 little endian, C order',reference='ONNX Runtime CPU '+ort.__version__+' on folded FP32 ONNX with FP16-rounded inputs and outputs')
save(fix/'io.json',info)
shutil.copyfile(scripts/'compare.py',d/'compare.py')
summary=dict(target='kirin9050',omg_kit='7.0.1.0',plugin='DDK_PLATFORM_PLUGIN_100.600.020.010',
             synthetic=True,phone_tested=False,bytes=(d/'model.omc').stat().st_size,sha256=sha(d/'model.omc'),
             NPUCL=1,CPUCL=0,boundary_casts=[n['input'][0] for n in ops if n['type']=='CastT'],
             embedded_weight_bytes=attrs['graphop_weight_size']['i'],platform_warning='Read platform version error!' in log)
save(d/'placement.json',summary)
print(summary)
