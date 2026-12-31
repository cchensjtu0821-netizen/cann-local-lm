"""Assemble and verify a standalone Kirin 9050 benchmark from measured artifacts."""
from pathlib import Path
import hashlib, json, zipfile, sys
V=Path(__file__).resolve().parent
W=V.parent
O=W/'decopt'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hashes(p):
    return {n:h for h,n in (x.split() for x in p.read_text().splitlines())}
def pack(model):
    assert model in ('pairdec','aheaddec')
    metric=json.loads((O/'metrics.json').read_text())
    for name in ('along','ashort'):
        assert all(v[model]['rounds']>=4 for v in metric['results'][name].values())
    common=hashes(O/'runs/along/common.sha256')
    initial=hashes(V/'device/init.sha256')
    files={'nd/'+n:W/'sym2'/n for n in ('banks.bin','pf6.omc','pf14.omc')}
    files.update({'nd/dec.omc':O/(model+'.omc'),'nd/run2':W/'run2',
                  'vision':V/'vision','nd/stamp':V/'stamp','run_npu.sh':V/'run_npu.sh',
                  'nd/joint':V/'joint','run_split.sh':V/'run_split.sh',
                  'pixels.f32':V.parents[3]/'pixels.f32','emb84480.bin':V.parents[3]/'emb84480.bin'})
    for p in sorted((V/'assets').glob('*.bin')):files['assets/'+p.name]=p
    for g in ['vnapatch','vnablock','vnabridge']:
        assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in (V/'nd'/(g+'.log')).read_text()
        files['nd/'+g+'.omc']=V/'nd'/(g+'.omc')
    checks={n:digest(p) for n,p in files.items()}
    assert len(files)==29
    previous=hashes(V/'device/release/SHA256SUMS')
    for n,h in previous.items():
        assert checks['run_split.sh' if n=='run_npu.sh' else n]==h
    assert checks['nd/joint'] in (V/'device/joint/check.log').read_text()
    for n,h in initial.items():
        if n.startswith(('nd/','assets/')):assert checks[n]==h
    for n,h in common.items():
        if n=='vit_phone.bin':assert h==metric['visual_sha256']
        else:assert checks[n.removeprefix('../')]==h
    assert checks['vision']==hashes(V/'device/reuse.sha256')['vision']
    assert checks['pixels.f32']==(V/'device/init.staged').read_text().splitlines()[-1].split()[0]
    assert checks['nd/dec.omc']==metric['decoder_sha256'][model]
    assert ('image_185' in metric['kv_sha256'] and 'text_249' in metric['kv_sha256']
            and model.replace('dec','trace') in metric['decoder_sha256'])
    checksums=''.join(h+'  '+n+'\n' for n,h in checks.items())
    (V/'SHA256SUMS').write_text(checksums)
    readme=f"""麒麟 9050 单请求 NCH-1B 性能样例
随机模型，裁剪词表 84,480。请将压缩包解到手机 /data/local/tmp 下的独立可写目录。
在设备 shell 中进入该目录后执行

sha256sum -c SHA256SUMS
sh run_npu.sh text 192
sh run_npu.sh image 160

文本为固定的 7 个输入 ID。图文从 512 × 512 的 pixels.f32 生成 64 个视觉向量，
再接上相同的文本。图文每次都会重新运行 ViT，在同一进程里并行加载两组模型。
视觉桥接输出直接从内存传给语言模型。图文使用 nd/joint，文本使用 nd/run2。
若要复核分进程对照，可执行 sh run_split.sh image 160，该命令会写入 vit_phone.bin。
ViT 的 51 个投影使用 W8A8。主干使用对称 W2A8，lm_head 使用 W4A8。
Decode 图为 {model}，每步一次同步调用，含全部 28 层、全词表打分和贪心选词。
输入和生成共享 256 个位置。text 最多 249 步，image 最多 185 步。
第 0 步来自 Prefill。吞吐为步数乘 1000 除以 wall<N>_ms。
monotonic_begin_ms 减 launch_ms 为本次启动至首词选定的毫秒数，包含程序加载。
程序通过 HIAI_F 运行，已禁止计算图回退。CPU 参与文件、输入、调度和 KV 回写。
本包只验证计算路径和速度，输出 ID 不能用于评价模型能力。
"""
    (V/'README.txt').write_text(readme)
    out=V/'kirin9050_all_npu.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED) as z:
        for n,p in files.items():z.write(p,n)
        z.writestr("SHA256SUMS",checksums);z.writestr('README.txt',readme)
    with zipfile.ZipFile(out) as z:
        assert z.read('SHA256SUMS').decode()==checksums and z.read('README.txt').decode()==readme
        for n,h in checks.items():
            with z.open(n) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
    checksum=digest(out);out.with_suffix('.zip.sha256').write_text(checksum+'  '+out.name+'\n')
    print('verified',model,out.name,len(checks),out.stat().st_size,checksum)
if __name__=='__main__':pack(sys.argv[1])
