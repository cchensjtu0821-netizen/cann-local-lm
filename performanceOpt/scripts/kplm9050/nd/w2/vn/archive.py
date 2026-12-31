"""Bundle offline checks and sources separately from the phone deployment."""
from pathlib import Path
import zipfile,hashlib
V=Path(__file__).resolve().parent
W=V.parent
O=W/'decopt'
N=W.parent
files=set()
def add(d,patterns):
    for pat in patterns.split():
        for p in d.glob(pat):
            if p.is_file() and not p.is_symlink() and not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(N).parts):
                files.add(p)
add(N,'nd.h vec.h run.c gqa_static.cpp')
add(N/'models','w2s*.ok w2s*.log w2s*.json w2s*.info')
add(W,'runner.sh run2.c nd.h kernels.py w2_unpack.h template.py ref_mix.py tune_dec.py tune_build.sh sym2/manifest.json')
add(W/'vision','phone*.log vit8_phone_check.json')
add(W/'sym/debug_mix_a4cbfd47ada4','summary.json text_?.bin image_?.bin')
add(O,'*.py *.cpp *.sh *.ok *.csv *.json')
for tag in ['nbasekv','npairkv','ntrace','naheadkv','natrace','nmaxkv','nshort','nlong','ashort','along']:
    add(O/'runs'/tag,'*.log *.bin *.sha256 *.kvsum settings')
add(V,'*.c *.cpp *.py *.sh *.md *.csv README.txt SHA256SUMS *.json *.zip.sha256 nd/*.json nd/*.log nd/*.ok ref/*.json ref/*.bin')
add(V/'device','*.log *.json *.txt *.sha256 *.staged */*.bin release/* joint/*.log final/**/*.log')
out=V/'kirin9050_npu_evidence.zip'
files.discard(out.with_suffix('.zip.sha256'))
assert len(files)>300
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in sorted(files):
        assert p.suffix not in ['.pem','.zip','.tar','.omc'] and p.stat().st_size<10*1024**2
        z.write(p,Path('nd')/p.relative_to(N))
    z.writestr('README.txt',"""本包包含真机日志、数值核对数据和算子源码。手机部署包单独提供。
完整解压，在 nd/w2/vn 目录依次运行以下命令，使用 Python 3.12 和 NumPy。

python3 ../decopt/report.py
python3 verify_release.py
python3 joint_metrics.py

第一项重算四版和三版交错测试，校验每步 token、KV 哈希和六次全词表分数。
第二项核对 ViT 逐层输出和分进程版结果。第三项复核正式版本及两种运行方式。
报告位于 nd/w2/vn/RESULTS.md。源码用于配合原工程和 9050 工具链使用。
不含编译器、完整训练权重或云端密钥。
""")
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert all(z.read(str(Path('nd')/p.relative_to(N)))==p.read_bytes() for p in files)
with out.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
out.with_suffix('.zip.sha256').write_text(digest+'  '+out.name+'\n')
print(len(files),out.name,out.stat().st_size,digest)
