"""Rebuild the fixed 21-case Kirin 9050 snapshot from logs, with Python 3.9+."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as stats
import struct
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
FULL = HERE / 'raw' if (HERE / 'raw').is_dir() else HERE.parents[1]
S = 'speed90/'
N = S + 'nd/'
R = N + 'results/'
V = 84480
TARGET = 120
ZIP = 'kirin9050_v84480_benchmarks.zip'
PLAN = {'single': '单图内置', 'large': '单图外置18层', 'bank': '单图外置28层', 'three': '三图'}
INPUT = {'text': '文本', 'image': '图文'}
files = set()


def source(name):
    files.add(name)
    return FULL / name


def load(name):
    return json.loads(source(name).read_text(encoding='utf-8'))


def percentile(values, q):
    x = sorted(values)
    t = (len(x) - 1) * q
    lo, hi = math.floor(t), math.ceil(t)
    return x[lo] + (x[hi] - x[lo]) * (t - lo)


def groups(nd, old, early):
    # Explicit map keeps later tuning runs and diagnostic captures out of timing.
    for key in ('single_text', 'large_text', 'bank_text', 'three_text',
                'single_image', 'large_image', 'single_long_text', 'large_long_text',
                'single_long_image', 'large_long_image'):
        ref = nd['benchmarks'][key]
        label = 'W4A8 NPU ' + PLAN[key.split('_')[0]]
        yield key, label, ref, [R + r['tag'] + '.log' for r in ref['runs']], len(ref['graphs'])
    for mode in INPUT:
        ref = old['W4A16'][mode]
        yield 'w4a16_' + mode, 'W4A16 正式分图', ref, [S + f for f in ref['logs']], 58
    for key, label, calls in [('W4A16_default', 'W4A16 默认', 58),
                              ('FP16_default', 'FP16 默认', 36),
                              ('FP16_parallel_head', 'FP16 并行头', 36)]:
        ref = old[key]
        yield key, label, ref, [S + f for f in ref['logs']], calls
    for key, label in [('split', '分图复测'), ('full', '逐层合图')]:
        ref = old['paired_text_experiment'][key]
        yield 'pair_' + key, 'W4A16 ' + label, ref, [S + 'fused/' + f for f in ref['logs']], ref['calls']
    for key, ref in early['runs'].items():
        label, calls = ('FP16 早期', 36) if key.startswith('fp16') else ('W4A8 CPU 混合', 8)
        yield 'bench32_' + key, label, ref, ['results/bench32_' + key + '.log'], calls


def parse(name, prompt, calls, ref, idx):
    log = source(name).read_text()
    assert log.rstrip().endswith('PASS\nrc=0') and 'selected HIAI_F' in log, name
    assert 'Kirin9050Pro_v2_0' in log
    if name.startswith(S):
        assert 'strict: NPU only, fallback disabled' in log
    if name.startswith(R):
        assert 'affinity=4000 rc=0' in log and 'priority=3' in log and 'mode=4 band=0' in log
        assert re.findall(r'^loading (\w+)', log, re.M) == ref['graphs']
    n, pf, count, wall = re.search(r'prompt=(\d+) prefill_ms=([\d.]+) wall(\d+)_ms=([\d.]+)', log).groups()
    wall, count = float(wall), int(count)
    assert int(n) == prompt and count == ref.get('decode_steps_per_run', 32)
    rows = [(int(i), int(tok), float(t), float(h)) for i, tok, t, h in re.findall(
        r'^step=(\d+) token=(\d+) total_ms=([\d.]+) head_ms=([\d.]+)', log, re.M)]
    assert [r[0] for r in rows] == list(range(count + 1)), name
    assert all(0 <= tok < V and t > 0 and ((h == 0) == (calls == 1)) for _, tok, t, h in rows)
    assert abs(float(pf) - rows[0][2]) < .00006
    assert abs(wall - sum(r[2] for r in rows[1:])) < .01 * wall
    load_ms = float(re.search(r'load_ms=([\d.]+)', log)[1])
    # Parallel workers overlap. Summing their RunSync measurements would double count time.
    graphs = [float(x) for x in re.findall(r'^graph=\d+ avg_ms=([\d.]+)', log, re.M)]
    if name.startswith(S):
        assert len(graphs) == calls
    aux = re.search(r'kv_us=([\d.]+) pick_us=([\d.]+) head_in_graph=(\d)', log)
    if name.startswith(R):
        assert aux and int(aux[3]) == (calls == 1)
        assert abs(ref['runs'][idx]['wall_ms'] - wall) < 1e-6
    return dict(rows=rows, wall=wall, load=load_ms,
                pf=float(pf) if not name.startswith(S) else rows[0][2],
                sync=sum(graphs) if graphs and 'workers=' not in log else None,
                kv=float(aux[1]) if aux else None, pick=float(aux[2]) if aux else None)


def metrics(runs, prompt, legacy):
    def avg(key):
        return stats.fmean(r[key] for r in runs) if runs[0][key] is not None else None
    steps = [v for r in runs for v in r['rows'][1:]]
    times = [v[2] for v in steps]
    wall = sum(r['wall'] for r in runs)
    ms = wall / len(times)
    pf = avg('pf')
    p95 = sorted(times)[30] if legacy else percentile(times, .95)
    return {'Decode总步数': len(times), '加载均值_ms': avg('load'), 'Prefill均值_ms': pf,
            'Prefill_位置每秒': 1000 * prompt / pf, 'Decode总墙钟_ms': wall,
            'Decode_token每秒': 1000 / ms, '每步均值_ms': ms,
            'P50_ms': stats.median(times), 'P95_ms': p95, '最小_ms': min(times), '最大_ms': max(times),
            'P95方法': '第31/32' if legacy else '线性插值',
            '输出头含选词均值_ms': stats.fmean(v[3] for v in steps) if steps[0][3] else None,
            '每步串行RunSync合计_ms': avg('sync'), '每步KV_us': avg('kv'), '每步选词_us': avg('pick'),
            '距120缺口_token每秒': TARGET - 1000 / ms, '达到120需提速倍数': ms * TARGET / 1000,
            '每步需缩短_ms': ms - 1000 / TARGET}


def timings(nd, old, early):
    summaries, trials, tokens, ids = [], [], [], {}
    for key, label, ref, names, calls in groups(nd, old, early):
        mode = 'image' if key.endswith('image') else 'text'
        n = 71 if mode == 'image' else 7
        legacy = key.startswith('bench32_')
        runs = [parse(name, n, calls, ref, i) for i, name in enumerate(names)]
        size = len(runs[0]['rows']) - 1
        common = {'组名': key, '方案': label, '输入': INPUT[mode], '输入位置数': n,
                  '每轮Decode步数': size, '每步图调用数': calls}
        rollup = metrics(runs, n, legacy)
        for col, fields in [('Decode_token每秒', ['decode_tps']), ('每步均值_ms', ['decode_mean_ms', 'ms_per_token', 'mean_ms']),
                            ('P50_ms', ['decode_p50_ms', 'p50_ms']), ('P95_ms', ['decode_p95_ms', 'p95_ms']),
                            ('Prefill均值_ms', ['prefill_incl_first_head_ms', 'prefill_ms'])]:
            expected = next(ref[k] for k in fields if k in ref)
            assert abs(rollup[col] - expected) < 1e-7, (key, col, rollup[col], expected)
        if 'load_ms' in ref:
            assert abs(rollup['加载均值_ms'] - ref['load_ms']) < 1e-7
        summaries.append({**common, '轮数': len(runs), **rollup})
        for i, (name, run) in enumerate(zip(names, runs), 1):
            detail = {**common, '轮次': i, '日志': name}
            run_ids = [r[1] for r in run['rows']]
            assert ids.setdefault(key, run_ids) == run_ids
            if legacy:
                assert run_ids == ref['ids']
            one = metrics([run], n, legacy)
            if 'per_run_tps' in ref:
                assert abs(one['Decode_token每秒'] - ref['per_run_tps'][i - 1]) < 1e-7
            trials.append({**detail, **one})
            for step, tok, t, h in run['rows']:
                tokens.append({**detail, '阶段': 'decode' if step else 'prefill', 'step': step,
                               '已处理位置数': n + step, '输出ID': tok, '耗时_ms': t,
                               '输出头含选词_ms': h or None, '图内融合输出头': '是' if calls == 1 else '否'})
    for key, seq in ids.items():
        if key.split('_')[0] in PLAN:
            mode = key.split('_')[-1]
            assert seq == ids['single_long_' + mode][:len(seq)]
    assert len(summaries) == 21 and len(trials) == 42 and len(tokens) == 2538
    assert sum(t['日志'].startswith(R) for t in trials) == 22
    return summaries, trials, tokens, ids


def logits(name):
    raw = source(name).read_bytes()
    assert len(raw) == 2 * V
    values = [v for v, in struct.iter_unpack('<e', raw)]
    assert all(map(math.isfinite, values))
    return values


def accuracy(nd, ids):
    out = []
    for mode in INPUT:
        a8, a16 = 'single_' + mode, 'w4a16_' + mode
        refs = [(a8, R + a8 + '.json', R + a8),
                (a16, S + 'reference16_' + mode + '.json', S + mode)]
        for stem in ('fp16_', 'w4_'):
            refs.append(('bench32_' + stem + mode, 'results/' + stem + mode + '.json', 'results/' + stem + mode))
        if mode == 'text':
            refs.append(('pair_full', S + 'fused/reference16_text.json', S + 'fused/text'))
        first = {}
        for key, name, prefix in refs:
            data = load(name)
            data = data.get('logits', data)
            a = data.get('phone', data.get('phone_ids', data.get('argmax_a')))
            b = data.get('ref', data.get('reference_ids', data.get('argmax_b')))
            assert a == ids[key][:3]
            for j in range(3):
                fn = f'{prefix}_{j}.bin'
                vals = logits(fn)
                assert vals.index(max(vals)) == a[j]
                if j == 0:
                    first[key] = vals, fn
                if key == a8:
                    for tag in ('original', 'all', 'large', 'check'):
                        assert source(f'{R}{tag}_{mode}_{j}.bin').read_bytes() == source(fn).read_bytes()
                out.append({'对照类型': '同精度 PyTorch', '输入': INPUT[mode], '输出序号': j+1, '真机组名': key,
                            '对照': 'PyTorch', '真机ID': a[j], '对照ID': b[j], 'Top1一致': int(a[j] == b[j]),
                            '余弦': data.get('cos', data.get('cosine'))[j], '最大绝对误差': data['max_abs'][j],
                            '真机文件': fn, '对照来源': name})
        assert nd['checks'][mode]['torch'] == load(R + a8 + '.json')
        for key in ['bench32_fp16_' + mode, a16]:
            x, xf = first[a8]
            y, yf = first[key]
            cos = math.fsum(p*q for p, q in zip(x, y)) / (math.hypot(*x) * math.hypot(*y))
            left, right = x.index(max(x)), y.index(max(y))
            out.append({'对照类型': '跨精度真机', '输入': INPUT[mode], '输出序号': 1, '真机组名': a8, '对照': key,
                        '真机ID': left, '对照ID': right, 'Top1一致': int(left == right), '余弦': cos,
                        '最大绝对误差': max(abs(p-q) for p, q in zip(x, y)), '真机文件': xf, '对照来源': yf})
    assert len(out) == 31
    return out


def save(stem, rows):
    path = HERE / ('benchmark_' + stem + '.csv')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, '.12f').rstrip('0').rstrip('.') if isinstance(v, float) else v
                             for k, v in row.items()})
    print(path.name, len(rows))
    return path


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to keep validation enabled')
    nd, old, early = load(N + 'summary.json'), load(S + 'summary.json'), load('results/bench32.json')
    assert nd['vocab_size'] == old['vocab'] == early['vocab_size'] == V
    for model in ['single28', 'large28', 'all28', 'c14', 'end14', 'ch']:
        root = N + 'models/' + model
        assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in source(root + '.log').read_text()
        graph = source(root + '.json').read_text()
        assert 'NPUCL' in graph and 'CPUCL' not in graph
        assert nd['models'][model]['sha256'] == source(R + model + '.sha256').read_text().split()[0]
    assert load('results/linear_check.json')['summary'] == early['linear_check']
    summaries, trials, tokens, ids = timings(nd, old, early)
    checks = accuracy(nd, ids)
    outputs = [save(k, rows) for k, rows in [('summary', summaries), ('runs', trials),
                                            ('tokens', tokens), ('accuracy', checks)]]
    files.update(['bench32.c', 'results/vit.log', 'results/summary.json', S+'split.c', S+'fused_full.c',
                  S+'fast.c', S+'strict.c', N+'run.c', N+'reference.py', S+'reference16.py', 'reference.py'])
    for mode in INPUT:
        files.update([S+'official_trace_'+mode+'.log', 'results/fp16_'+mode+'.log',
                      'results/w4_'+mode+'.log', S+'fused/trace_text.log'])
        files.update(R + tag + '_' + mode + '.log' for tag in ['original', 'all', 'large', 'check', 'single'])
    archive = {p.name: p for p in [HERE / 'BENCHMARKS.md', Path(__file__).resolve(), *outputs]}
    archive.update({'raw/' + name: FULL / name for name in sorted(files)})
    with ZipFile(HERE / ZIP, 'w', compression=ZIP_DEFLATED) as z:
        manifest = []
        for name, path in archive.items():
            data = path.read_bytes()
            z.writestr(name, data)
            manifest.append(hashlib.sha256(data).hexdigest() + '  ' + name + '\n')
        z.writestr('SHA256SUMS', ''.join(manifest))
    with ZipFile(HERE / ZIP) as z:
        assert z.testzip() is None
        print(ZIP, len(z.namelist()), 'files')


if __name__ == '__main__':
    main()
