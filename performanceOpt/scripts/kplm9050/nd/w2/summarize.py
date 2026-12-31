"""Verify local bench.sh captures. Run with --strict to require all three batches."""
import argparse
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

D = Path(__file__).resolve().parent
RUNS = D / 'runs'
MODELS = D.parent / 'models'
BATCHES = ('verify32', 'short', 'long')
TIMED = ('w4', 'mix', 'sym2')
REF = {'mix': 'mixref', 'sym2': 'symref'}
MODES = {'text': (7, 6, 192), 'image': (71, 14, 160)}
COLUMNS = ('batch mode model rounds steps_per_round steps wall_ms tps change_pct '
           'paired_pct paired_mean_pct faster_rounds mean_ms p95_ms prefill_ms '
           'raw_tps raw_wall_ms raw_prefill_ms unique_tokens unique_decode_tokens').split()
PARTITION = 'NPU:1, CPU:0, GPU:0, ISP:0'


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
        return h.hexdigest()


def hashes(path):
    result = {}
    for line in path.read_text().splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})\s+([^\s]+)', line)
        require(m and m[2] not in result, f'{path}: invalid or duplicate digest {line}')
        result[m[2]] = m[1]
    require(result, f'{path}: empty')
    return result


def template(name, sha, graphs):
    require(re.fullmatch('[a-z0-9_]+', name), name)
    if name not in graphs:
        log = (MODELS / (name + '.log')).read_text()
        partitions = re.findall(r'partition type (NPU:\d+, CPU:\d+, GPU:\d+, ISP:\d+)', log)
        require(set(partitions) == {PARTITION}, f'{name}: {partitions}')
        ok = MODELS / (name + '.ok')
        if ok.exists():
            require(hashes(ok) == {name + '.omc': sha}, f'{name}: template SHA-256')
        graphs[name] = dict(sha256=sha, partition=PARTITION)
    require(graphs[name]['sha256'] == sha, f'{name}: inconsistent template')


def model_files(model, graphs):
    folder = D / model
    manifest = json.loads((folder / 'manifest.json').read_text())
    sums = hashes(folder / 'SHA256SUMS')
    require(set(sums) == {'banks.bin', 'dec.omc', 'pf6.omc', 'pf14.omc', 'trace.omc'}
            and sums == {k: v['sha256'] for k, v in manifest.items()}, f'{model}: manifest')
    for name, item in manifest.items():
        path = folder / name
        # Portable captures may omit the large binaries. The device checked SHA256SUMS.
        if path.exists():
            require(path.stat().st_size == item['bytes'] and digest(path) == sums[name], path)
        if name == 'banks.bin':
            require(item['bytes'] == 28 * (7667712 if model in REF else 15335424), path)
            continue
        require(item['changed_scales'] == 112 and item['original_W4_head_bytes'] ==
                (66908160 if name in ('dec.omc', 'trace.omc') else 0), path)
        template(item['template'], item['template_sha256'], graphs)
    return manifest


def expected(batch):
    verify = batch == 'verify32'
    models = TIMED + tuple(REF.values()) if verify else TIMED
    for mode, (_, _, long_steps) in MODES.items():
        n = 32 if verify else 64 if batch == 'short' else long_steps
        for model in models:
            for i in range(1 if verify else 3):
                tag = model + '_' + mode[0] + ('' if verify else str(i))
                yield tag, model, mode, str(n), 'kv' if verify else 'time'


def read_run(folder, row):
    tag, model, mode, steps, kind = row
    n = int(steps)
    prompt, width, _ = MODES[mode]
    graph, pf = ('pick4', 'opt') if model == 'w4' else ('dec', 'pf')
    path = folder / (tag + '.log')
    s = path.read_text()
    lines = s.splitlines()
    for line in ('priority=3', 'strict: NPU only, fallback disabled, requested mode=4 band=0',
                 'selected HIAI_F', 'loading ' + graph, 'affinity=4000 rc=0',
                 'npu_selection=1 diagnostic_logits=0',
                 f'prefill_graph={pf}{width} rows={width} shared_kv=28 shared_banks=28'):
        require(lines.count(line) == 1, f'{path}: expected {line}')
    require(lines[-2:] == ['PASS', 'rc=0'], path)
    def match(pattern):
        found = re.findall('^' + pattern + '$', s, re.M)
        require(len(found) == 1, f'{path}: expected {pattern}')
        return found[0]
    match(r'load_ms=[\d.]+ layers=28 calls=1')
    match(r'kv_us=[\d.]+ pick_us=[\d.]+ head_in_graph=1')
    match(rf'pf{width}_calls={(prompt-1)//width} tail=1 chunk_wall_ms=[\d.]+ chunk_sync_ms=[\d.]+')
    begin, end = map(float, match(r'monotonic_begin_ms=([\d.]+) monotonic_end_ms=([\d.]+)'))
    prefill, wall = map(float, match(rf'prompt={prompt} prefill_ms=([\d.]+) wall{n}_ms=([\d.]+)'))
    steps_log = re.findall(r'^step=(\d+) token=(\d+) total_ms=([\d.]+) head_ms=0\.0+$', s, re.M)
    require([int(x[0]) for x in steps_log] == list(range(n+1)) and
            sum(line.startswith('step=') for line in lines) == n+1, f'{path}: step indices')
    tokens = [int(x[1]) for x in steps_log]
    times = [float(x[2]) for x in steps_log]
    require(max(tokens) < 84480 and min(times) > 0 and times[0] == prefill, path)
    require(wall > 0 and abs(end-begin-wall) < .001 and
            -.01 <= wall-sum(times[1:]) < .01*wall, f'{path}: timing')
    result = dict(tag=tag, model=model, mode=mode, steps=n, tokens=tokens, wall_ms=wall,
                  prefill_ms=prefill, tps=1000*n/wall, latencies_ms=times[1:])
    if kind == 'kv':
        kv = hashes(folder / (tag + '.kvsum'))
        require(set(kv) == {'nd/full_kv.bin'}, tag)
        result['kv_sha256'] = kv['nd/full_kv.bin']
    return result


def read_batch(batch, common, graphs, manifests):
    folder = RUNS / batch
    settings = (folder / 'settings').read_bytes()
    require(settings == (RUNS / (batch + '.plan')).read_bytes(), f'{batch}: plan differs')
    rows = [tuple(s.split()) for s in settings.decode().splitlines()]
    require(sorted(rows) == sorted(expected(batch)), f'{batch}: incomplete or duplicate runs')
    require(hashes(folder / 'common.sha256') == common, f'{batch}: common SHA-256')
    for model in sorted({r[1] for r in rows}):
        require(hashes(folder / (model + '.features')) ==
                {'emb84480.bin': common['emb84480.bin'], 'vit_phone.bin': common['w2_vit/vit8_phone.bin']},
                f'{batch}/{model}: inputs')
        if model != 'w4':
            if model not in manifests:
                manifests[model] = model_files(model, graphs)
            require(hashes(folder / (model + '.sha256')) ==
                    {k: v['sha256'] for k, v in manifests[model].items()}, f'{batch}/{model}: SHA-256')
    return {row[0]: read_run(folder, row) for row in rows}


def verify(batches):
    checks = []
    for mode in MODES:
        if 'verify32' in batches:
            runs = batches['verify32']
            for model, ref in REF.items():
                a, b = (runs[k + '_' + mode[0]] for k in (model, ref))
                for key in ('tokens', 'kv_sha256'):
                    require(a[key] == b[key], f'verify32/{model}/{mode}: {key} differs from {ref}')
                checks.append(dict(mode=mode, model=model, reference=ref, steps=32,
                                   tokens_checked=33, tokens_equal=True, kv_equal=True,
                                   kv_sha256=a['kv_sha256'], unique_tokens=len(set(a['tokens']))))
        for model in TIMED:
            runs = [r for group in batches.values() for r in group.values()
                    if r['mode'] == mode and r['model'] == model]
            longest = max(runs, key=lambda r: r['steps'])
            for r in runs:
                require(r['tokens'] == longest['tokens'][:r['steps']+1],
                        f"{r['tag']}: token sequence differs from {longest['tag']}")
    return checks


def metrics(batch, runs):
    for mode in MODES:
        def rounds(model):
            return [runs[f'{model}_{mode[0]}{i}'] for i in range(3)]
        base = rounds('w4')
        for model in TIMED:
            rows = rounds(model)
            n = sum(r['steps'] for r in rows)
            wall = sum(r['wall_ms'] for r in rows)
            paired = [100*(r['tps']/w['tps']-1) for r, w in zip(rows, base)]
            lat = [t for r in rows for t in r['latencies_ms']]
            yield dict(batch=batch, mode=mode, model=model, rounds=len(rows),
                       steps_per_round=rows[0]['steps'], steps=n, wall_ms=wall, tps=1000*n/wall,
                       change_pct=100*(sum(r['wall_ms'] for r in base)/wall-1),
                       paired_pct=paired, paired_mean_pct=statistics.mean(paired),
                       faster_rounds=sum(x > 0 for x in paired), mean_ms=wall/n,
                       p95_ms=statistics.quantiles(lat, n=100, method='inclusive')[94],
                       prefill_ms=statistics.mean(r['prefill_ms'] for r in rows),
                       raw_tps=[r['tps'] for r in rows], raw_wall_ms=[r['wall_ms'] for r in rows],
                       raw_prefill_ms=[r['prefill_ms'] for r in rows],
                       unique_tokens=len(set(rows[0]['tokens'])),
                       unique_decode_tokens=len(set(rows[0]['tokens'][1:])))


def summarize(strict=False):
    available = [name for name in BATCHES if (RUNS / name / 'settings').is_file()]
    missing = [name for name in BATCHES if name not in available]
    require(available and (not strict or not missing), f'missing batches: {missing}')
    graphs, manifests = {}, {}
    common = hashes(RUNS / available[0] / 'common.sha256')
    expected_files = {'nd/run6': D.parent / 'run', 'nd/run2': D / 'run2',
                      'nd/banks.bin': D.parent / 'banks.bin', 'emb84480.bin': D.parents[2] / 'emb84480.bin',
                      'w2_vit/vit8_phone.bin': D / 'vision/vit8_phone.bin'}
    for name in ('pick4', 'opt6', 'opt14'):
        key = 'nd/' + name + '.omc'
        expected_files[key] = MODELS / (name + '.omc')
        template(name, common[key], graphs)
    require(common.keys() == expected_files.keys(), 'common file list')
    for name, path in expected_files.items():
        if path.exists() or name == 'w2_vit/vit8_phone.bin':
            require(digest(path) == common[name], f'{name}: local SHA-256')
    batches = {k: read_batch(k, common, graphs, manifests) for k in available}
    checks = verify(batches)
    rows = [row for k, runs in batches.items() if k != 'verify32' for row in metrics(k, runs)]
    timing = dict(batch_size=1, layers=28, vocabulary=84480, head='W4, full vocabulary, greedy Top-1',
                  decode='1000 * total steps / total wall_ms, includes KV writes and selection, excludes step 0',
                  prefill='mean step 0 including first token, excludes model load and CPU W8A8 ViT',
                  p95='inclusive percentile of all decode step times in the three rounds',
                  change_pct='pooled throughput vs matching W4 batch and mode',
                  paired_pct='per-round throughput change vs W4 at the same round index, in percent',
                  unique_tokens='distinct IDs in steps 0..N; unique_decode_tokens excludes step 0')
    output = dict(batches=available, missing_batches=missing, complete=not missing, timing=timing,
                  vision_sha256=common['w2_vit/vit8_phone.bin'], common_sha256=common, graphs=graphs,
                  manifests=manifests, checks=checks, metrics=rows, runs=batches)
    with (RUNS / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (RUNS / 'summary.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print('Checked', available, 'missing', missing, 'direct/expanded pairs', len(checks))
    for row in rows:
        print('{batch} {mode} {model} {tps:.3f} tok/s {change_pct:+.2f}% vs W4'.format(**row))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true', help='require verify32, short and long')
    try:
        summarize(parser.parse_args().strict)
    except (ValueError, OSError, KeyError) as e:
        parser.error(str(e))
