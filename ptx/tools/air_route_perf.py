#!/usr/bin/env python3
"""Upstream and downstream performance of the .air route against the module compiled directly (zoc --target air).

For each PTX program (its harness directives removed, as agx_ptx_formalization_check.py does):

  upstream    zoc --target air --arch agx-g14c: PTX -> portable AIR (NAME.portable.air), the Metal copy (NAME.air)
              and, from the module in memory, the AGX object (NAME.o): "direct". ZLUDA_AIR_TIMINGS gives each stage.
              llc -mtriple=air -filetype=obj -air-output=air NAME.air: the file the device loads
              (NAME.device.air).
  downstream  each .air file read back from disk by opt O3 + llc -mtriple=agx with zoc's flags:
              portable.air, air (Metal copy) and device.air (the typed-pointer file the device loads).

Every route's object is compared with the direct one (identical or not; instructions per kernel). Times are the
minimum of --repeat runs (wall clock of each process).

Use only PTX that no proprietary compiler produced (PTX-formalization's tests/zluda/ came from ZLUDA's spirv_run tests,
largely nvcc output, and a few tests say they are nvcc's: leave them out).

    python3 ptx/tools/air_route_perf.py --zoc target/release/zoc --bin $LLVM/bin --out results.json PTX...
    python3 ptx/tools/air_route_perf.py --summarize results.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agx_ptx_formalization_check as h  # noqa: E402

AGX_FLAGS = ['-mtriple=agx', '-mcpu=agx-g14c', '-agx-uniform-constants', '-agx-launch-divisors']
DEVICE_FLAGS = ['-mtriple=air', '-filetype=obj', '-air-output=air']


def timed(cmd, env=None, timeout=600):
    start = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    return time.perf_counter() - start, r


def best(cmd, repeat, env=None):
    times, last = [], None
    for _ in range(repeat):
        t, last = timed(cmd, env)
        if last.returncode != 0:
            return None, last
        times.append(t)
    return min(times), last


def stage_times(text):
    """[zluda air] lines: '<stage>: <seconds> s' -> {stage: seconds} (summed when repeated)."""
    out = {}
    for m in re.finditer(r'\[zluda air\] ([^\n]*?):? ([0-9.]+) (m?s)\b', text):
        key, value = m.group(1).strip(), float(m.group(2)) / (1000 if m.group(3) == 'ms' else 1)
        out[key] = out.get(key, 0) + value
    return out


def text_section(path, bin_dir):
    """The .text bytes of an AGX object (llvm-objcopy when available, else the whole file)."""
    objcopy = os.path.join(bin_dir, 'llvm-objcopy')
    if os.path.exists(objcopy):
        with tempfile.NamedTemporaryFile(suffix='.bin') as f:
            r = subprocess.run([objcopy, '-O', 'binary', '--only-section=.text', path, f.name], capture_output=True)
            if r.returncode == 0:
                return open(f.name, 'rb').read()
    return open(path, 'rb').read()


def instructions(asm_path):
    """Instructions per kernel in an AGX assembly listing (lines indented by a tab that are not directives)."""
    counts, current = {}, None
    for line in open(asm_path, errors='replace'):
        m = re.match(r'^([A-Za-z_][\w.$]*):', line)
        if m and not m.group(1).startswith(('.L', '$')):
            current = m.group(1)
            counts.setdefault(current, 0)
        elif current and line.startswith('\t') and not line.lstrip().startswith(('.', '//', ';')) and line.strip():
            counts[current] += 1
    return counts


def run_one(path, args):
    rec = {'program': os.path.relpath(path, args.root) if args.root else path}
    try:
        module, _ = h.split_program(open(path, errors='replace').read())
    except Exception as e:  # noqa: BLE001
        rec['status'] = 'SPLIT-ERROR: ' + str(e)[:200]
        return rec
    tmp = tempfile.mkdtemp(dir=args.work)
    src = os.path.join(tmp, 'm.ptx')
    open(src, 'w').write(module)
    env = dict(os.environ, ZLUDA_AIR_TIMINGS='1')
    zoc = [args.zoc, '--target', 'air', '--arch', 'agx-g14c', '--output-dir', tmp, src]
    t, r = best(zoc, args.repeat, env)
    if t is None or not os.path.exists(os.path.join(tmp, 'm.o')):
        zoc.insert(1, '--ignore-errors')
        t, r = best(zoc, args.repeat, env)
        rec['ignore_errors'] = True
    if t is None or not all(os.path.exists(os.path.join(tmp, 'm' + e)) for e in ('.o', '.air', '.portable.air')):
        out = (r.stderr + r.stdout) if r else ''
        msg = [l for l in out.splitlines() if l.strip() and not l.startswith(('Pass "', 'Wrote to', '[zluda air]'))]
        rec['status'] = 'ZOC-FAILED: ' + ' | '.join(msg[:2])[:300]
        return rec
    rec['zoc_seconds'] = t
    rec['zoc_stages'] = stage_times(r.stderr + r.stdout)
    rec['ptx_bytes'] = len(module)
    p = lambda e: os.path.join(tmp, 'm' + e)  # noqa: E731
    rec['bytes'] = {e: os.path.getsize(p(e)) for e in ('.portable.air', '.air', '.o')}
    bin_ = lambda n: os.path.join(args.bin, n)  # noqa: E731

    # upstream: the Metal copy written as the device's .air (typed pointers, AIR's writer)
    t, r = best([bin_('llc'), *DEVICE_FLAGS, p('.air'), '-o', p('.device.air')], args.repeat)
    if t is None:
        rec['device_write'] = {'status': 'FAILED', 'error': (r.stderr or '')[:300]}
    else:
        rec['device_write'] = {'seconds': t}
        rec['bytes']['.device.air'] = os.path.getsize(p('.device.air'))

    direct_text = text_section(p('.o'), args.bin)
    # the direct object's assembly, for instruction counts (zoc wrote m.asm)
    direct_counts = instructions(p('.asm')) if os.path.exists(p('.asm')) else {}
    rec['direct_instructions'] = sum(direct_counts.values())
    rec['downstream'] = {}
    for form in ('.portable.air', '.air', '.device.air'):
        if not os.path.exists(p(form)):
            continue
        d = {}
        bc, obj, asm = p(form + '.bc'), p(form + '.o'), p(form + '.s')
        t1, r = best([bin_('opt'), *AGX_FLAGS, '-passes=default<O3>', p(form), '-o', bc], args.repeat)
        if t1 is None:
            d['status'] = 'OPT-FAILED: ' + (r.stderr or '').strip()[:300]
            rec['downstream'][form] = d
            continue
        t2, r = best([bin_('llc'), *AGX_FLAGS, '-filetype=obj', bc, '-o', obj], args.repeat)
        if t2 is None:
            d['status'] = 'LLC-FAILED: ' + (r.stderr or '').strip()[:300]
            rec['downstream'][form] = d
            continue
        # one process reading the file straight to an object, as a consumer of .air would (no separate opt run)
        t3, _ = best([bin_('llc'), *AGX_FLAGS, '-O3', '-filetype=obj', p(form), '-o', p(form + '.llc-only.o')],
                     args.repeat)
        d.update(opt_seconds=t1, llc_seconds=t2, llc_only_seconds=t3)
        same = text_section(obj, args.bin) == direct_text
        d['text_identical'] = same
        d['object_identical'] = open(obj, 'rb').read() == open(p('.o'), 'rb').read()
        if not same:
            subprocess.run([bin_('llc'), *AGX_FLAGS, bc, '-o', asm], capture_output=True)
            counts = instructions(asm)
            d['instructions'] = sum(counts.values())
            d['per_kernel_delta'] = {k: counts.get(k, 0) - direct_counts.get(k, 0)
                                     for k in sorted(set(counts) | set(direct_counts))
                                     if counts.get(k, 0) != direct_counts.get(k, 0)}
        rec['downstream'][form] = d
    rec['status'] = 'OK'
    rec['dir'] = tmp
    return rec


def summarize(path):
    """Per route: programs whose AGX code is that of the direct route, instructions against it, and failures."""
    import collections
    results = json.load(open(path))
    print(path, dict(collections.Counter(r['status'].split(':')[0] for r in results)))
    ok = [r for r in results if r['status'] == 'OK']
    for form in ('.portable.air', '.air', '.device.air'):
        counts, direct, route = collections.Counter(), 0, 0
        for r in ok:
            d = r['downstream'].get(form, {})
            if 'status' in d:
                counts[d['status'].split(':')[0]] += 1
                continue
            counts['identical' if d.get('text_identical') else 'differs'] += 1
            direct += r['direct_instructions']
            route += r['direct_instructions'] if d.get('text_identical') else d['instructions']
        delta = f' instructions {direct} -> {route} ({(route / direct - 1) * 100:+.2f}%)' if direct else ''
        print(f'  {form:14} {dict(counts)}{delta}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ptx', nargs='*')
    ap.add_argument('--summarize', metavar='JSON', help='summarize a results file instead of running')
    ap.add_argument('--zoc')
    ap.add_argument('--bin', help='LLVM bin directory (llc, opt, llvm-objcopy)')
    ap.add_argument('--out')
    ap.add_argument('--work', default=os.path.join(tempfile.gettempdir(), 'air-route-perf'))
    ap.add_argument('--root', default=os.getcwd(), help='programs are named relative to this')
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('-j', type=int, default=2)
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    if not (args.ptx and args.zoc and args.bin and args.out):
        ap.error('PTX files, --zoc, --bin and --out are required')
    os.makedirs(args.work, exist_ok=True)
    results = []
    with ThreadPoolExecutor(args.j) as pool:
        for i, rec in enumerate(pool.map(lambda x: run_one(x, args), args.ptx)):
            results.append(rec)
            ds = rec.get('downstream', {})
            flags = ' '.join(f'{k}:{"=" if v.get("text_identical") else v.get("status", "DIFF")}' for k, v in ds.items())
            print(f'[{i + 1}/{len(args.ptx)}] {rec["program"]}: {rec["status"][:80]} {flags}', flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
