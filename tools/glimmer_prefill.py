#!/usr/bin/env python3
"""Compare two plain Glimmer binaries under one external GPU lock.

python3 tools/glimmer_prefill.py MODEL BASELINE CANDIDATE > rows.jsonl
Use the official INT4 model and ERYTH_NO_SERVER=1 ./build.sh at bbf6e8d
and c4173b5 for docs/bench/glimmer-prefill-m4pro.jsonl. For the --long
rows use c4173b5 and the revision adding glimmer-prefill-long-m4pro.jsonl.
One unscored launch each, then three rounds rotating depths and alternating
the first binary at each depth. Report median and range of the CLI's wall
tok/s per chunk (rounded independently of seconds). --prefill-at uses zero
history and rejects drafting.
--long uses a 1,048,576-token context and generates 64 tokens. The deepest
chunk starts at 1,000,000 so the prompt and generation fit. Power is SMC
system power over the prefill interval, inferred from the stderr timing
line minus the reported decode time. No cache flushes.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import power_log

ROOT = Path(__file__).resolve().parents[1]
IDS = ROOT / 'server-rs/data/eryth-prompts-v1-glimmer-ids_2048.txt'
DEPTHS = (32768, 65536, 131072)
LONG_DEPTHS = (0, 32768, 131072, 524288, 1000000)


def run(binary, args, depth):
    gen = 64 if args.long else 1
    cmd = [binary, '--model', args.model, '--ids', IDS, '--gen', str(gen), '--prefill-at', str(depth)]
    if args.long:
        cmd += ['--ctx', '1048576']
    timing = None
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as p:
        for line in p.stderr:
            if line.startswith('[eryth] glimmer prefill '):
                end = time.time()
                timing = re.fullmatch(r'\[eryth\] glimmer prefill (\d+) tokens in ([\d.]+)s '
                                      r'\(([\d.]+) tok/s\); decode (\d+) tokens in ([\d.]+)s: .*', line.strip())
            elif not line.startswith('[eryth]'):
                print(line.rstrip(), file=sys.stderr)
    if p.returncode or not timing or int(timing[1]) != 1792 or int(timing[4]) != gen - 1:
        raise RuntimeError(f'invalid prefill run from {binary} at {depth}')
    return end - float(timing[5]), float(timing[2]), float(timing[3])


def measure(args, power):
    samples = {}
    depths = LONG_DEPTHS if args.long else DEPTHS
    engines = [('baseline', args.baseline), ('candidate', args.candidate)]
    for _, binary in engines:
        run(binary, args, depths[0])
    for r in range(3):
        for d in depths[r:] + depths[:r]:
            for name, binary in engines[::1 if r % 2 == 0 else -1]:
                end, seconds, rate = run(binary, args, d)
                time.sleep(2)  # SMC reports the preceding second
                energy = power_log.energy(power, end - seconds, end)
                row = dict(engine=name, mode='plain', depth=d, tokens=1792, round=r + 1,
                           seconds=seconds, tok_s=rate, energy_j=energy['energy_j'])
                if args.long:
                    row.update(ctx=1048576, gen=64)
                if not energy['energy_j'] or energy['energy_j'] <= 0:
                    print(json.dumps(dict(row, contended=True, failed_probe='SMC PSTR')), flush=True)
                    raise RuntimeError('invalid system power reading')
                row['tok_j'] = round(1792 / energy['energy_j'], 4)
                print(json.dumps(row), flush=True)
                samples.setdefault((d, name), []).append(row)
    for key, rows in sorted(samples.items()):
        for metric in ('tok_s', 'tok_j'):
            values = [row[metric] for row in rows]
            print(*key, metric, statistics.median(values), min(values), max(values), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long', action='store_true')
    for name in ('model', 'baseline', 'candidate'):
        parser.add_argument(name)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / 'build') as tmp:
        power = Path(tmp) / 'power.jsonl'
        with subprocess.Popen([sys.executable, power_log.__file__, power, '--until-pid', str(os.getpid())]) as log:
            try:
                measure(args, power)
            finally:
                log.terminate()


if __name__ == '__main__':
    main()
