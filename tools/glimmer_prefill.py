#!/usr/bin/env python3
"""Compare two plain Glimmer binaries under one external GPU lock.

python3 tools/glimmer_prefill.py MODEL BASELINE CANDIDATE > rows.jsonl
For docs/bench/glimmer-prefill-m4pro.jsonl use the official INT4 model and
ERYTH_NO_SERVER=1 ./build.sh at bbf6e8d and the revision adding the rows.
One unscored launch each, then three rounds rotating depths and alternating
the first binary at each depth. Report median and range of the CLI's wall
tok/s per chunk (rounded independently of seconds). --prefill-at uses zero
history and rejects drafting.
Power is SMC system power over the reported interval ending at the stderr
timing line (--gen 1 has no decode passes). No cache flushes.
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


def run(binary, model, depth):
    cmd = [binary, '--model', model, '--ids', IDS, '--gen', '1', '--prefill-at', str(depth)]
    timing = None
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as p:
        for line in p.stderr:
            if line.startswith('[eryth] glimmer prefill '):
                end = time.time()
                timing = re.fullmatch(r'\[eryth\] glimmer prefill (\d+) tokens in ([\d.]+)s '
                                      r'\(([\d.]+) tok/s\); decode 0 tokens .*', line.strip())
            elif not line.startswith('[eryth]'):
                print(line.rstrip(), file=sys.stderr)
    if p.returncode or not timing or int(timing[1]) != 1792:
        raise RuntimeError(f'invalid prefill run from {binary} at {depth}')
    return end, float(timing[2]), float(timing[3])


def measure(args, power):
    samples = {}
    engines = [('baseline', args.baseline), ('candidate', args.candidate)]
    for _, binary in engines:
        run(binary, args.model, DEPTHS[0])
    for r in range(3):
        for d in DEPTHS[r:] + DEPTHS[:r]:
            for name, binary in engines[::1 if r % 2 == 0 else -1]:
                end, seconds, rate = run(binary, args.model, d)
                time.sleep(2)  # SMC reports the preceding second
                energy = power_log.energy(power, end - seconds, end)
                row = dict(engine=name, mode='plain', depth=d, tokens=1792, round=r + 1,
                           seconds=seconds, tok_s=rate, energy_j=energy['energy_j'])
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
