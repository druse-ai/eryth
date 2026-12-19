#!/usr/bin/env python3
"""eryth per-chip kernel autotuning: find the fastest exact launch geometry for this GPU and save it as a profile
that eryth loads at start (see `apply_tune` in src/tune.mm and docs/design.md "Per-chip tuning").

  eryth tune --model DIR [--lock FILE] [--mlx-python PY] [--budget-min 20]      # same as:
  tools/autotune.py --exe build/eryth --model DIR ...

Stdlib only. Every engine run is its own process (the knobs are compile-time macros of the kernels), started with
QW_TUNE=off so no existing profile leaks in, and, when --lock names lock files, queued as one GPU job by
tools/gpu_queue.py (a GPU job queue's `--bench` when one is installed, else `lockf -k` of each file).

Phases:
  0. reference: the default config's greedy tokens and per-step top-5 logits (--dump-logits) on the bench prompt
     (>= 4K tokens: two prefill chunks, sparse attention on) and on the 2K exactness prompt; its result row gives the
     defaults this build picked (nsg, gusg, ... in "knobs").
  1. prune: one knob at a time away from the default, each run is `--profile` (per-kernel us of QW_PROFN-1 decode
     passes after a warm-up pass at the bench depth) plus the timed prefill of the bench prompt. Default runs are
     interleaved every few candidates; their spread is the noise floor. A candidate survives if its own metric
     (decode: sum of kernel times; prefill: tok/s) beats the default by more than max(min gain, 3 sigma) and the
     other metric does not regress by more than that.
  2. exactness of each survivor: greedy tokens and top-5 logits identical to the default (E1). Different logits
     mean the knob changed a summation order: then the teacher-forced agreement and KL against mlx-vlm
     (tools/kv_compare.py --ref, reference from tools/ref.py tfdir via --mlx-python) must be no worse than the
     default's (agreement >= default - 1 of 32, mean KL <= default + 0.004); such knobs are marked E2. Without an
     mlx-vlm reference, E2 knobs are rejected.
  3. combine: add survivors greedily, biggest gain first, keeping each only if the combination improves again.
     The combination is re-checked for exactness on both prompts.
  4. confirm: interleaved A/B (default, tuned, default, tuned, ...) end-to-end runs; the profile keeps the tuned
     knobs only if decode or prefill gains beyond 2 standard errors and neither regresses beyond that. Otherwise
     it records that the defaults are already the fastest measured here (env = {}).
The profile (JSON, keyed by the GPU name, architecture, core count, with macOS and the kernel-source hash) goes to
<engine>/tune/<id>.json by default, with every measurement as evidence. Machine state is sampled for the whole run.
"""
import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_queue  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.dirname(HERE)
TUNE_KEYS = ["QW_GUSG", "QW_MDSG", "QW_HSPLIT", "QW_DX", "QW_KS", "QW_CMAX", "QW_PMIN", "QW_QBK", "QW_NBK",
             "QW_BM32", "QW_NOSPLITK", "QW_BMG64"]
DX_BITS = {1: "hc_pre unrolled ssq loads", 256: "shared expert in the router dispatch",
           512: "idx_topk in registers", 4096: "gated norm folded into delta_step"}


def log(msg):
    print(f"[autotune {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def knob_space(defaults, nax):
    """(knob, value, primary metric, kernels it touches) for the one-at-a-time sweep, most promising first.
    knob is an env name, "nsg", or "dx:<bit>" (that bit cleared/set relative to the default mask)."""
    d = defaults
    c = []
    for v in (1, 2, 4, 8):
        if v != d["nsg"]:
            c.append(("nsg", v, "decode", "matvecs, router, lm_head, ssq partials"))
    for v in (2, 4, 6, 12, 16, 32):
        if v != d["mdsg"]:
            c.append(("QW_MDSG", v, "decode", "moe_down"))
    for v in (1, 2, 4, 8):
        if v != d["gusg"]:
            c.append(("QW_GUSG", v, "decode", "moe_gate_up"))
    for v in (1, 2, 4):
        if v != d["hsplit"]:
            c.append(("QW_HSPLIT", v, "decode", "hc_pre"))
    for v in (32, 64, 128, 256):
        if v != d["ks"]:
            c.append(("QW_KS", v, "decode", "attn_decode, attn_combine, prefill attention"))
    for bit in DX_BITS:
        c.append((f"dx:{bit}", 0 if d["dx"] & bit else 1, "decode", DX_BITS[bit]))
    for v in (1024, 2048, 4096):
        if v != d["cmax"]:
            c.append(("QW_CMAX", v, "prefill", "prefill chunk size"))
    if nax:
        c.append(("QW_NBK", 64 if d["nbk"] == 32 else 32, "prefill", "tensor-op K step"))
    else:
        c.append(("QW_QBK", 64 if d["qbk"] == 32 else 32, "prefill", "simdgroup-matrix K step"))
    c.append(("QW_BM32", 1, "prefill", "qmm_x 32-row tiles"))
    c.append(("QW_NOSPLITK", 1, "prefill", "no split-K for skinny matmuls"))
    c.append(("QW_BMG64", 32, "prefill", "64-pair expert tiles from 32 pairs/expert"))
    return c


def full_space_size(nax):
    # the whole product the one-at-a-time sweep stands in for (CMAX counted over its useful powers of two)
    n = 4 * 4 * 32 * 3 * 7 * 16  # nsg, gusg, mdsg 1..32, hsplit, ks 16..1024, dx 4 bits
    n *= 5 * 2 * 2 * 2 * 3     # cmax 256..4096, qbk|nbk, bm32, nosplitk, bmg64 off/32/64
    return n


def env_of(cfg, defaults):
    """cfg: {knob: value} -> (env dict, nsg or 0)"""
    env, nsg, dx = {}, 0, defaults["dx"]
    for k, v in cfg.items():
        if k == "nsg":
            nsg = v
        elif k.startswith("dx:"):
            bit = int(k[3:])
            dx = (dx | bit) if v else (dx & ~bit)
        else:
            env[k] = str(v)
    if dx != defaults["dx"]:
        env["QW_DX"] = hex(dx)
    return env, nsg


def label(cfg):
    return ",".join(f"{k}={v}" for k, v in cfg.items()) or "default"


class Runner:
    def __init__(self, a):
        self.a = a
        self.base_env = {k: v for k, v in os.environ.items() if not k.startswith("QW_")}
        self.base_env["QW_PRESET"] = "none"  # the sweep times the plain decode kernels
        leaked = [k for k in os.environ if k.startswith("QW_")]
        if leaked:
            log(f"ignoring QW_* variables from the environment for the tune: {', '.join(leaked)}")
        self.base_env["QW_TUNE"] = "off"
        self.runs = 0
        self.gpu_s = 0.0
        self.queue_modes = {}   # how the runs were queued: {mode: runs}

    def run(self, cfg, defaults, args, extra_env=None, timeout=1800, exe_args=None):
        env, nsg = env_of(cfg, defaults) if defaults else ({}, 0)
        e = dict(self.base_env)
        e.update(env)
        e.update(extra_env or {})
        cmd = (exe_args or [self.a.exe]) + args + (["--nsg", str(nsg)] if nsg else [])
        if self.a.lock:   # outermost first, as given (lockf -k, or a job queue's --bench; tools/gpu_queue.py)
            mode, pre, _ = gpu_queue.prefix("autotune", self.a.lock)
            self.queue_modes[mode] = self.queue_modes.get(mode, 0) + 1
            cmd = pre + cmd
        t0 = time.time()
        p = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=timeout)
        dt = time.time() - t0
        self.runs += 1
        self.gpu_s += dt
        return p, dt

    def common(self, full_ctx=False):
        # sweep and exactness runs use a small KV (--bench-ctx; allocating the native context costs ~10 s per run and
        # does not change kernel times: only the KV row stride depends on it); the A/B runs use --ctx
        # --exact-plain: kernel launch knobs are tuned on plain decoding (no drafter weights loaded)
        return ["--model", self.a.model, "--ctx", self.a.ctx if full_ctx else str(self.a.bench_ctx), "--exact-plain"]


PROF_HEAD = re.compile(r"\[profile\] pass nt=1 pos=\d+: (\d+) dispatches, sum of kernel times ([\d.]+) us, span ([\d.]+) us")
PROF_ROW = re.compile(r"^\s+(\S+)\s+([\d.]+) us\s+[\d.]+%\s+x(\d+)")
PREFILL = re.compile(r"\[eryth\] prefill (\d+) tokens in ([\d.]+)s")


def parse_profile(err):
    passes, cur = [], None
    for line in err.splitlines():
        m = PROF_HEAD.search(line)
        if m:
            cur = {"dispatches": int(m.group(1)), "sum_us": float(m.group(2)), "span_us": float(m.group(3)), "k": {}}
            passes.append(cur)
            continue
        m = PROF_ROW.match(line)
        if m and cur is not None:
            cur["k"][m.group(1)] = float(m.group(2))
    pm = PREFILL.search(err)
    return passes[1:], (int(pm.group(1)) / float(pm.group(2)) if pm else None)


def microbench(r, cfg, defaults, ids_bench, npass):
    p, dt = r.run(cfg, defaults, r.common() + ["--ids", ids_bench, "--profile", "--warmup", "1024"],
                  extra_env={"QW_PROFN": str(npass + 1)})
    if p.returncode != 0:
        return {"cfg": label(cfg), "error": (p.stderr.strip().splitlines() or ["?"])[-1], "wall_s": round(dt, 1)}
    passes, ptps = parse_profile(p.stderr)
    if not passes or ptps is None:
        return {"cfg": label(cfg), "error": "no profile output", "wall_s": round(dt, 1)}
    sums = [x["sum_us"] for x in passes]
    kern = {k: statistics.mean(x["k"].get(k, 0.0) for x in passes) for k in passes[0]["k"]}
    return {"cfg": label(cfg), "decode_sum_us": statistics.mean(sums), "decode_sum_us_passes": sums,
            "decode_span_us": statistics.mean(x["span_us"] for x in passes), "dispatches": passes[0]["dispatches"],
            "prefill_tps": ptps, "kernels_us": {k: round(v, 1) for k, v in kern.items()}, "wall_s": round(dt, 1)}


def exact_run(r, cfg, defaults, ids, gen, tag, scratch):
    base = os.path.join(scratch, f"exact_{tag}_{re.sub('[^A-Za-z0-9=,_-]', '_', label(cfg))}")
    p, dt = r.run(cfg, defaults, r.common() + ["--ids", ids, "--gen", str(gen), "--warmup", "0", "--results", "-",
                                               "--out", base + ".tok", "--dump-logits", base + ".top5"])
    if p.returncode != 0:
        return None, (p.stderr.strip().splitlines() or ["?"])[-1]
    row = json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1])
    return {"tok": open(base + ".tok").read().split(), "top5": open(base + ".top5").read().splitlines(), "row": row,
            "wall_s": round(dt, 1)}, None


def compare_exact(ref, got):
    """E1 when tokens and every top-5 (id:logit) line are identical; else where and how far they part."""
    if ref["tok"] == got["tok"] and ref["top5"] == got["top5"]:
        return {"identical": True, "steps": len(ref["top5"]), "tokens": len(ref["tok"])}
    prefix = 0
    while prefix < min(len(ref["tok"]), len(got["tok"])) and ref["tok"][prefix] == got["tok"][prefix]:
        prefix += 1
    first, maxd = None, 0.0
    for i, (a, b) in enumerate(zip(ref["top5"], got["top5"])):
        if a != b and first is None:
            first = i
        if i >= prefix + 1:
            break  # after the first token difference the contexts differ
        pa = dict(x.split(":") for x in a.split()[1:])
        pb = dict(x.split(":") for x in b.split()[1:])
        for k in set(pa) & set(pb):
            maxd = max(maxd, abs(float(pa[k]) - float(pb[k])))
    return {"identical": False, "token_prefix": prefix, "tokens": len(ref["tok"]), "first_logit_diff_step": first,
            "max_top5_logit_diff_before_divergence": round(maxd, 5)}


def kv_compare(r, cfg, defaults, ids2k, ref_dir, gen):
    p, dt = r.run(cfg, defaults, ["--kv", "16", "--ref", ref_dir, "--model", r.a.model, "--ids", ids2k,
                                  "--gen", str(gen), "--ctx", str(r.a.bench_ctx)],
                  exe_args=[sys.executable, os.path.join(HERE, "kv_compare.py"), "--exe", r.a.exe])
    if p.returncode != 0:
        return {"error": (p.stderr.strip().splitlines() or ["?"])[-1]}
    row = json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1])
    return {k: row.get(k) for k in ("tf_agree", "tf_steps", "tf_kl_mean", "tf_kl_max", "tf_top20_logprob_diff_max",
                                    "greedy_prefix")} | {"wall_s": round(dt, 1)}


def canonical(length):
    # the canonical public prompt set (tools/prompts.py build): bench.sh refuses other prompt files for result rows
    p = subprocess.run([sys.executable, os.path.join(HERE, "prompts.py"), "path", "ids", str(length)],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else os.path.join(ENGINE_DIR, ".scratch", "ids", f"ids_{length}.txt")


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=os.path.join(ENGINE_DIR, "build", "eryth"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", default=canonical(2048),
                    help="~2K-token prompt for the exactness checks (default: the canonical set's 2048, tools/prompts.py)")
    ap.add_argument("--ids-bench", default=canonical(16384),
                    help="long prompt cut to --bench-len tokens for the sweep (default: the canonical set's 16384)")
    ap.add_argument("--bench-len", type=int, default=4096)
    ap.add_argument("--ctx", default="auto", help="eryth --ctx of the A/B runs (auto: native context capped by memory)")
    ap.add_argument("--bench-ctx", type=int, default=8192, help="--ctx of the sweep and exactness runs")
    ap.add_argument("--out", help="profile path (default <engine>/tune/<chip id>.json)")
    ap.add_argument("--lock", action="append", help="queue every GPU run on this lock file shared with other GPU jobs "
                    "(a job queue's --bench when installed, else lockf -k; tools/gpu_queue.py); repeat for several, "
                    "outermost first")
    ap.add_argument("--mlx-python", help="python with mlx-vlm: enables the E2 gate (teacher-forced KL vs mlx-vlm)")
    ap.add_argument("--mlx-ref", help="existing tools/ref.py tfdir output for --ids (skips making one)")
    ap.add_argument("--passes", type=int, default=3, help="measured decode profile passes per run")
    ap.add_argument("--min-gain", type=float, default=0.005, help="smallest relative gain worth keeping")
    ap.add_argument("--ab-reps", type=int, default=3, help="A/B pairs in the confirmation")
    ap.add_argument("--exact-gen", type=int, default=64)
    ap.add_argument("--budget-min", type=float, default=20, help="stop the sweep early past this many minutes")
    ap.add_argument("--scratch", default=os.path.join(ENGINE_DIR, ".scratch", "tune"))
    ap.add_argument("--only", help="comma list of knobs to sweep (e.g. nsg,QW_MDSG,dx:256)")
    a = ap.parse_args()
    a.exe = os.path.abspath(a.exe)
    t_start = time.time()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    scratch = os.path.join(a.scratch, stamp)
    os.makedirs(scratch, exist_ok=True)
    r = Runner(a)

    # machine state for the whole tune (a result without its machine state is incomplete)
    ms = os.path.join(HERE, "machine_state.py")
    ms = ms if os.path.exists(ms) else None
    state_path = os.path.join(scratch, "state.jsonl")
    sampler = subprocess.Popen([sys.executable, ms, "sample", state_path, "--interval", "5", "--until-pid",
                                str(os.getpid()), "--label", "autotune"]) if ms else None

    chip = json.loads(subprocess.run([a.exe, "chip"], capture_output=True, text=True, check=True).stdout)
    cid = re.sub(r"[^a-z0-9]+", "-", f"{chip['name']}-{chip['gpu_cores']}c-{chip['arch']}".lower()).strip("-")
    out_path = a.out or os.path.join(ENGINE_DIR, "tune", cid + ".json")
    log(f"chip {chip['name']} ({chip['arch']}, {chip['gpu_cores']} GPU cores, macOS {chip['macos']}); profile -> {out_path}")

    # prompts
    def load_ids(p):
        return open(p).read().replace(",", " ").split()
    if not os.path.exists(a.ids) or not os.path.exists(a.ids_bench):
        sys.exit("need --ids (~2K prompt) and --ids-bench (>= --bench-len tokens): build the canonical set with "
                 "tools/prompts.py build (~20 s) or pass your own id files")
    full = load_ids(a.ids_bench)
    if len(full) < a.bench_len:
        sys.exit(f"--ids-bench has only {len(full)} tokens")
    # keep the prompt's tail from its last <|im_start|> (end of turn, assistant header, <think>) so the cut prompt
    # still asks for an answer; a bare cut can end where the model's next token is EOS (nothing to decode)
    st = max((i for i, t in enumerate(full) if t == "248045"), default=len(full) - 1)
    tail = full[st - 2 if st >= 2 else st:] if len(full) - st <= 64 else full[-6:]
    bench_ids = full[: a.bench_len - len(tail)] + tail
    ids_bench = os.path.join(scratch, f"bench_{a.bench_len}.txt")
    open(ids_bench, "w").write(" ".join(bench_ids) + "\n")

    # ---- phase 0: reference runs (also tell us the defaults this build picks on this chip)
    log("phase 0: default references")
    ref_b, err = exact_run(r, {}, None, ids_bench, a.exact_gen, "bench", scratch)
    if err:
        sys.exit(f"default run failed: {err}")
    kn = ref_b["row"].get("knobs")
    if not kn:
        sys.exit("this eryth prints no 'knobs' in its result row: rebuild with the tune support")
    if len(ref_b["tok"]) < a.exact_gen:
        sys.exit(f"the bench prompt decodes only {len(ref_b['tok'])} tokens before EOS: use another --ids-bench")
    defaults = {k: kn[k] for k in ("nsg", "gusg", "mdsg", "hsplit", "dx", "ks", "cmax", "qbk", "nbk")}
    nax = bool(ref_b["row"].get("nax"))
    ref_2k, err = exact_run(r, {}, defaults, a.ids, 128, "2k", scratch)
    if err:
        sys.exit(f"default 2K run failed: {err}")
    log(f"defaults {defaults}, nax {nax}; decode {ref_b['row']['decode_tps']:.1f} tok/s at {a.bench_len}")

    # mlx-vlm teacher-forced reference for the E2 gate
    mlx_ref = a.mlx_ref
    if not mlx_ref and a.mlx_python:
        mlx_ref = os.path.join(scratch, "mlxref_2k")
        log("making the mlx-vlm reference (tools/ref.py tfdir, 32 steps)")
        p, _ = r.run({}, None, ["tfdir", "--model", a.model, "--ids", a.ids, "--gen", "32", "--out", mlx_ref],
                     exe_args=[a.mlx_python, os.path.join(HERE, "ref.py")])
        if p.returncode != 0:
            log(f"mlx-vlm reference failed ({(p.stderr.strip().splitlines() or ['?'])[-1]}): E2 knobs will be rejected")
            mlx_ref = None
    e2_default = kv_compare(r, {}, defaults, a.ids, mlx_ref, 32) if mlx_ref else None
    if e2_default and "error" in e2_default:
        log(f"default kv_compare failed: {e2_default['error']}: E2 knobs will be rejected")
        e2_default = None

    # ---- phase 1: prune with per-kernel microbenchmarks
    space = knob_space(defaults, nax)
    if a.only:
        keep = set(a.only.split(","))
        space = [c for c in space if c[0] in keep]
    log(f"phase 1: {len(space)} one-at-a-time candidates (full product {full_space_size(nax):,}), "
        f"{a.passes} profile passes each at depth {a.bench_len}")
    base_runs, cand = [], []
    budget_s = a.budget_min * 60
    for i, (k, v, metric, what) in enumerate(space):
        if i % 5 == 0:
            m = microbench(r, {}, defaults, ids_bench, a.passes)
            if "error" in m:
                sys.exit(f"default microbench failed: {m['error']}")
            base_runs.append(m)
            log(f"  default: decode sum {m['decode_sum_us']:.0f} us, prefill {m['prefill_tps']:.1f} tok/s")
        if time.time() - t_start > budget_s * 0.7:
            log(f"  budget: skipping the remaining {len(space) - i} candidates")
            break
        m = microbench(r, {k: v}, defaults, ids_bench, a.passes)
        m.update({"knob": k, "value": v, "metric": metric, "touches": what})
        cand.append(m)
        if "error" in m:
            log(f"  {k}={v}: error {m['error']}")
        else:
            log(f"  {k}={v}: decode sum {m['decode_sum_us']:.0f} us, prefill {m['prefill_tps']:.1f} tok/s")
    base_runs.append(microbench(r, {}, defaults, ids_bench, a.passes))

    def floor(xs):
        mu, sd = mean_sd(xs)
        return mu, sd, max(a.min_gain, 3 * sd / mu if mu else 0)
    d_mu, d_sd, d_thr = floor([b["decode_sum_us"] for b in base_runs if "error" not in b])
    p_mu, p_sd, p_thr = floor([b["prefill_tps"] for b in base_runs if "error" not in b])
    log(f"noise: decode sum {d_mu:.0f} +- {d_sd:.1f} us (keep >= {100 * d_thr:.2f}%), "
        f"prefill {p_mu:.1f} +- {p_sd:.2f} tok/s (keep >= {100 * p_thr:.2f}%)")

    def gains(m):
        return (d_mu - m["decode_sum_us"]) / d_mu, (m["prefill_tps"] - p_mu) / p_mu
    survivors = []
    for m in cand:
        if "error" in m:
            m["verdict"] = "error"
            continue
        gd, gp = gains(m)
        m["decode_gain"], m["prefill_gain"] = round(gd, 4), round(gp, 4)
        prim, other, pt, ot = (gd, gp, d_thr, p_thr) if m["metric"] == "decode" else (gp, gd, p_thr, d_thr)
        if prim >= pt and other > -ot:
            m["verdict"] = "faster"
            survivors.append(m)
        else:
            m["verdict"] = "slower" if prim <= -pt else ("regresses other metric" if prim >= pt else "within noise")
    log(f"survivors: {[(m['knob'], m['value'], m['decode_gain'], m['prefill_gain']) for m in survivors] or 'none'}")

    # ---- phase 2: exactness of each survivor (E1, else the E2 gate)
    def exactness(cfg, prompts):
        ev = {}
        for tag, ids, gen, ref in prompts:
            got, err = exact_run(r, cfg, defaults, ids, gen, tag, scratch)
            if err:
                return "error", {"error": err}
            ev[tag] = compare_exact(ref, got)
        if all(x["identical"] for x in ev.values()):
            return "E1", ev
        if not e2_default:
            return "rejected", ev | {"why": "summation order changed and no mlx-vlm reference to gate it (--mlx-python)"}
        kc = kv_compare(r, cfg, defaults, a.ids, mlx_ref, 32)
        ev["vs_mlx_vlm"] = kc
        ev["default_vs_mlx_vlm"] = e2_default
        if "error" in kc:
            return "rejected", ev
        ok = kc["tf_agree"] >= e2_default["tf_agree"] - 1 and kc["tf_kl_mean"] <= e2_default["tf_kl_mean"] + 0.004
        return ("E2" if ok else "rejected"), ev
    log("phase 2: exactness of the survivors")
    exact_ok = []
    for m in survivors:
        cls, ev = exactness({m["knob"]: m["value"]}, [("bench", ids_bench, a.exact_gen, ref_b)])
        m["exactness"], m["exactness_evidence"] = cls, ev
        log(f"  {m['knob']}={m['value']}: {cls}")
        if cls in ("E1", "E2"):
            exact_ok.append(m)

    # ---- phase 3: greedy combination
    log("phase 3: combination")
    exact_ok.sort(key=lambda m: -max(m["decode_gain"], m["prefill_gain"]))
    combo, cur = {}, {"decode_sum_us": d_mu, "prefill_tps": p_mu}
    steps = []
    for m in exact_ok:
        if m["knob"] in combo:
            continue
        if not combo:
            combo[m["knob"]] = m["value"]
            cur = m
            steps.append({"cfg": label(combo), "kept": True, "decode_sum_us": m["decode_sum_us"], "prefill_tps": m["prefill_tps"]})
            continue
        trial = dict(combo)
        trial[m["knob"]] = m["value"]
        t = microbench(r, trial, defaults, ids_bench, a.passes)
        if "error" in t:
            steps.append({"cfg": label(trial), "kept": False, "error": t["error"]})
            continue
        gd = (cur["decode_sum_us"] - t["decode_sum_us"]) / d_mu
        gp = (t["prefill_tps"] - cur["prefill_tps"]) / p_mu
        prim, other, pt, ot = (gd, gp, d_thr, p_thr) if m["metric"] == "decode" else (gp, gd, p_thr, d_thr)
        kept = prim >= pt * 0.5 and other > -ot  # half the floor: the knob was already shown faster alone
        steps.append({"cfg": label(trial), "kept": kept, "decode_sum_us": t["decode_sum_us"], "prefill_tps": t["prefill_tps"]})
        log(f"  {label(trial)}: decode sum {t['decode_sum_us']:.0f} us, prefill {t['prefill_tps']:.1f} -> {'keep' if kept else 'drop'}")
        if kept:
            combo, cur = trial, t
    combo_cls, combo_ev = "E1", {}
    while combo:
        combo_cls, combo_ev = exactness(combo, [("bench", ids_bench, a.exact_gen, ref_b), ("2k", a.ids, 128, ref_2k)])
        log(f"  combination {label(combo)}: {combo_cls}")
        if combo_cls in ("E1", "E2"):
            break
        combo.popitem()  # drop the last-added knob and re-check

    # ---- phase 4: interleaved end-to-end A/B
    ab = None
    final = {}
    verdict = "no candidate beat the defaults beyond noise in the per-kernel sweep"
    if combo:
        log(f"phase 4: interleaved A/B, {a.ab_reps} pairs, default vs {label(combo)}")
        rows = {"default": [], "tuned": []}
        for i in range(a.ab_reps):
            for name, cfg in (("default", {}), ("tuned", combo)) if i % 2 == 0 else (("tuned", combo), ("default", {})):
                p, _ = r.run(cfg, defaults, r.common(True) + ["--ids", ids_bench, "--gen", "128", "--results", "-"])
                if p.returncode != 0:
                    sys.exit(f"A/B run failed: {(p.stderr.strip().splitlines() or ['?'])[-1]}")
                rows[name].append(json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1]))
        ab = {}
        sig = {}
        for met in ("decode_tps_after_warmup", "prefill_tps", "gpu_ms_per_token"):
            da, ta = [x[met] for x in rows["default"]], [x[met] for x in rows["tuned"]]
            (dm, ds), (tm, ts) = mean_sd(da), mean_sd(ta)
            se = math.sqrt(ds ** 2 / len(da) + ts ** 2 / len(ta))
            g = (tm - dm) / dm if dm else 0.0
            if met == "gpu_ms_per_token":
                g = -g
            s = "gain" if abs(tm - dm) > 2 * se and g > 0 else ("loss" if abs(tm - dm) > 2 * se else "within noise")
            ab[met] = {"default": da, "tuned": ta, "default_mean": round(dm, 3), "default_sd": round(ds, 3),
                       "tuned_mean": round(tm, 3), "tuned_sd": round(ts, 3), "gain": round(g, 4), "verdict": s}
            sig[met] = s
            log(f"  {met}: default {dm:.2f} +- {ds:.2f}, tuned {tm:.2f} +- {ts:.2f} ({100 * g:+.2f}%, {s})")
        if "loss" not in (sig["decode_tps_after_warmup"], sig["prefill_tps"]) and \
                "gain" in (sig["decode_tps_after_warmup"], sig["prefill_tps"]):
            final = combo
            verdict = "tuned knobs confirmed end to end"
        else:
            verdict = "per-kernel gains did not survive the end-to-end A/B (within noise or a regression): defaults kept"

    env, nsg = env_of(final, defaults)
    wall = time.time() - t_start
    if sampler:
        sampler.terminate()
        sampler.wait()
    state_summary = host = None
    if ms and os.path.exists(state_path):
        p = subprocess.run([sys.executable, ms, "summary", state_path, "--ignore",
                            r"eryth|autotune|machine_state|kv_compare|ref\.py|lockf"], capture_output=True, text=True)
        try:
            state_summary = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            state_summary = {"error": p.stderr.strip()[-300:]}
        host = json.loads(open(state_path).readline())
    prof = {
        "schema": "eryth-tune/1", "id": cid, "chip": chip, "env": env, **({"nsg": nsg} if nsg else {}),
        "verdict": verdict, "exactness": combo_cls if final else "E1 (defaults)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": "tools/autotune.py", "wall_s": round(wall, 1),
        "engine_runs": r.runs, "queue_modes": r.queue_modes, "machine": host, "machine_state": state_summary,
        "settings": {"model": a.model, "ctx_ab": a.ctx, "ctx_sweep": a.bench_ctx, "bench_prompt_tokens": a.bench_len, "exact_prompt": os.path.basename(a.ids),
                     "profile_passes": a.passes, "min_gain": a.min_gain, "ab_pairs": a.ab_reps, "defaults": defaults, "nax": nax},
        "noise": {"decode_sum_us_mean": round(d_mu, 1), "decode_sum_us_sd": round(d_sd, 2), "decode_keep_threshold": round(d_thr, 4),
                  "prefill_tps_mean": round(p_mu, 2), "prefill_tps_sd": round(p_sd, 3), "prefill_keep_threshold": round(p_thr, 4),
                  "default_runs": base_runs},
        "search": {"full_space": full_space_size(nax), "swept": len(cand), "candidates": cand, "combination_steps": steps,
                   "combination": label(combo), "combination_exactness": combo_ev},
        "e2_default_vs_mlx_vlm": e2_default, "ab": ab,
        "reference": {"bench_decode_tps": ref_b["row"]["decode_tps"], "2k_decode_tps": ref_2k["row"]["decode_tps"]},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(prof, open(out_path, "w"), indent=1)
    shutil.copy(out_path, os.path.join(scratch, "profile.json"))
    log(f"done in {wall / 60:.1f} min ({r.runs} engine runs): {verdict}; env {env or '{}'}{f', nsg {nsg}' if nsg else ''} -> {out_path}")
    print(json.dumps({"kind": "autotune", "id": cid, "verdict": verdict, "env": env, "nsg": nsg or None,
                      "wall_s": round(wall, 1), "profile": out_path, "ab": {k: {x: v[x] for x in ("default_mean", "tuned_mean", "gain", "verdict")}
                                                                         for k, v in (ab or {}).items()}}))


if __name__ == "__main__":
    main()
