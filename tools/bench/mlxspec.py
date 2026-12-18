#!/usr/bin/env python3
"""mlx-vlm greedy generation with a speculative drafter, timed like eryth tools/ref.py gen (same warm-up, same
prefill / decode definitions), as one JSON row on stdout for tools/bench.sh.

  mlxspec.py --model M --ids ids.txt --draft D --kind dflash|mtp [--block N] --gen 128 --out tok.txt --tag T
  mlxspec.py ... --draft none      plain generate_step (the same script's own no-draft reference)

mlx-vlm README "Speculative Decoding": --draft-model / --draft-kind dflash|eagle3|mtp / --draft-block-size; the drafter
is loaded with mlx_vlm.speculative.drafters.load_drafter and checked with validate_drafter_compatibility, as
mlx_vlm.generate does.  For mtp, D may be a directory holding a config.json and mtp.* tensors (see make_mtp_dir).
"""
import argparse
import json
import os
import sys
import time

import mlx.core as mx


def make_mtp_dir(target, mtp_file, out):
    """Drafter source for mlx-vlm's qwen4 MTP splitter: the target's config.json plus a safetensors with mtp.* keys."""
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(target, "config.json")))
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    dst = os.path.join(out, "model.safetensors")
    if os.path.lexists(dst) and os.path.realpath(dst) != os.path.realpath(mtp_file):
        os.remove(dst)  # never reuse a link to a different MTP file
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(mtp_file), dst)
    assert os.path.realpath(dst) == os.path.realpath(mtp_file)
    return out


def main():
    # Per-kind overrides in MLXSPEC_CONF (default: this script's directory), read on every row, so a running driver
    # picks them up:
    #   mlxspec.skip-<kind>  : rows of that drafter kind are skipped (exit 3, no row, no model load), reason in the file
    #   mlxspec.mtpdir       : path of mlx-vlm's own MTP drafter (mlxvlm_mtp_split.py); used instead of --mtp-file,
    #                          and without it the mtp rows are skipped (the --mtp-file layout does not load).
    #                          MLXSPEC_MTPDIR=<dir> does the same without a file.
    # 2026-12-17: the smoke rows showed mlx-vlm 0.8.5 refuses the causal RadixArk DFlash2 drafter, and cannot load the
    # eryth MTP file (hyper-connection weights merged into one matrix).
    here = os.environ.get("MLXSPEC_CONF") or os.path.dirname(os.path.abspath(__file__))
    kind_arg = sys.argv[sys.argv.index("--kind") + 1] if "--kind" in sys.argv else None
    skip = os.path.join(here, f"mlxspec.skip-{kind_arg}")
    mtpdir_file = os.path.join(here, "mlxspec.mtpdir")
    if kind_arg and os.path.exists(skip):
        sys.stderr.write("mlxspec skipped: " + open(skip).read())
        sys.exit(3)
    mtpdir = os.environ.get("MLXSPEC_MTPDIR") or (open(mtpdir_file).read().strip() if os.path.exists(mtpdir_file)
                                                  else None)
    if kind_arg == "mtp" and not mtpdir:
        sys.stderr.write("mlxspec skipped: no mlx-vlm MTP drafter yet (mlxspec.mtpdir missing)\n")
        sys.exit(3)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--draft", required=True, help="drafter dir / HF id, or 'none'")
    ap.add_argument("--kind", default=None)
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--mtp-file", help="with --kind mtp: build the drafter dir from this mtp.* safetensors")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    from mlx_vlm import load as vlm_load
    from mlx_vlm.generate.ar import generate_step
    import mlx_vlm
    t = time.perf_counter()
    model, _ = vlm_load(a.model)
    load_s = time.perf_counter() - t
    draft, kind, note = None, None, None
    t = time.perf_counter()
    if a.draft != "none":
        from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
        src = a.draft
        if a.kind == "mtp":
            src = mtpdir  # mlx-vlm's own drafter; --draft / --mtp-file are not used
            a.draft, a.mtp_file = src, None
        draft, kind = load_drafter(src, kind=a.kind)
        validate_drafter_compatibility(model, draft, kind)  # raises on a mismatch: the row fails instead of falling back
    draft_load_s = time.perf_counter() - t
    kw = {}
    if draft is not None:
        kw = {"draft_model": draft, "draft_kind": kind}
        if a.block:
            kw["draft_block_size"] = a.block
    ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    if a.warmup:
        for i, _ in enumerate(generate_step(mx.array([ids[:a.warmup]]), model, None, None, max_tokens=8,
                                            temperature=0.0, **kw)):
            if i >= 7:
                break
        # no mx.clear_cache() here: it emptied MLX's buffer cache right before the timer, so the timed prefill
        # paid for fresh allocations that the warm-up had just made (about 0.5 % slower prefill, M4 Pro 2K)
    # acceptance counters cover the timed run only (the drafters append one entry per round to these lists)
    for attr in ("accept_lens", "draft_lens"):
        if draft is not None and isinstance(getattr(draft, attr, None), list):
            setattr(draft, attr, [])
    inp = mx.array([ids])  # built before the timer, as tools/ref.py does
    out, tt = [], []
    t0 = time.perf_counter()
    t1 = None
    for i, (tok, _) in enumerate(generate_step(inp, model, None, None, max_tokens=a.gen, temperature=0.0,
                                               **kw)):
        if i == 0:
            t1 = time.perf_counter()
        tt.append(time.perf_counter())
        out.append(int(tok))
        if len(out) >= a.gen:
            break
    t2 = time.perf_counter()
    open(a.out, "w").write("\n".join(map(str, out)) + "\n")
    n = len(out) - 1
    stats = {}
    if draft is not None:
        al, dl = getattr(draft, "accept_lens", None), getattr(draft, "draft_lens", None)
        if isinstance(al, list) and al:
            stats.update(rounds=len(al), accepted_tokens=int(sum(al)), mean_accepted_per_round=round(sum(al) / len(al), 3))
        if isinstance(dl, list) and dl:
            stats.update(drafted_tokens=int(sum(dl)), acceptance_rate=round(sum(al or []) / max(sum(dl), 1), 4))
        cfg = getattr(draft, "config", None)
        for k in ("block_size", "runtime_block_size"):
            v = getattr(cfg, k, None) if cfg is not None else None
            if isinstance(v, int):
                stats["config_" + k] = v
        if not al:
            note = "drafter recorded no rounds in the timed run (accept_lens empty): draft use not shown"
    src = None
    if draft is not None:
        src = a.draft if not a.mtp_file else os.path.realpath(os.path.join(a.draft, "model.safetensors"))
    row = {"kind": "mlx-vlm-spec" if draft is not None else "mlx-vlm-nospec", "tag": a.tag, "label": a.label,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mlx_vlm_version": getattr(mlx_vlm, "__version__", "?"),
           "mlx_version": mx.__version__, "draft": a.draft, "draft_kind": kind, "draft_block_size": a.block,
           "mtp_file": a.mtp_file, "draft_source_resolved": src and os.path.realpath(src),
           "draft_made_by": (json.load(open(os.path.join(src, "MADE_BY.json")))
                             if src and os.path.exists(os.path.join(str(src), "MADE_BY.json")) else None),
           "path": "python-generate_step", "prefill_clock": "Python perf_counter wall (array built before t0; ends at the first yielded token)",
           "decode_clock": "Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first))",
           "draft_load_s": round(draft_load_s, 2), "ids": os.path.basename(a.ids), "prompt": len(ids), "gen": n, "warmup": a.warmup,
           "load_s": round(load_s, 2), "prefill_s": round(t1 - t0, 4), "prefill_tps": round(len(ids) / (t1 - t0), 2),
           "decode_s": round(t2 - t1, 4), "decode_tps": round(n / (t2 - t1), 3),
           "ms_per_token": round(1e3 * (t2 - t1) / max(n, 1), 3), "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
           "tokens_file": a.out, "draft_stats": stats, "note": note}
    print(json.dumps(row))


if __name__ == "__main__":
    main()
