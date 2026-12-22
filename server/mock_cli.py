"""The eryth command line as `eryth report` uses it, faked: no GPU, no weights. mock_engine.py hands it every
command that is not `serve`.

  presets --json [--model DIR]     what the engine prints, with the model dir in a `why` text (the report scrubs it)
  drafters --model DIR --list      mtp: <a *mtp*.safetensors one level down in DIR, or in $ERYTH_CACHE or one level
                                   down> / dflash: <such a dir whose config.json has dflash_config>, or none
  --model DIR --ids FILE --gen N [--exact-plain | --mtp K | --dflash DIR [--draft auto]] --out FILE
                                   N token ids (one per line) from the prompt's hash, the result row on stdout (with
                                   this machine's host name, which the report must leave out) and stderr lines that
                                   name the model dir

A model dir whose config.json says muse_glimmer gets Muse Glimmer's command line instead (src/glimmer_cli.mm,
drafters.mm): `drafters --list` prints only "dflash: <DIR-assistant, or $ERYTH_CACHE/glimmer/dflash2, when its
config.json names DFlash2DraftModel>", `presets` exits 1 (Glimmer has no presets: the report must not ask), and a
generation takes only --dflash DIR, --pld N and --fast-verify N (any other flag exits 1, as the real one does) and
writes Glimmer's row: model_type, draft, rounds when drafting, knobs.fast_verify.

Environment:
  MOCK_LOG=FILE         append each generation's mode, one per line (the tests read the order)
  MOCK_DIFF_MODE=MODE   this mode's tokens differ from --exact-plain's at index 5
  MOCK_BAD_ROW=MODE     this mode's row has decode_tps as a string (the report must refuse the row)
  MOCK_FAIL_MODE=MODE   this mode exits 1 with an error that names the model dir
  MOCK_FAIL_ONCE=MODE   this mode's first run (its warm-up) exits 1
  MOCK_FAIL_PATHS=MODE  this mode exits 1, its last two stderr lines naming every path it knows (the model dir, the
                        DFlash config, the MTP head, $ERYTH_CACHE, the --ids file, $TMPDIR, $HOME, the
                        MOCK_OTHER_PATH file) and the host name; the MOCK_OTHER_PATH file also as macOS error text
                        names it (curly quotes, a file:// URL, NSFilePath), and ~ and ~user paths
  MOCK_DRAFTERS_FAIL=FILE  while FILE exists, `drafters --list` exits 1 with an error that names the model dir
  MOCK_NAX=1            Muse Glimmer: the GPU has tensor ops, so drafted rows verify as tensor-op tiles
                        (knobs.fast_verify 6) unless --fast-verify 0
  MOCK_LEAK_FORMS=MODE  this mode exits 1, its last two stderr lines holding every form of path the report must hide
                        (each names MOCK_SECRET), the user's and the machine's names (host, ComputerName,
                        LocalHostName), then KEEP, which the report must leave as it is
"""
import hashlib
import json
import os
import pwd
import socket
import subprocess
import sys

PRESETS = ("balanced", "fastest", "exact", "max-context")
# text with a slash or a tilde that names no path
KEEP = ("keep: tok/s 1/2 ~2/3 ~1/2 ~10/s (~3/4) draft/verify accepted/drafted v0.1/0.2 eryth/0.4.1 application/json "
        "mlx-community/Qwen4 https://huggingface.co/mlx-community https://github.com/druse-ai/eryth "
        "url=https://github.com/druse-ai/eryth")


def scutil(key):
    r = subprocess.run(["scutil", "--get", key], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unset"


def leak_forms(model):
    """the two stderr lines of MOCK_LEAK_FORMS"""
    w, env = os.environ.get("MOCK_SECRET", "secret"), os.environ.get
    paths = (f"x/tmp/{w}/y 2/tmp/{w} dir/opt/{w}/x %2FUsers%2F{w} \\u002fUsers\\u002f{w} Users/{w}/x ../../{w}/models/x "
             f"./{w}/x ~{w} {env('TMPDIR')}/x/Users/{w} {model}/../../../../Users/{w}/x {env('HOME')}/work/{w}/secret.txt "
             f"http://{w}-nas.local:8080/models smb://{w}/x then afp://{w}/y and vnc://{w}/z end "
             f"https://github.com/x,/Volumes/{w}/AcmeCorp (https://github.com/x)/Volumes/{w} "
             f"https://huggingface.co/A/p?dir=/Volumes/{w} {w}@nas.local:/v/m {w}-nas.local:8080/m {w}/1.2 "
             f"{w}.project/1.0 %252FUsers%252F{w} &#47;Users&#47;{w} \u2215Users\u2215{w} ~_{w} ~.{w} "
             f"/Volumes/B/O'{w}-contract.pdf {env('HOME')}/Kim\u2019s-{w}.pdf /Volumes/X/client\xab{w}\xbb "
             f"/Volumes/X/a`{w}`.pdf "
             f"&#047;Users&#047;{w} &#x002F;{w} %u002FUsers%u002F{w} =2FUsers=2F{w} {w}\u29f5x {w}\u2216x {w}\ufe68x "
             f"{w},Inc/contracts/x.pdf Client({w})/x bob@{w}.local host={w}-nas.local")
    names = (f"on {socket.gethostname()} ({scutil('ComputerName')}, {scutil('LocalHostName')}) as "
             f"{pwd.getpwuid(os.getuid()).pw_name};")
    return paths, f"{names} {KEEP}"


def is_glimmer(model):
    try:
        with open(os.path.join(model, "config.json")) as f:
            return json.load(f).get("model_type") == "muse_glimmer"
    except (OSError, ValueError, AttributeError):
        return False


def glimmer_found(model):
    """Muse Glimmer's drafter: beside the model as <model>-assistant, or in the drafter cache"""
    cands = [model.rstrip("/") + "-assistant"]
    if os.environ.get("ERYTH_CACHE"):
        cands.append(os.path.join(os.environ["ERYTH_CACHE"], "glimmer", "dflash2"))
    for d in cands:
        try:
            with open(os.path.join(d, "config.json")) as f:
                if json.load(f).get("architectures") == ["DFlash2DraftModel"]:
                    return d
        except (OSError, ValueError):
            pass
    return "none"


GLIMMER_FLAGS = ("--model", "--ids", "--gen", "--out", "--dflash", "--pld", "--fast-verify")


def glimmer_mode(args):
    """the mode of a Muse Glimmer command line; a flag its CLI does not take exits 1"""
    for a in args[::2]:
        if a not in GLIMMER_FLAGS:
            sys.exit(f"eryth: unknown arg {a} (Muse Glimmer CLI: --model DIR --ids FILE [--gen N] ...)")
    if "--dflash" not in args:
        return "plain"
    for f in ("--pld", "--fast-verify"):
        if f in args:
            return f"--dflash {f} {args[args.index(f) + 1]}"
    return "--dflash"


def found(model):
    mtp = dflash = "none"
    cache = os.environ.get("ERYTH_CACHE")
    dirs = [os.path.join(model, d) for d in sorted(os.listdir(model))]
    if cache and os.path.isdir(cache):
        dirs += [cache] + [os.path.join(cache, d) for d in sorted(os.listdir(cache))]
    for p in dirs:
        if not os.path.isdir(p):
            continue
        if dflash == "none" and os.path.isfile(os.path.join(p, "config.json")):
            with open(os.path.join(p, "config.json")) as f:
                if "dflash_config" in json.load(f):
                    dflash = p
        for f in sorted(os.listdir(p)):
            if mtp == "none" and "mtp" in f and f.endswith(".safetensors"):
                mtp = os.path.join(p, f)
    return mtp, dflash


def preset(name, model, mtp):
    draft = "none" if name == "exact" or mtp == "none" else "mtp"
    return {"kv_bits": 8 if name == "max-context" else 16, "ctx": 262144, "ctx_auto": True, "draft": draft,
            "draft_max": 1 if draft == "mtp" else 0, "draft_sampled_mtp": 1, "mtp_weights": None if mtp == "none"
            else os.path.basename(mtp), "dflash": None, "rsplit": 1, "puniq": 1, "fast_exact": name != "exact",
            "exact": name != "max-context", "fits": True, "overrides": [],
            "why": {"draft": f"MTP head found in {model}", "kv": "16-bit KV", "ctx": "capped by memory",
                    "kernels": "engine defaults"}}


def mode_of(args):
    if "--exact-plain" in args:
        return "--exact-plain"
    if "--mtp" in args:
        return "--mtp " + args[args.index("--mtp") + 1]
    if "--draft" in args:
        return "--draft auto"
    if "--dflash" in args:
        return "--dflash"
    return "default"


def generate(args):
    val = lambda k: args[args.index(k) + 1]
    glimmer = is_glimmer(val("--model"))
    model, n, mode = val("--model"), int(val("--gen")), glimmer_mode(args) if glimmer else mode_of(args)
    if os.environ.get("MOCK_LOG"):
        with open(os.environ["MOCK_LOG"], "a") as f:
            f.write(mode + "\n")
    print(f"[eryth] model {model}", file=sys.stderr)
    if os.environ.get("MOCK_FAIL_MODE") == mode:
        print(f"eryth: cannot open {model}/model.safetensors", file=sys.stderr)
        sys.exit(1)
    if os.environ.get("MOCK_FAIL_ONCE") == mode and os.environ.get("MOCK_LOG"):
        with open(os.environ["MOCK_LOG"]) as f:
            if f.read().split("\n").count(mode) == 1:
                print("eryth: warm-up failed", file=sys.stderr)
                sys.exit(1)
    if os.environ.get("MOCK_FAIL_PATHS") == mode:
        env = os.environ.get
        df = val("--dflash") if "--dflash" in args else found(model)[1]
        other = env("MOCK_OTHER_PATH")
        print(f"eryth: dflash: malformed {df}/config.json (model {model}/config.json, head {found(model)[0]}, "
              f"cache {env('ERYTH_CACHE')}/x.json)", file=sys.stderr)
        print(f"eryth: on {socket.gethostname()}: ids {val('--ids')}, temp {env('TMPDIR')}/eryth-x.txt, "
              f"log {env('HOME')}/.eryth.log, see {other}; "
              f"The file \u201c{other}\u201d couldn\u2019t be opened. "
              f"UserInfo={{NSFilePath={other}, NSURL=file://{os.path.dirname(other)}/}}"
              f" prefs ~/.{os.path.basename(os.path.dirname(os.path.dirname(other)))}rc ~{env('USER')}/Library/x",
              file=sys.stderr)
        sys.exit(1)
    if os.environ.get("MOCK_LEAK_FORMS") == mode:
        print("\n".join(leak_forms(model)), file=sys.stderr)
        sys.exit(1)
    with open(val("--ids"), "rb") as f:
        seed = hashlib.sha256(f.read()).digest()
    toks = [(seed[i % 32] * 251 + i) % 151000 for i in range(n)]
    if os.environ.get("MOCK_DIFF_MODE") == mode:
        toks[5] += 1
    with open(val("--out"), "w") as f:
        f.write("".join(f"{t}\n" for t in toks))
    drafting = mode not in ("--exact-plain", "plain")
    if glimmer:
        fast = drafting and os.environ.get("MOCK_NAX") == "1" and "--fast-verify 0" not in mode
        row = {"kind": "eryth", "model_type": "muse_glimmer", "machine": socket.gethostname(), "gen": n - 1,
               "prefill_tps": 989.0 + len(mode), "decode_tps": 37.0 + (60 if drafting else 0),
               "draft": "dflash" if drafting else "none", "cmax": 64,
               "knobs": {"mvnsg": 2, "fast_verify": 6 if fast else 0, "spin": ""}}
        if drafting:
            row.update(rounds=25, tokens_per_round=(n - 1) / 25, accept_at=[0.9, 0.8])
        if os.environ.get("MOCK_BAD_ROW") == mode:
            row["knobs"]["fast_verify"] = "on"
        print(json.dumps(row))
        return
    row = {"kind": "eryth", "machine": socket.gethostname(), "ids": os.path.basename(val("--ids")), "gen": n - 1,
           "prefill_tps": 1500.0 + len(mode), "decode_tps": 160.0 + (20 if drafting else 0),
           "drafted": 100 if drafting else 0, "accepted": 80 if drafting else 0,
           "preset": "exact" if mode == "--exact-plain" else "balanced",
           "settings": {"draft": "mtp" if drafting else "none", "exact": True, "kv_bits": 16}}
    if drafting:
        row.update(rounds=50, tokens_per_round=(n - 1) / 50)
    if os.environ.get("MOCK_BAD_ROW") == mode:
        row["decode_tps"] = "fast"
    print(json.dumps(row))


def main(args):
    if args[:1] == ["presets"]:
        model = args[args.index("--model") + 1] if "--model" in args else ""
        if model and is_glimmer(model):
            sys.exit("mock_cli: presets asked for a Muse Glimmer model")
        mtp = found(model)[0] if model else "none"
        print(json.dumps({"chip": "Apple M4 Max", "gpu_cores": 40, "gpu_arch": "applegpu_g16s", "ram_bytes": 51539607552,
                          "gpu_working_set_bytes": 40e9, "default": "balanced", "models": [{
                              "model": os.path.basename(model), "bits": 4, "mtp_found": mtp != "none",
                              "dflash_found": found(model)[1] != "none" if model else False,
                              "presets": {p: preset(p, model, mtp) for p in PRESETS}}]}))
    elif args[:1] == ["drafters"] and "--list" in args:
        model = args[args.index("--model") + 1]
        if os.path.exists(os.environ.get("MOCK_DRAFTERS_FAIL") or "/nonexistent"):
            sys.exit(f"eryth: drafters: cannot read {model}/config.json")
        if is_glimmer(model):
            print(f"dflash: {glimmer_found(model)}")
        else:
            mtp, dflash = found(model)
            print(f"mtp: {mtp}\ndflash: {dflash}")
    elif "--ids" in args:
        generate(args)
    else:
        sys.exit(f"mock_cli: unsupported command {args}")
