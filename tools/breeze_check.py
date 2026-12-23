#!/usr/bin/env python3
"""Exactness, server, and interleaved benchmark suite for Breeze TTS 2 in eryth vs mlx-audio.

  python3 tools/breeze_check.py exact --model DIR --eryth build/eryth --ref-audio WAV --ref-text TXT
  python3 tools/breeze_check.py bench --model DIR --eryth build/eryth --ref-audio WAV --ref-text TXT --repeats 3
  python3 tools/breeze_check.py server --model DIR --eryth build/eryth --voices-dir DIR --voice Diana
  python3 tools/breeze_check.py clients --model DIR --eryth build/eryth --voices-dir DIR --voice Diana

Run with a Python environment that has mlx-audio and numpy installed for `exact` and `bench` (`server` and `clients` use stdlib).
"""
import argparse
import hashlib
import json
import math
import os
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave


DEFAULT_TEXT = (
    "The kettle is on, and I found the notes you left about the garden. "
    "Shall we go through them after lunch?"
)
DEFAULT_INSTRUCT = "Speak warmly and clearly, at an easy pace."


def kl_and_agree(ref_logits, got_logits):
    """Mean/max KL(softmax(ref) || softmax(got)) and top-1 argmax agreement over [N, V]."""
    import numpy as np

    r = ref_logits.astype(np.float64)
    g = got_logits.astype(np.float64)
    rm = r - r.max(axis=-1, keepdims=True)
    gm = g - g.max(axis=-1, keepdims=True)
    pr = np.exp(rm)
    pr /= pr.sum(axis=-1, keepdims=True)
    log_pr = rm - np.log(np.exp(rm).sum(axis=-1, keepdims=True))
    log_pg = gm - np.log(np.exp(gm).sum(axis=-1, keepdims=True))
    kl = np.sum(pr * (log_pr - log_pg), axis=-1)
    agree = int(np.sum(np.argmax(r, axis=-1) == np.argmax(g, axis=-1)))
    return {
        "agree": agree,
        "total": int(r.shape[0]),
        "kl_mean": round(float(np.mean(kl)), 5),
        "kl_max": round(float(np.max(kl)), 5),
        "max_abs": round(float(np.max(np.abs(r - g))), 4),
    }


def read_wav_f32(path):
    import numpy as np

    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0, w.getframerate()


def write_ids(path, ids):
    with open(path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(int(x)) for x in ids))


def run_cmd(cmd, env=None):
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r


def cmd_exact(a):
    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.utils import load_model

    model = load_model(a.model)
    results = {}

    with tempfile.TemporaryDirectory(prefix="eryth_breeze_exact_") as td:
        cond_str = f"[S0]<ins_bos>{a.instruct}<ins_eos>{a.text}"
        uncond_str = f"[S0]{a.text}"
        ref_str = f"[S0]{a.ref_text}" if a.ref_text else ""

        cond_ids = model._text_ids(cond_str).tolist()
        uncond_ids = model._text_ids(uncond_str).tolist()
        ref_ids = model._text_ids(ref_str).tolist() if ref_str else []

        f_cond = os.path.join(td, "cond.ids")
        f_uncond = os.path.join(td, "uncond.ids")
        f_ref = os.path.join(td, "ref.ids")
        write_ids(f_cond, cond_ids)
        write_ids(f_uncond, uncond_ids)
        if ref_ids:
            write_ids(f_ref, ref_ids)

        # 1. Text encoder exactness
        ref_te = model.text_encoder_proj(model.text_encoder(mx.array(cond_ids)[None, :]))[0].astype(mx.float32)
        mx.eval(ref_te)
        ref_te_np = np.asarray(ref_te, dtype=np.float32)
        f_te = os.path.join(td, "te.bin")
        run_cmd([a.eryth, "--model", a.model, "--cond-ids", f_cond, "--dump-text-emb", f_te])
        got_te_np = np.fromfile(f_te, dtype=np.float32).reshape(ref_te_np.shape)
        rel_l2 = float(np.linalg.norm(got_te_np - ref_te_np) / max(np.linalg.norm(ref_te_np), 1e-12))
        cos = float(np.sum(got_te_np * ref_te_np) / (np.linalg.norm(got_te_np) * np.linalg.norm(ref_te_np) + 1e-12))
        results["text_encoder"] = {
            "shape": list(ref_te_np.shape),
            "rel_l2": round(rel_l2, 6),
            "cosine": round(cos, 6),
            "max_abs": round(float(np.max(np.abs(got_te_np - ref_te_np))), 5),
        }

        # 2. Mimi reference audio encoder exactness
        ref_codes_mx = None
        if a.ref_audio:
            ref_codes_mx = model._encode_reference(a.ref_audio)  # [1, T, 16]
            mx.eval(ref_codes_mx)
            ref_codes_np = np.asarray(ref_codes_mx[0], dtype=np.int32)
            f_rc = os.path.join(td, "ref_codes.bin")
            run_cmd([a.eryth, "--model", a.model, "--ref-audio", a.ref_audio, "--dump-ref-codes", f_rc])
            got_rc_np = np.fromfile(f_rc, dtype=np.int32).reshape(-1, 16)
            t_min = min(ref_codes_np.shape[0], got_rc_np.shape[0])
            cb0_match = float(np.mean(ref_codes_np[:t_min, 0] == got_rc_np[:t_min, 0]))
            all_match = float(np.mean(ref_codes_np[:t_min] == got_rc_np[:t_min]))
            results["mimi_encoder"] = {
                "ref_frames": int(ref_codes_np.shape[0]),
                "got_frames": int(got_rc_np.shape[0]),
                "cb0_match_pct": round(cb0_match * 100.0, 2),
                "all_cb_match_pct": round(all_match * 100.0, 2),
            }

        # 3. Generate 16 real frames in mlx-audio (cfg=4), record teacher-forced logits and codec audio
        mx.random.seed(42)
        cond_emb = model._prompt_embeddings(
            a.text, voice=None, instruct=a.instruct, ref_audio=a.ref_audio, ref_text=a.ref_text
        )
        uncond_emb = model._prompt_embeddings(
            a.text, voice=None, instruct=None, ref_audio=a.ref_audio, ref_text=a.ref_text
        )
        cc = model.backbone_model.make_cache()
        uc = model.backbone_model.make_cache()
        ch = model.backbone_model(input_embeddings=cond_emb, cache=cc)[:, -1, :]
        uh = model.backbone_model(input_embeddings=uncond_emb, cache=uc)[:, -1, :]
        mx.eval(ch, uh)

        n_tf = a.tf_frames
        tf_frames = []
        mlx_bb_lg = []
        mlx_dd_lg = []
        cfg = 4.0
        for _ in range(n_tf):
            cl = model.lm_head(ch)
            ul = model.lm_head(uh)
            lg = (ul + cfg * (cl - ul)).astype(mx.float32)
            mx.eval(lg)
            mlx_bb_lg.append(np.asarray(lg[0], dtype=np.float32))
            lg_m = model._mask_reserved_codec_logits(lg)
            first = model._sample(lg_m, temperature=0.9, top_p=1.0, top_k=50, allow_eos=True)
            if first == model.vocab_size:
                first = 100
            dc = model.depth_decoder.model.make_cache()
            duc = model.depth_decoder.model.make_cache()
            model.depth_decoder.start_frame(ch, dc)
            model.depth_decoder.start_frame(uh, duc)
            tok = first
            fr = [first]
            step_lgs = []
            for hi in range(model.num_codebooks - 1):
                dl = model.depth_decoder.step_logits(dc, head_idx=hi, token_id=tok)
                udl = model.depth_decoder.step_logits(duc, head_idx=hi, token_id=tok)
                dlg = (udl + cfg * (dl - udl)).astype(mx.float32)
                mx.eval(dlg)
                step_lgs.append(np.asarray(dlg[0], dtype=np.float32))
                dlg_m = model._mask_reserved_codec_logits(dlg)
                tok = model._sample(dlg_m, temperature=0.9, top_p=1.0, top_k=50)
                fr.append(tok)
            mlx_dd_lg.append(np.stack(step_lgs, axis=0))
            tf_frames.append(fr)
            cb = mx.array(fr, dtype=mx.int32)[None, None, :]
            ch = model.backbone_model(input_ids=cb, cache=cc)[:, -1, :]
            uh = model.backbone_model(input_ids=cb, cache=uc)[:, -1, :]
            mx.eval(ch, uh)

        tf_arr = np.asarray(tf_frames, dtype=np.int32)
        mlx_bb_arr = np.stack(mlx_bb_lg, axis=0)
        mlx_dd_arr = np.stack(mlx_dd_lg, axis=0)  # [T, 15, 2051]

        # 4. Codec decoder exactness on identical codes (chunk 4)
        dec = model.audio_tokenizer.decoder
        dec.reset_streaming_state()
        mlx_wav_parts = []
        for i in range(0, n_tf, 4):
            ck = mx.array(tf_arr[i : i + 4], dtype=mx.int32)[None, :, :]
            w = dec.streaming_step(mx.transpose(ck, (0, 2, 1))).astype(mx.float32)
            mx.eval(w)
            mlx_wav_parts.append(np.asarray(w, dtype=np.float32).reshape(-1))
        mlx_wav = np.concatenate(mlx_wav_parts)

        f_codes = os.path.join(td, "tf_codes.bin")
        tf_arr.tofile(f_codes)
        f_wav = os.path.join(td, "codec.wav")
        run_cmd([a.eryth, "--model", a.model, "--decode-codes", f_codes, "--chunk", "4", "--out-wav", f_wav])
        got_wav, _ = read_wav_f32(f_wav)
        n_w = min(len(mlx_wav), len(got_wav))
        err = got_wav[:n_w] - mlx_wav[:n_w]
        sig_p = float(np.mean(mlx_wav[:n_w] ** 2))
        err_p = float(np.mean(err ** 2))
        snr_db = 10.0 * math.log10(max(sig_p, 1e-12) / max(err_p, 1e-12))
        corr = float(np.corrcoef(mlx_wav[:n_w], got_wav[:n_w])[0, 1])
        results["codec_decoder"] = {
            "samples": n_w,
            "snr_db": round(snr_db, 2),
            "corr": round(corr, 6),
            "max_abs": round(float(np.max(np.abs(err))), 5),
        }

        # 5. Teacher-forced backbone + depth logits exactness at cfg=4
        f_bb = os.path.join(td, "bb.bin")
        f_dd = os.path.join(td, "dd.bin")
        tf_cmd = [
            a.eryth, "--model", a.model, "--cond-ids", f_cond, "--uncond-ids", f_uncond,
            "--cfg", "4.0", "--tf-codes", f_codes, "--dump-bb-logits", f_bb, "--dump-depth-logits", f_dd,
        ]
        if a.ref_audio:
            tf_cmd += ["--ref-audio", a.ref_audio, "--ref-text-ids", f_ref, "--voice-key", "test_voice"]
        run_cmd(tf_cmd)
        got_bb = np.fromfile(f_bb, dtype=np.float32).reshape(mlx_bb_arr.shape)
        got_dd = np.fromfile(f_dd, dtype=np.float32).reshape(mlx_dd_arr.shape)
        results["backbone_tf_cfg4"] = kl_and_agree(mlx_bb_arr, got_bb)
        results["depth_tf_cfg4"] = kl_and_agree(
            mlx_dd_arr.reshape(-1, mlx_dd_arr.shape[-1]),
            got_dd.reshape(-1, got_dd.shape[-1]),
        )

        # 6. Prefix KV cache exactness (cold vs warm = 0.0 diff)
        if a.ref_audio:
            cc_cmd = [
                a.eryth, "--model", a.model, "--cond-ids", f_cond, "--uncond-ids", f_uncond,
                "--ref-audio", a.ref_audio, "--ref-text-ids", f_ref, "--voice-key", "cc_voice",
                "--cfg", "4.0", "--cache-check",
            ]
            run_cmd(cc_cmd)
            results["prefix_cache_exact"] = True

        # 7. Seed determinism + MTL_SHADER_VALIDATION=1
        w1 = os.path.join(td, "det1.wav")
        w2 = os.path.join(td, "det2.wav")
        base_gen = [
            a.eryth, "--model", a.model, "--cond-ids", f_cond, "--uncond-ids", f_uncond,
            "--cfg", "4.0", "--seed", "42", "--max-tokens", "20", "--stream",
        ]
        if a.ref_audio:
            base_gen += ["--ref-audio", a.ref_audio, "--ref-text-ids", f_ref, "--voice-key", "det_voice"]
        run_cmd(base_gen + ["--out-wav", w1])
        env_sv = dict(os.environ, MTL_SHADER_VALIDATION="1")
        run_cmd(base_gen + ["--out-wav", w2], env=env_sv)
        h1 = hashlib.sha256(open(w1, "rb").read()).hexdigest()
        h2 = hashlib.sha256(open(w2, "rb").read()).hexdigest()
        results["seed_determinism_and_shader_val"] = {"match": h1 == h2, "sha256": h1[:16]}

    print(json.dumps(results, indent=2))
    if not results["seed_determinism_and_shader_val"]["match"]:
        sys.exit(1)


def cmd_bench(a):
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    model = load_model(a.model)
    # Warm up mlx-audio with the same prompt/voice setup as eryth (AGENTS.md: identical warm-up & cache handling)
    for _ in model.generate(
        a.text,
        instruct=a.instruct,
        ref_audio=a.ref_audio,
        ref_text=a.ref_text,
        cfg_scale=4.0,
        seed=42,
        stream=True,
        streaming_interval=0.32,
    ):
        pass
    mx.synchronize()

    with tempfile.TemporaryDirectory(prefix="eryth_breeze_bench_") as td:
        cond_ids = model._text_ids(f"[S0]<ins_bos>{a.instruct}<ins_eos>{a.text}").tolist()
        uncond_ids = model._text_ids(f"[S0]{a.text}").tolist()
        ref_ids = model._text_ids(f"[S0]{a.ref_text}").tolist() if a.ref_text else []
        f_cond = os.path.join(td, "cond.ids")
        f_uncond = os.path.join(td, "uncond.ids")
        f_ref = os.path.join(td, "ref.ids")
        write_ids(f_cond, cond_ids)
        write_ids(f_uncond, uncond_ids)
        if ref_ids:
            write_ids(f_ref, ref_ids)

        # Keep eryth persistent via `eryth serve` so warm voice prefix cache & weights match a live server
        proc = subprocess.Popen(
            [a.eryth, "serve", "--model", a.model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        try:
            proc.stdin.write(json.dumps({"cmd": "info"}) + "\n")
            proc.stdin.flush()
            info = json.loads(proc.stdout.readline())
            assert info.get("ok"), f"eryth serve info failed: {info}"

            def run_eryth(cfg, first_chunk, chunk):
                req = {
                    "cmd": "synthesize",
                    "cond_ids": cond_ids if cfg > 1.0 else uncond_ids,
                    "uncond_ids": uncond_ids if cfg > 1.0 else [],
                    "ref_text_ids": ref_ids,
                    "ref_audio_path": a.ref_audio or None,
                    "voice_key": "bench_voice" if a.ref_audio else "",
                    "cfg_scale": cfg,
                    "seed": 42,
                    "stream": True,
                    "first_chunk_frames": first_chunk,
                    "chunk_frames": chunk,
                }
                t0 = time.perf_counter()
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                ttfa = None
                chunks = 0
                while True:
                    msg = json.loads(proc.stdout.readline())
                    if msg.get("event") == "audio":
                        if ttfa is None:
                            ttfa = (time.perf_counter() - t0) * 1000.0
                        chunks += 1
                        continue
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    assert msg.get("ok"), f"eryth synth failed: {msg}"
                    audio_s = msg["samples"] / msg["sample_rate"]
                    return {
                        "engine": "eryth",
                        "cfg": cfg,
                        "first_chunk": first_chunk,
                        "chunk": chunk,
                        "frames": msg["frames"],
                        "audio_s": round(audio_s, 3),
                        "prompt_ms": msg["prompt_ms"],
                        "decode_ms": msg["decode_ms"],
                        "codec_ms": msg["codec_ms"],
                        "ttfa_ms": round(ttfa or msg["ttfa_ms"], 2),
                        "total_ms": round(total_ms, 2),
                        "ms_per_frame": round(total_ms / max(msg["frames"], 1), 2),
                        "rtf": round((total_ms / 1000.0) / max(audio_s, 1e-6), 4),
                        "cache_hit": msg["cache_hit"],
                    }

            def run_mlx(cfg, chunk):
                mx.synchronize()
                t0 = time.perf_counter()
                ttfa = None
                samples = 0
                frames = 0
                for c in model.generate(
                    a.text,
                    instruct=a.instruct if cfg > 1.0 else None,
                    ref_audio=a.ref_audio,
                    ref_text=a.ref_text,
                    cfg_scale=cfg,
                    seed=42,
                    stream=True,
                    streaming_interval=chunk * 0.08,
                ):
                    mx.synchronize()
                    if ttfa is None:
                        ttfa = (time.perf_counter() - t0) * 1000.0
                    samples += c.samples
                    frames += c.token_count
                total_ms = (time.perf_counter() - t0) * 1000.0
                audio_s = samples / model.sample_rate
                return {
                    "engine": "mlx-audio",
                    "cfg": cfg,
                    "first_chunk": chunk,
                    "chunk": chunk,
                    "frames": frames,
                    "audio_s": round(audio_s, 3),
                    "ttfa_ms": round(ttfa or 0.0, 2),
                    "total_ms": round(total_ms, 2),
                    "ms_per_frame": round(total_ms / max(frames, 1), 2),
                    "rtf": round((total_ms / 1000.0) / max(audio_s, 1e-6), 4),
                }

            # Warm up eryth (also populates voice prefix cache, matching mlx-audio warm-up above)
            run_eryth(4.0, 1, 4)

            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1 << 30)

            cells = [
                ("cfg1_c4", 1.0, 1, 4),
                ("cfg4_c4", 4.0, 1, 4),
                ("cfg4_c4_fc4", 4.0, 4, 4),
                ("cfg4_c1", 4.0, 1, 1),
            ]
            rows = []
            for label, cfg, fc, ch in cells:
                for rep in range(a.repeats):
                    order = ("eryth", "mlx") if rep % 2 == 0 else ("mlx", "eryth")
                    for eng in order:
                        row = run_eryth(cfg, fc, ch) if eng == "eryth" else run_mlx(cfg, ch)
                        row["cell"] = label
                        row["round"] = rep
                        row["chip"] = chip
                        row["mem_gb"] = mem_gb
                        rows.append(row)

            summary = {}
            for label, _, _, _ in cells:
                summary[label] = {}
                for eng in ("mlx-audio", "eryth"):
                    sub = [r for r in rows if r["cell"] == label and r["engine"] == eng]
                    summary[label][eng] = {
                        "median_rtf": round(statistics.median(r["rtf"] for r in sub), 4),
                        "rtf_range": [min(r["rtf"] for r in sub), max(r["rtf"] for r in sub)],
                        "median_ms_per_frame": round(statistics.median(r["ms_per_frame"] for r in sub), 2),
                        "median_ttfa_ms": round(statistics.median(r["ttfa_ms"] for r in sub), 2),
                        "ttfa_range": [min(r["ttfa_ms"] for r in sub), max(r["ttfa_ms"] for r in sub)],
                    }
                m_rtf = summary[label]["mlx-audio"]["median_rtf"]
                e_rtf = summary[label]["eryth"]["median_rtf"]
                summary[label]["speedup"] = round(m_rtf / max(e_rtf, 1e-6), 2)

            if a.out_jsonl:
                mode = "a" if a.append_jsonl else "w"
                with open(a.out_jsonl, mode) as jf:
                    for r in rows:
                        jf.write(json.dumps(r) + "\n")

            print(json.dumps({"chip": chip, "mem_gb": mem_gb, "summary": summary, "rows": rows}, indent=2))
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cmd_clients(a):
    """Clients that leave mid-stream or ask for too much: the next client gets its own audio, from the same engine."""
    port = free_port()
    cmd = [a.eryth, "server", "--model", a.model, "--port", str(port)]
    for vd in a.voices_dir or []:
        cmd += ["--voices-dir", vd]
    proc = subprocess.Popen(cmd)

    def engine():
        return subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()

    def post(**body):
        data = json.dumps({"voice": a.voice, "seed": 42, **body}).encode()
        s = socket.create_connection(("127.0.0.1", port), timeout=120)
        s.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % len(data)
                  + data)
        return s

    def reply(**body):
        out = b""
        with post(**body) as s:
            while chunk := s.recv(1 << 16):
                out += chunk
        head, _, rest = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), rest

    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        texts = ["The kettle is on.", "Seven boats left the harbour before dawn."]
        want = [reply(input=t) for t in texts]
        assert all(code == 200 for code, _ in want) and want[0] != want[1], "the reference requests failed"
        pids = engine()
        wrong = 0
        for i in range(a.repeats):  # leave at a different point of the stream each time
            with post(input=a.text, stream=True) as s:
                n, stop = 0, 1000 + 7919 * i % 200000
                while n < stop and (chunk := s.recv(4096)):
                    n += len(chunk)
            wrong += reply(input=texts[i % 2]) != want[i % 2]
        after_leaving = engine() == pids
        too_long = {}
        for name, body in {"digits": {"input": "7" * 600}, "instruct": {"input": "Hi.", "instruct": "calm " * 600},
                           "temperature": {"input": "Hi.", "temperature": 99}}.items():
            too_long[name] = [reply(stream=st, **body)[0] for st in (False, True)]
        row = {"left": a.repeats, "wrong_audio_after": wrong, "refused": too_long, "same_audio_at_end":
               reply(input=texts[0]) == want[0], "engine_kept": after_leaving and engine() == pids}
        row["pass"] = (wrong == 0 and row["same_audio_at_end"] and row["engine_kept"]
                       and all(c == 400 for v in too_long.values() for c in v))
        print(json.dumps(row))
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    sys.exit(0 if row["pass"] else 1)


def cmd_server(a):
    port = free_port()
    cmd = [a.eryth, "server", "--model", a.model, "--host", "127.0.0.1", "--port", str(port)]
    for vd in a.voices_dir or []:
        cmd += ["--voices-dir", vd]
    if a.gains:
        cmd += ["--gains", a.gains]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        # Wait for /health -> 200
        ready = False
        for _ in range(120):
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        health = json.loads(r.read())
                        ready = bool(health.get("ok"))
                        break
            except Exception:
                time.sleep(0.5)
        assert ready, "speech server did not become healthy"

        models = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=5).read())
        voices = json.loads(urllib.request.urlopen(base + "/v1/voices", timeout=5).read())
        loud = json.loads(urllib.request.urlopen(base + "/v1/voices/loudness", timeout=5).read())

        # Non-streaming request
        payload = json.dumps({
            "input": a.text, "model": "breeze", "voice": a.voice,
            "instruct": a.instruct, "cfg_scale": 4.0, "seed": 42, "stream": False,
        }).encode()
        req = urllib.request.Request(base + "/v1/audio/speech", data=payload,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            wav_full = r.read()
        assert wav_full[:4] == b"RIFF" and wav_full[8:12] == b"WAVE"
        riff_sz = struct.unpack("<I", wav_full[4:8])[0]
        assert riff_sz == len(wav_full) - 8

        # Streaming request (open-length WAV header 0xFFFFFFFF + X-Stream: 1)
        payload_s = json.dumps({
            "input": a.text, "model": "breeze", "voice": a.voice,
            "instruct": a.instruct, "cfg_scale": 4.0, "seed": 42, "stream": True,
        }).encode()
        req_s = urllib.request.Request(base + "/v1/audio/speech", data=payload_s,
                                       headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        ttfa_ms = None
        chunks = 0
        total_bytes = 0
        hdr = b""
        with urllib.request.urlopen(req_s, timeout=60) as r:
            assert r.headers.get("X-Stream") == "1"
            assert r.headers.get("X-Sample-Rate") == "24000"
            while True:
                buf = r.read1(16384)
                if not buf:
                    break
                if len(hdr) < 44:
                    hdr += buf[: 44 - len(hdr)]
                if ttfa_ms is None and total_bytes + len(buf) > 44:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                total_bytes += len(buf)
                chunks += 1
        total_ms = (time.perf_counter() - t0) * 1000.0
        assert hdr[:4] == b"RIFF" and struct.unpack("<I", hdr[4:8])[0] == 0xFFFFFFFF
        assert struct.unpack("<I", hdr[40:44])[0] == 0xFFFFFFFF

        audio_s = (total_bytes - 44) / (2 * 24000)
        print(json.dumps({
            "health": health,
            "models": models,
            "voice_count": len(voices.get("voices", [])),
            "loudness_count": len(loud.get("voices", [])),
            "non_stream_bytes": len(wav_full),
            "stream_bytes": total_bytes,
            "stream_chunks": chunks,
            "stream_audio_s": round(audio_s, 3),
            "stream_ttfa_ms": round(ttfa_ms or 0.0, 2),
            "stream_total_ms": round(total_ms, 2),
            "stream_rtf": round((total_ms / 1000.0) / max(audio_s, 1e-6), 4),
        }, indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("exact", "bench", "server", "clients"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--eryth", required=True)
        p.add_argument("--text", default=DEFAULT_TEXT)
        p.add_argument("--instruct", default=DEFAULT_INSTRUCT)
        p.add_argument("--ref-audio", default=None)
        p.add_argument("--ref-text", default=None)
        if name == "exact":
            p.add_argument("--tf-frames", type=int, default=16)
        if name == "bench":
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--out-jsonl", default=None)
            p.add_argument("--append-jsonl", action="store_true")
        if name == "clients":
            p.add_argument("--repeats", type=int, default=40)
        if name in ("server", "clients"):
            p.add_argument("--voices-dir", action="append")
            p.add_argument("--gains", default=None)
            p.add_argument("--voice", default=None)
    a = ap.parse_args()
    {"exact": cmd_exact, "bench": cmd_bench, "server": cmd_server, "clients": cmd_clients}[a.cmd](a)


if __name__ == "__main__":
    main()
