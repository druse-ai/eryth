"""The engine binary's own checks that need no model and no GPU work: files it writes, files it parses, options."""
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from backend import BIN
from test_drafters import glimmer_config


def run(*args, env=None, timeout=60):
    return subprocess.run([BIN, *map(str, args)], capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


class TestDump(unittest.TestCase):
    """serve's `logits` dump: only a plain file name inside --dump-dir."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dir = self.root / "dumps"
        self.dir.mkdir()
        self.addCleanup(self.tmp.cleanup)

    def dump(self, name):
        return run("selftest-dump", self.dir, name)

    def test_writes_inside_the_directory(self):
        (self.dir / "a.bin").write_text("a longer old content")
        self.assertEqual(self.dump("a.bin").returncode, 0)
        self.assertEqual((self.dir / "a.bin").read_text(), "eryth")

    def test_paths_are_refused(self):
        victim = self.root / "victim"
        victim.write_text("keep")
        for name in ("../victim", str(victim), "sub/x", "..", ".", "", "x" * 300):
            self.assertEqual(self.dump(name).returncode, 1, name)
        self.assertEqual(victim.read_text(), "keep")

    def test_links_and_special_files_are_refused(self):
        victim = self.root / "victim"
        victim.write_text("keep")
        (self.dir / "sym").symlink_to(victim)
        os.link(victim, self.dir / "hard")
        os.mkfifo(self.dir / "fifo")
        (self.dir / "d").mkdir()
        for name in ("sym", "hard", "fifo", "d"):
            self.assertEqual(self.dump(name).returncode, 1, name)
        self.assertEqual(victim.read_text(), "keep")


def safetensors(tensors, data=b"", header=None, length=None):
    """A safetensors file: tensors {name: (dtype, shape, begin, end)} as written, whatever they say."""
    h = header if header is not None else json.dumps(
        {k: {"dtype": t, "shape": s, "data_offsets": [a, b]} for k, (t, s, a, b) in tensors.items()}).encode()
    return struct.pack("<Q", len(h) if length is None else length) + h + data


def quantized(w=(4, 8), s=(4, 1), b=None, rows_lead=()):
    """x.weight/.scales/.biases of the given shapes, their bytes laid out back to back."""
    out, o = {}, 0
    for name, dt, shape in (("x.weight", "U32", w), ("x.scales", "BF16", s), ("x.biases", "BF16", b or s)):
        n = 4 if dt == "U32" else 2
        for d in shape:
            n *= d
        out[name] = (dt, list(shape), o, o + n)
        o += n
    return safetensors(out, bytes(o))


class TestSafetensors(unittest.TestCase):
    """A model file is untrusted input: every bad header ends in a message and exit 1, never a crash."""

    def check(self, data):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            f.write(data)
            f.flush()
            return run("selftest-store", f.name)

    def bad(self, data, message):
        r = self.check(data)
        self.assertEqual(r.returncode, 1, r)          # a crash is a negative code
        self.assertIn(message, r.stderr)

    def test_good_file(self):
        r = self.check(quantized())
        self.assertEqual(r.returncode, 0, r)
        self.assertIn("x 4x64 4-bit\n", r.stdout)
        r = self.check(safetensors({"v": ("F32", [2], 1, 9), "h": ("BF16", [1], 0, 2)}, bytes(9)))   # unaligned data
        self.assertEqual(r.returncode, 0, r)

    def test_header_length(self):
        self.bad(b"", "too short")
        self.bad(b"1234567", "too short")
        self.bad(safetensors({}, length=1 << 63), "beyond the file")
        self.bad(safetensors({}, length=2 ** 64 - 1), "beyond the file")
        self.bad(safetensors({}, header=b"{"), "malformed")
        self.bad(safetensors({}, header=b"[" * 100000), "malformed")

    def test_shapes_that_overflow(self):
        # 2^32 * 2^32 = 0 (mod 2^64): the byte count of the shape "matched" an empty tensor
        self.bad(safetensors({"x": ("U8", [1 << 32, 1 << 32], 0, 0)}), "overflows")
        self.bad(safetensors({"x": ("F32", [1 << 31, 1 << 31], 0, 0)}), "overflows")
        self.bad(safetensors({"x": ("F32", [1] * 9, 0, 4)}, bytes(4)), "dimensions")
        self.bad(safetensors({"x": ("U8", [-1], 0, 1)}, bytes(1)), "bad shape")
        self.bad(safetensors({"x": ("U8", [1.5], 0, 1)}, bytes(1)), "bad shape")

    def test_dtype_and_offsets(self):
        self.bad(safetensors({"x": ("U33", [4], 0, 4)}, bytes(4)), "unknown dtype")
        self.bad(safetensors({"x": ("U32", [4], 0, 4)}, bytes(16)), "bytes for its shape")
        self.bad(safetensors({"x": ("U8", [8], 0, 8)}, bytes(4)), "outside the file")
        self.bad(safetensors({"x": ("U8", [0], 4, 0)}, bytes(4)), "outside the file")

    def test_quantized_matrices(self):
        # 2^26 groups of 64 columns: K was 2^32, 0 as an int, then a division by it
        n = 1 << 26
        self.bad(quantized(w=(0, 8), s=(0, n)), "bad row count")
        self.bad(quantized(w=(4, 8), s=(4, 0)), "shapes do not match")
        self.bad(quantized(w=(4, 0), s=(4, 1)), "bad row width")
        self.bad(quantized(w=(4, 8), s=(3, 1)), "shapes do not match")
        self.bad(quantized(w=(4, 8), s=(4, 1), b=(4, 2)), "shapes do not match")
        self.bad(quantized(w=(4, 4), s=(4, 1)), "2-bit weights")

    def test_wide_scales(self):
        n = 1 << 25                              # K = 2^31: past an int; 64 MiB of zeros per tensor
        self.bad(quantized(w=(1, 1), s=(1, n)), "bad row width")


# config.json of Qwen4-35B-A3B (mlx-community 4- and 8-bit): the fields the engine reads its shapes from at load
TEXT_CONFIG = {"num_hidden_layers": 40, "hidden_size": 2048, "vocab_size": 248320, "hc_count": 4, "hc_lowrank": 256,
               "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
               "shared_expert_intermediate_size": 512, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
               "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
               "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "indexer_n_heads": 4,
               "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_budget": 2048, "indexer_kv_heads": 1,
               "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}, "rms_norm_eps": 1e-06,
               "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 8, "ple_conv_kernel_size": 4,
               "ngram_vocab_size_base": 10000000, "output_gate_type": "sigmoid",
               "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)],
               "eos_token_id": 248044}
CONFIG = {"model_type": "qwen4_moe", "eos_token_id": [248046, 248044], "text_config": TEXT_CONFIG}
PUBLISHED = Path(__file__).resolve().parent.parent / ".scratch" / "model" / "config.json"  # from setup.sh


def model_dir(d, config=CONFIG):
    if config is not None:
        (Path(d) / "config.json").write_text(config if isinstance(config, str) else json.dumps(config))
    return d


def text(**kw):
    """CONFIG with these text_config fields changed (None: removed)."""
    tc = {k: v for k, v in {**TEXT_CONFIG, **kw}.items() if v is not None}
    return {**CONFIG, "text_config": tc}


class TestModelConfig(unittest.TestCase):
    """The engine reads its shapes from config.json before any weight is read, and refuses the ones its kernels do not
    support with a clear message."""

    def load(self, config, files=None):
        with tempfile.TemporaryDirectory() as d:
            model_dir(d, config)
            for name, data in (files or {}).items():
                (Path(d) / name).write_bytes(data)
            return run("serve", "--model", d, env={"QW_TUNE": "off"})

    def refused(self, config, message):
        r = self.load(config)
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("config.json", r.stderr)
        self.assertIn(message, r.stderr)

    def goes_on(self, config):
        r = self.load(config)
        self.assertEqual(r.returncode, 1, r)
        self.assertNotIn("config.json", r.stderr)
        self.assertTrue("no safetensors" in r.stderr or "no Metal device" in r.stderr, r.stderr)

    def test_shapes_the_kernels_do_not_support_are_refused(self):
        for k, v in (("hidden_size", 4096), ("num_experts", 512), ("num_experts_per_tok", 10),
                     ("moe_intermediate_size", 768), ("num_attention_heads", 32), ("head_dim", 128),
                     ("hc_lowrank", 320), ("linear_conv_kernel_dim", 2), ("indexer_head_dim", 64),
                     ("ngram_size", 2), ("rms_norm_eps", 1e-5)):
            self.refused(text(**{k: v}), "the kernels need")
        self.refused(text(rope_parameters={"rope_theta": 1e7, "partial_rotary_factor": 0.5}), "64 rotary dimensions")

    def test_malformed_fields_are_refused(self):
        self.refused(text(num_hidden_layers="40"), "num_hidden_layers is 40")
        self.refused(text(num_hidden_layers=40.5), "num_hidden_layers is 40.5")
        self.refused(text(num_experts=None), "no num_experts")
        self.refused(text(shared_expert_intermediate_size=768), "shared_expert_intermediate_size differs")
        self.refused(text(ple_layer_ids=[2, 3]), "ple_layer_ids must list exactly one layer")
        self.refused(text(layer_types=["linear_attention"] * 39), "layer_types must have num_hidden_layers entries")
        self.refused(text(layer_types=["sliding_attention"] * 40), "layer_types[0] is sliding_attention")
        self.refused(text(output_gate_type="silu"), "output_gate_type silu")
        self.refused(text(indexer_budget=2046), "indexer_budget is not a multiple")

    def test_eos_ids_must_be_token_ids(self):
        self.refused({**CONFIG, "eos_token_id": [248320, 248044]}, "eos_token_id 248320 is not a token id")
        self.refused(text(eos_token_id=-1), "eos_token_id -1 is not a token id")
        self.refused({"text_config": {k: v for k, v in TEXT_CONFIG.items() if k != "eos_token_id"}}, "no eos_token_id")

    def test_missing_or_broken_file(self):
        self.refused(None, "config.json: No such file")
        self.refused("{", "not a JSON object")
        self.refused("[]", "not a JSON object")

    def test_matching_config_goes_on_to_the_weights(self):
        flat = {**TEXT_CONFIG, "eos_token_id": [248046, 248044]}  # the mlx-lm layout: no text_config
        for config in (CONFIG, flat):
            self.goes_on(config)
        if PUBLISHED.exists():
            self.goes_on(PUBLISHED.read_text())

    def test_shapes_read_from_the_config_go_on_to_the_weights(self):
        """The layer count and kinds, the vocabulary, the n-gram layer and the end-of-sequence ids come from the
        config, not from the engine: another value goes on to the weights."""
        self.goes_on(text(num_hidden_layers=48, layer_types=["linear_attention", "full_attention"] * 24))
        self.goes_on({**text(vocab_size=151936, eos_token_id=151645), "eos_token_id": [151643, 151645]})
        self.goes_on(text(ple_layer_ids=[5], layer_types=None, full_attention_interval=4))

    def test_shape_macros(self):
        """`eryth shape-macros [DIR]`: the kernels' shape macros, for a compile without the engine (build.sh)."""
        builtin = run("shape-macros")
        self.assertEqual(builtin.returncode, 0, builtin)
        for m in ("-DHID=2048", "-DHCD=8192", "-DNVH=32", "-DCONVD=8192", "-DBTOPK=512"):
            self.assertIn(m, builtin.stdout.split())
        with tempfile.TemporaryDirectory() as d:
            model_dir(d)
            r = run("shape-macros", d)
            self.assertEqual((r.returncode, r.stdout), (0, builtin.stdout))
            model_dir(d, text(hidden_size=4096))
            r = run("shape-macros", d)
            self.assertEqual(r.returncode, 1, r)
            self.assertIn("the kernels need", r.stderr)

    def test_a_layer_past_the_last_is_refused(self):
        r = self.load(CONFIG, {"model.safetensors": safetensors({"model.layers.40.mlp.gate.weight": ("U8", [4], 0, 4)},
                                                                bytes(4))})
        self.assertEqual(r.returncode, 1, r)
        if "no Metal device" in r.stderr:
            self.skipTest("no Metal device")
        self.assertIn("tensor model.layers.40.mlp.gate.weight, but this engine is built for 40 layers", r.stderr)


class TestModelFiles(unittest.TestCase):
    def test_wrong_shape_is_refused_before_use(self):
        with tempfile.TemporaryDirectory() as d:
            model_dir(d)
            data = quantized().replace(b'"x.', b'"model.embed_tokens.')
            h = len(data) - 8 - 4 * 8 * 4 - 2 * 4 * 2
            (Path(d) / "model.safetensors").write_bytes(struct.pack("<Q", h) + data[8:])
            r = run("serve", "--model", d, env={"QW_TUNE": "off"})
            self.assertEqual(r.returncode, 1, r)
            if "no Metal device" in r.stderr:
                self.skipTest("no Metal device")
            self.assertIn("model.embed_tokens is 4x64, expected 248320x2048", r.stderr)

    def test_fifo_and_directory(self):
        for make in (os.mkfifo, os.mkdir):
            with tempfile.TemporaryDirectory() as d:
                model_dir(d)
                make(os.path.join(d, "model.safetensors"))
                r = run("serve", "--model", d, env={"QW_TUNE": "off"}, timeout=20)
                self.assertEqual(r.returncode, 1, r)
                self.assertTrue("not a regular file" in r.stderr or "no Metal device" in r.stderr, r.stderr)


class TestDrafterConfig(unittest.TestCase):
    GOOD = {"hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "intermediate_size": 6144, "num_hidden_layers": 5, "sliding_window": 2048, "rms_norm_eps": 1e-6,
            "rope_theta": 10000000}
    DF = {"block_size": 8, "mask_token_id": 248077, "target_layer_ids": [19, 23, 27, 31, 35], "conv_kernel_size": 2,
          "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16}

    def check(self, top=None, df=None, env=None):
        with tempfile.TemporaryDirectory() as d:
            c = {**self.GOOD, **(top or {}), "dflash_config": {**self.DF, **(df or {})}}
            (Path(d) / "config.json").write_text(json.dumps(c))
            return run("selftest-dflash", d, env=env)

    def test_good(self):
        r = self.check()
        self.assertEqual((r.returncode, r.stdout), (0, "ok\n"), r)

    def test_values_the_kernels_index_with(self):
        for kw in ({"df": {"mask_token_id": 248320}}, {"df": {"mask_token_id": -1}}, {"df": {"mask_token_id": 1e300}},
                   {"top": {"sliding_window": 0}}, {"top": {"sliding_window": 63}}, {"top": {"sliding_window": 1 << 40}},
                   {"top": {"sliding_window": 100.5}}, {"top": {"rms_norm_eps": -1}}, {"top": {"rope_theta": 0}},
                   {"df": {"block_size": 9}}, {"df": {"block_size": 1}}, {"df": {"target_layer_ids": [1, 1, 2, 3, 4]}},
                   {"df": {"target_layer_ids": [1, 2, 3, 4]}}, {"df": {"target_layer_ids": [1, 2, 3, 4, 39]}},
                   {"df": {"target_layer_ids": [1, 2, 3, 4, -1]}}, {"df": {"target_layer_ids": [1, 2, 3, 4, "x"]}},
                   {"top": {"hidden_size": 4096}}, {"env": {"QW_DFTAP": "7"}}):
            r = self.check(**kw)
            self.assertEqual(r.returncode, 1, (kw, r))
            self.assertTrue(r.stderr.strip(), kw)


class TestServeRequests(unittest.TestCase):
    """`eryth serve`'s request reader (docs/protocol.md): a field of the wrong type is an error, never a default."""

    def generate(self, req):
        r = run("selftest-serve", "generate", json.dumps({"cmd": "generate", **req}))
        return r.returncode, json.loads(r.stdout)

    def test_wrong_types_are_refused(self):
        for k, v in (("temperature", "x"), ("temperature", True), ("top_p", "0.9"), ("min_p", []), ("seed", 1.5),
                     ("max_tokens", "3"), ("top_k", {}), ("mtp", 4), ("spec", -1), ("stream", "yes"), ("stream", 1),
                     ("stop_ids", [1, "a"]), ("stop_ids", 2), ("dflash", "3"), ("dflash", 8), ("draft", 1),
                     ("draft", "fast")):
            code, out = self.generate({k: v})
            self.assertEqual((code, out["ok"]), (1, False), (k, v, out))
            self.assertIn(k, out["error"], (k, v))

    def test_values_and_defaults(self):
        code, out = self.generate({"temperature": 0.5, "top_p": 0.25, "min_p": 0.125, "top_k": 40, "seed": 7,
                                   "max_tokens": 9, "mtp": 2, "dflash": 3, "draft": "none", "stream": True,
                                   "stop_ids": [5, 6]})
        self.assertEqual(code, 0, out)
        self.assertEqual(out, {"ok": True, "temperature": 0.5, "top_p": 0.25, "min_p": 0.125, "top_k": 40, "seed": 7,
                               "max_tokens": 9, "spec": 0, "mtp": 2, "dflash": 3, "draft": "none", "stream": True,
                               "stop_ids": [5, 6]})
        for req in ({}, {k: None for k in ("temperature", "top_p", "min_p", "seed", "stream", "stop_ids", "dflash", "draft")}):
            code, out = self.generate(req)
            self.assertEqual(code, 0, out)
            self.assertEqual({k: out[k] for k in ("temperature", "top_p", "min_p", "seed", "mtp", "dflash", "draft", "stream",
                                                  "stop_ids")},
                             {"temperature": 0, "top_p": 1, "min_p": 0, "seed": -1, "mtp": -1, "dflash": -1, "draft": "",
                              "stream": False, "stop_ids": []})
        self.assertEqual(self.generate({"temperature": -1})[0], 1)

    def test_dflash_range_per_engine(self):
        # Qwen4 drafts at most 7 per pass, Muse Glimmer 15
        for what, top in (("generate", 7), ("generate-glimmer", 15)):
            for v, ok in ((top, True), (top + 1, False)):
                r = run("selftest-serve", what, json.dumps({"cmd": "generate", "dflash": v}))
                self.assertEqual((r.returncode == 0, json.loads(r.stdout)["ok"]), (ok, ok), (what, v, r))

    def test_info_with_a_long_model_name(self):
        for name in ("m" * 600, 'a "quoted" \\ name \u00e9 ' * 40):
            r = run("selftest-serve", "info", name)
            self.assertEqual(r.returncode, 0, r)
            info = json.loads(r.stdout)
            self.assertEqual((info["model"], info["snapshots"], info["protocol"]), (name, ["a", name], 1))


class TestOptions(unittest.TestCase):
    def test_df_width(self):
        for v in ("8", "-1", "100", "x", "", "3x"):
            r = run("--model", "/nonexistent", "--df", v)
            self.assertEqual(r.returncode, 1, r)
            self.assertIn("--df must be an integer in [0, 7]", r.stderr)
        self.assertNotIn("--df must", run("--model", "/nonexistent", "--df", "7").stderr)

    def test_logit_dump_refuses_drafting(self):
        # the drafting loops write no dump rows: refused before anything loads, and no file is made
        with tempfile.TemporaryDirectory() as d:
            dump = Path(d) / "top5.txt"
            for extra in (("--mtp", "1", "--mtp-weights", "w"), ("--dflash", d, "--df", "3"),
                          ("--dflash", d, "--mtp-weights", "w", "--draft", "auto"), ("--profile",), ("--verify-bench", "3")):
                r = run("--model", "/nonexistent", "--ids", "x", "--dump-logits", dump, *extra)
                self.assertEqual(r.returncode, 1, (extra, r))
                self.assertIn("--dump-logits", r.stderr, extra)
                self.assertFalse(dump.exists(), extra)

    def test_kernel_knobs(self):
        for k, values in {"QW_MVTK": "0 3 16 -4", "QW_MVTU": "0 3 -1 4096", "QW_TLB": "0 3 8", "QW_TLU": "0 -2 5",
                          "QW_TLT": "3 -1", "QW_DFVOCAB": "0 15 -1", "QW_ECAP": "-1 1001"}.items():
            for v in values.split():
                r = run("serve", "--model", "/nonexistent", env={k: v, "QW_TUNE": "off"})
                self.assertEqual(r.returncode, 1, (k, v, r))
                self.assertIn(k, r.stderr, (k, v))

    def test_sampling_edge_cases(self):
        r = run("selftest-dist")
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_snapshot_keeps_the_drafter_ring(self):
        # a restore gives back the DFlash KV ring and df_n, so a request run twice from one snapshot drafts the same
        r = run("selftest-snap")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("control without the ring fails", r.stdout)

    @unittest.skipIf(os.environ.get("CI"), "runs small kernels on the GPU")
    def test_ids_from_nan_activations_stay_in_range(self):
        r = run("selftest-nan")
        if "no Metal device" in r.stderr:
            self.skipTest("no Metal device")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestPresets(unittest.TestCase):
    """The preset rules (selftest-presets, no GPU work), and what `eryth presets` reports for a made-up model dir (a
    config.json and a tiny safetensors file) with made-up drafters in ERYTH_CACHE: one lossy preset, fast-lossy,
    opt-in and labelled lossy where it was timed (4 bits, MTP); the default and every other preset exact."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cache = root / "cache"
        (self.cache / "mtp").mkdir(parents=True)
        (self.cache / "dflash").mkdir()
        self.models = {}
        for bits in (4, 8):
            (self.cache / "mtp" / f"head{bits}.safetensors").write_bytes(safetensors({}, b"\0\0", header=json.dumps(
                {"__metadata__": {"bits": str(bits)},
                 "mtp.fc_embedding.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()))
            m = root / f"model{bits}"
            m.mkdir()
            (m / "config.json").write_text(json.dumps({"quantization": {"bits": bits, "group_size": 64}}))
            (m / "model.safetensors").write_bytes(safetensors({"w": ("F16", [1], 0, 2)}, b"\0\0"))
            self.models[bits] = m
        (self.cache / "dflash" / "config.json").write_text(json.dumps({"dflash_config": {}}))
        (self.cache / "dflash" / "model.safetensors").write_bytes(safetensors({"w": ("F16", [1], 0, 2)}, b"\0\0"))
        self.env = {"ERYTH_CACHE": str(self.cache), "QW_PRESET": "", "QW_FASTACC": "", "QW_DFADAPT": ""}

    def presets(self, bits, *args):
        r = run("presets", "--model", self.models[bits], *args, env=self.env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_rules(self):
        r = run("selftest-presets")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_presets_json(self):
        for bits in (4, 8):
            out = json.loads(self.presets(bits, "--json"))
            self.assertEqual(out["default"], "balanced")
            (m,) = out["models"]
            self.assertEqual((m["bits"], m["mtp_found"], m["dflash_found"]), (bits, True, True))
            ps = m["presets"]
            self.assertEqual(set(ps), {"fastest", "balanced", "fast-lossy", "max-context", "exact"})
            for k in ("draft", "draft_max", "kv_bits", "ctx"):  # fast-lossy drafts as balanced does
                self.assertEqual(ps["fast-lossy"][k], ps["balanced"][k], k)
            self.assertEqual((ps["balanced"]["fast_accept"], ps["balanced"]["exact"]), (0, True))
            self.assertEqual(ps["balanced"]["dflash_adaptive"], True)
            if bits == 8:
                # DFlash at 8 bits: with a margin it would draft a fixed width nobody timed, so fast-lossy sets none
                self.assertEqual({n for n, s in ps.items() if s["lossy"]}, set())
                self.assertEqual(ps["fast-lossy"]["draft"], "dflash")
                self.assertEqual((ps["fast-lossy"]["fast_accept"], ps["fast-lossy"]["exact"]), (0, True))
                self.assertEqual(ps["fast-lossy"]["dflash_adaptive"], True)
                self.assertIn("no margin here", ps["fast-lossy"]["why"]["kernels"])
            else:
                self.assertEqual({n for n, s in ps.items() if s["lossy"]}, {"fast-lossy"})
                self.assertEqual((ps["fast-lossy"]["fast_accept"], ps["fast-lossy"]["exact"]), (2, False))
                self.assertIn("LOSSY", ps["fast-lossy"]["why"]["kernels"])
                self.assertIn("not measured beyond 16K", ps["fast-lossy"]["why"]["kernels"])

    def test_no_drafter_no_margin(self):
        # nothing drafts, so fast-lossy sets no margin, is not lossy and quotes no gain
        with tempfile.TemporaryDirectory() as empty:
            self.env["ERYTH_CACHE"] = empty
            ps = json.loads(self.presets(4, "--json"))["models"][0]["presets"]
        self.assertEqual({n for n, s in ps.items() if s["lossy"]}, set())
        s = ps["fast-lossy"]
        self.assertEqual((s["draft"], s["fast_accept"], s["exact"]), ("none", 0, True))
        self.assertIn("no margin here: nothing drafts", s["why"]["kernels"])
        self.assertNotIn("%", s["why"]["kernels"])

    def test_presets_text_says_lossy(self):
        if not json.loads(self.presets(4, "--json"))["models"][0]["presets"]["balanced"]["fits"]:
            self.skipTest("this Mac's GPU working set holds no model, not even a made-up tiny one")
        out = self.presets(4)
        names = ["fastest", "balanced", "fast-lossy", "max-context", "exact"]
        heads = [l.strip() for l in out.splitlines() if l.startswith("  ") and not l.startswith("   ")]
        heads = [h for h in heads if h.split()[0] in names]  # not the "MTP head:" and "DFlash drafter:" lines
        self.assertEqual([h.split()[0] for h in heads], names)
        self.assertTrue(any(h.startswith("fast-lossy (LOSSY") for h in heads), heads)
        lossy = [l for l in out.splitlines() if "LOSSY" in l]
        self.assertTrue(lossy and all("fast-lossy" in l or "output" in l or "kernels" in l for l in lossy), lossy)
        self.assertEqual(len([l for l in out.splitlines() if "greedy output LOSSY" in l]), 1)

    def test_unknown_preset_names_every_preset(self):
        r = run("--model", "/nonexistent", "--ids", "/nonexistent", "--preset", "turbo")
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("fastest, balanced, fast-lossy, max-context, exact, or none", r.stderr)

    def test_margin_must_be_finite_and_not_negative(self):
        # inf made invalid JSON in rows, info and /props; -1 and nan silently meant "not given"
        for v in ("inf", "-inf", "nan", "-1", "x", "1x", ""):
            for args, env in ((("--model", "/nonexistent", "--ids", "/nonexistent", "--fast-accept", v), None),
                              (("serve", "--model", "/nonexistent", "--fast-accept", v), None),
                              (("--model", "/nonexistent", "--ids", "/nonexistent"), {"QW_FASTACC": v}),
                              (("serve", "--model", "/nonexistent"), {"QW_FASTACC": v})):
                if env and v == "":
                    continue  # an empty QW_FASTACC is unset
                r = run(*args, env=env)
                self.assertEqual(r.returncode, 1, (args, env, r))
                self.assertIn("the relaxed acceptance margin is a finite number of logits >= 0", r.stderr, (args, env))

    def test_serve_takes_the_margin(self):
        # serve parses --fast-accept and QW_FASTACC into the preset (preset_apply gives it to the engine:
        # selftest-presets) and says LOSSY before it loads the model
        # fast-lossy's own margin needs the 4-bit MTP head (self.models[4]); a missing model has none
        m4, none = self.models[4], "/nonexistent"
        for model, args, env, want in ((none, ("--fast-accept", "1.5"), {}, ", LOSSY: relaxed acceptance 1.5)"),
                                       (m4, ("--preset", "fast-lossy"), {}, ", LOSSY: relaxed acceptance 2)"),
                                       (m4, ("--preset", "fast-lossy", "--fast-accept", "0"), {}, "kv 16)"),
                                       (m4, ("--preset", "fast-lossy", "--mtp-weights", "off"), {}, "kv 16)"),
                                       (m4, ("--preset", "fast-lossy", "--mtp", "3"), {}, "kv 16)"),
                                       (none, ("--preset", "fast-lossy"), {}, "kv 16)"),
                                       (none, (), {"QW_FASTACC": "0.5"}, ", LOSSY: relaxed acceptance 0.5)")):
            r = run("serve", "--model", model, *args, env={**self.env, "ERYTH_LOG": "1", **env})
            self.assertNotEqual(r.returncode, 0, r)
            line = next(l for l in r.stderr.splitlines() if f"] loading {model}" in l)
            self.assertTrue(line.endswith(want), (args, env, line))
        r = run("serve", "--model", m4, "--mtp", "4", env=self.env)
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("--mtp K: 0 (no drafts) to 3", r.stderr)
        r = run("--model", "/nonexistent", "--ids", "/nonexistent", "--preset", "fast-lossy", "--fast-accept", "2",
                "--draft", "auto")
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("--draft auto with relaxed acceptance", r.stderr)


class TestServeStatusLines(unittest.TestCase):
    """serve's status lines (here the "loading" line, written before the model is opened) follow --log-requests /
    --no-log-requests, then ERYTH_LOG, then whether stderr is a terminal (it is a pipe here); --quiet turns them off."""

    def test_gating(self):
        for args, env, on in (((), "", False), ((), "1", True), ((), "0", False), (("--log-requests",), "0", True),
                              (("--no-log-requests",), "1", False), (("--quiet",), "1", False),
                              (("--quiet", "--log-requests"), "", True)):
            r = run("serve", "--model", "/nonexistent", *args, env={"ERYTH_LOG": env})
            self.assertNotEqual(r.returncode, 0, r)
            self.assertEqual("] loading /nonexistent (preset balanced, ctx auto, kv 16)\n" in r.stderr, on, (args, env, r.stderr))
            self.assertEqual(r.stdout, "", r)          # stdout is the protocol stream: never a status line


if __name__ == "__main__":
    unittest.main()


class TestGlimmerOptions(unittest.TestCase):
    """The Muse Glimmer CLI's checks that run before any weights load (a config.json alone)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "glimmer"
        self.model.mkdir()
        (self.model / "config.json").write_text(json.dumps(glimmer_config()))
        self.ids = Path(self.tmp.name) / "ids.txt"

    def test_malformed_ids_are_refused(self):
        # a lone "-" once looped forever; words were skipped as separators
        for text in ("1 - 2", "1 2 x 3", "1;2", "-", "5 -1"):
            self.ids.write_text(text)
            r = run("--model", self.model, "--ids", self.ids, timeout=20)
            self.assertEqual(r.returncode, 1, (text, r))
            self.assertTrue("malformed" in r.stderr or "outside the vocabulary" in r.stderr, (text, r.stderr))

    def test_drafting_refuses_prefill_at(self):
        # --prefill-at with a drafter once wrote drafter features past the end of their buffer
        self.ids.write_text("1 2 3, 4\n5")
        r = run("--model", self.model, "--ids", self.ids, "--dflash", self.tmp.name, "--prefill-at", "3000")
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("drafting refuses", r.stderr)


class TestPrivate(unittest.TestCase):
    """serve --private refuses to run with what writes down or prints its computations."""

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            for args, env, what in ((["--dump-dir", d], {}, "--dump-dir"), ([], {"QW_DUMP2": f"{d}/x"}, "QW_DUMP2"),
                                    ([], {"QW_DFTRACE": "1"}, "QW_DFTRACE")):
                for config in ({}, glimmer_config()):  # each engine reads the flags itself
                    (Path(d) / "config.json").write_text(json.dumps(config))
                    r = run("serve", "--model", d, "--private", *args, env=env)
                    self.assertEqual((r.returncode, r.stdout), (1, ""))
                    self.assertIn(what, r.stderr)
