#!/usr/bin/env python3
"""Write a small model of random weights, for tests of the engine that need a GPU but no real model.

    python3 tools/synthetic_model.py qwen4|glimmer DIR

Its answers mean nothing, but they are deterministic, and every layer kind runs with the shapes the kernels need. The
tensors share bytes of one random region, so the file stays small (220 MB for qwen4, whose expert shapes are fixed).
Both take images, qwen4 has an MTP head, and DIR/dflash is a DFlash 2 drafter for the model.
"""
import json
import random
import struct
import sys
from pathlib import Path


class Pool:
    """A safetensors file whose tensors lie at random places of a region with their kind of values."""

    def __init__(self, regions):
        self.at, self.data, self.tensors, self.rng = {}, [], {}, random.Random(7)
        end = 0
        for name, b in regions.items():
            b += b"\0" * (-len(b) % 16)
            self.at[name] = (end, len(b))
            self.data.append(b)
            end += len(b)

    def add(self, name, dtype, shape, region):
        n = {"U32": 4, "U8": 1, "BF16": 2, "F16": 2}[dtype]
        for d in shape:
            n *= d
        start, size = self.at[region]
        o = start + self.rng.randrange((size - n) // 16 + 1) * 16
        self.tensors[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [o, o + n]}

    def write(self, path):
        h = json.dumps(self.tensors).encode()
        h += b" " * (-(len(h) + 8) % 16)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h)
            for b in self.data:
                f.write(b)


def bf16(x):
    return struct.pack("<f", x)[2:]


def write_config(out, config):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1))


def small_values(rng, n):
    return b"".join(bf16(rng.gauss(0, 0.05)) for _ in range(4096)) * (n // 4096 + 1)


def qwen4(out):
    layers, hid, vocab = [f"{k}_attention" for k in ("linear", "full", "linear", "linear", "full", "linear")], 2048, 65536
    rng = random.Random(1)
    step = 0.004
    p = Pool({"codes": rng.randbytes(144 << 20), "scale": bf16(step) * (5 << 20), "bias": bf16(-7.5 * step) * (5 << 20),
              "small": small_values(rng, 22 << 20)})

    def mat(name, *rows, k=hid):
        p.add(name + ".weight", "U32", (*rows, k // 8), "codes")
        p.add(name + ".scales", "BF16", (*rows, k // 64), "scale")
        p.add(name + ".biases", "BF16", (*rows, k // 64), "bias")

    def vec(name, *shape):
        p.add(name, "BF16", shape, "small")

    def mixer(name, down):
        mat(name + ".input_mix_weight_down", down, k=4 * hid)
        mat(name + ".input_mix_weight_up", 4 * hid, k=256)
        vec(name + ".hc_norm.weight", 4 * hid)

    mat("model.embed_tokens", vocab)
    mat("lm_head", vocab)
    mixer("model.hyper_connection_mixer", 256)
    blocks = [(f"model.layers.{i}.", kind) for i, kind in enumerate(layers)] + [("mtp.layers.0.", "full_attention")]
    for b, kind in blocks:
        mixer(b + "attn_hyper_connection", 260)
        mixer(b + "mlp_hyper_connection", 260)
        if kind == "linear_attention":
            a = b + "linear_attn."
            for name, rows in (("in_proj_qkv", 8192), ("in_proj_z", 4096), ("in_proj_b", 32), ("in_proj_a", 32)):
                mat(a + name, rows)
            mat(a + "out_proj", hid, k=4096)
            for name, shape in (("norm.weight", (128,)), ("conv1d.weight", (8192, 4, 1)), ("A_log", (32,)), ("dt_bias", (32,))):
                vec(a + name, *shape)
        else:
            a = b + "self_attn."
            for name, rows in (("q_proj", 8192), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)):
                mat(a + name, rows)
            mat(a + "o_proj", hid, k=4096)
            for name, n in (("q_norm", 256), ("k_norm", 256), ("indexer.q_layernorm", 128), ("indexer.k_layernorm", 128)):
                vec(a + name + ".weight", n)
        m = b + "mlp."
        mat(m + "gate", 256)
        mat(m + "shared_expert_gate", 1)
        for e, lead in (("switch_mlp.", (256,)), ("shared_expert.", ())):
            mat(m + e + "gate_proj", *lead, 512)
            mat(m + e + "up_proj", *lead, 512)
            mat(m + e + "down_proj", *lead, hid, k=512)
    e = "model.layers.0.ple."
    mat(e + "key_proj", 4 * hid)
    mat(e + "value_proj", hid)
    for name in ("norm_key", "norm_query", "norm_conv"):
        vec(e + name + ".weight", 4 * hid)
    vec(e + "conv1d.weight", 4 * hid, 4, 1)
    base = prime = 1000
    prime -= 1
    for h in range(16):  # the engine's table sizes: the next primes from ngram_vocab_size_base on
        prime += 1
        while any(prime % d == 0 for d in range(2, int(prime ** 0.5) + 1)):
            prime += 1
        mat(e + f"ple_embedding.ngram_embedding.{h}", prime, k=128)
    mat("mtp.fc_embedding", hid)
    mat("mtp.fc_hidden", hid)
    vec("mtp.pre_fc_norm_embedding.weight", hid)
    vec("mtp.pre_fc_norm_hidden.weight", 4 * hid)
    mixer("mtp.hyper_connection_mixer", 256)
    vh, wide = 1152, 4608  # the vision tower: one block, and the merger of 4 patches

    def layer(name, rows, k):
        vec(name + ".weight", rows, k)
        vec(name + ".bias", rows)

    def norm(name, n):
        vec(name + ".weight", n)
        vec(name + ".bias", n)

    v = "vision_tower."
    layer(v + "patch_embed.proj", vh, 3 * 2 * 16 * 16)
    vec(v + "pos_embed.weight", 16 * 16, vh)
    for name in ("norm1", "norm2"):
        norm(f"{v}blocks.0.{name}", vh)
    for name, rows, k in (("attn.qkv", 3 * vh, vh), ("attn.proj", vh, vh), ("mlp.linear_fc1", 1024, vh), ("mlp.linear_fc2", vh, 1024)):
        layer(f"{v}blocks.0.{name}", rows, k)
    norm(v + "merger.norm", vh)
    layer(v + "merger.linear_fc1", wide, wide)
    layer(v + "merger.linear_fc2", hid, wide)
    p.write(out / "model.safetensors")
    qwen4_drafter(out / "dflash", hid)
    text = {"num_hidden_layers": len(layers), "layer_types": layers, "hidden_size": hid,
            "vocab_size": vocab, "hc_count": 4, "hc_lowrank": 256, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "indexer_n_heads": 4,
            "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_budget": 2048,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                                "mrope_section": [11, 11, 10]},
            "rms_norm_eps": 1e-6, "ple_layer_ids": [1], "ngram_size": 3,
            "heads_per_ngram": 8, "ple_conv_kernel_size": 4, "ngram_vocab_size_base": base, "eos_token_id": 1}
    write_config(out, {"model_type": "qwen4_exp", "text_config": text, "image_token_id": 5, "vision_config": {
        "depth": 1, "hidden_size": vh, "num_heads": 16, "intermediate_size": 1024, "out_hidden_size": hid, "patch_size": 16,
        "spatial_merge_size": 2, "num_position_embeddings": 16 * 16, "temporal_patch_size": 2, "in_channels": 3,
        "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []}})


def drafter_layers(p, layers, hid, linear, conv):
    """What the layers of both DFlash 2 drafters have besides their linear layers."""
    for i in range(layers):
        b = f"layers.{i}."
        linear(b)
        for name in ("attention_conv", "mlp_conv"):
            p.add(b + name + ".kernel_projection.weight", "BF16", (conv, hid), "small")
            p.add(b + name + ".base_kernel", "BF16", (4, hid), "small")
        for name, n in (("input_layernorm", hid), ("post_attention_layernorm", hid), ("self_attn.q_norm", 128), ("self_attn.k_norm", 128)):
            p.add(f"{b}{name}.weight", "BF16", (n,), "ones")
    for name in ("norm", "hidden_norm"):
        p.add(name + ".weight", "BF16", (hid,), "ones")


def qwen4_drafter(out, hid):
    ff = 6144
    p = Pool({"small": small_values(random.Random(2), 21 << 20), "ones": bf16(1.0) * hid})

    def linear(b):
        for name, rows, k in (("self_attn.q_proj", hid, hid), ("self_attn.k_proj", 256, hid), ("self_attn.v_proj", 256, hid),
                              ("self_attn.o_proj", hid, hid), ("mlp.gate_proj", ff, hid), ("mlp.up_proj", ff, hid), ("mlp.down_proj", hid, ff)):
            p.add(f"{b}{name}.weight", "BF16", (rows, k), "small")

    p.add("fc.weight", "BF16", (hid, 5 * hid), "small")
    drafter_layers(p, 5, hid, linear, 512)
    write_config(out, {"architectures": ["DFlash2DraftModel"], "hidden_size": hid, "num_attention_heads": 16,
                       "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": ff, "num_hidden_layers": 5,
                       "sliding_window": 2048, "rms_norm_eps": 1e-6, "rope_theta": 1e7,
                       "dflash_config": {"block_size": 8, "mask_token_id": 3, "target_layer_ids": [0, 1, 2, 3, 4],
                                         "conv_kernel_size": 2, "conv_group_size": 16}})
    p.write(out / "model.safetensors")


def glimmer(out):
    kinds, hid, ff, vocab = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"], 512, 1024, 65536
    rng = random.Random(1)
    half = struct.Struct("<e").pack

    def pool():
        return Pool({"codes": rng.randbytes(20 << 20), "scale": half(0.008) * (1 << 18), "offset": half(-7.5) * (1 << 18),
                     "small": small_values(rng, 17 << 20), "ones": bf16(1.0) * hid})

    def mat(name, rows, k):
        p.add(name + ".weight_packed", "U8", (rows, k // 2), "codes")
        p.add(name + ".weight_scale", "F16", (rows, k // 256), "scale")
        p.add(name + ".weight_offset", "F16", (rows, k // 256), "offset")

    p = pool()
    t = "model.language_model."
    mat(t + "embed_tokens", vocab, hid)
    mat("lm_head", vocab, hid)
    p.add(t + "norm.weight", "BF16", (hid,), "ones")
    for i in range(len(kinds)):
        b = f"{t}layers.{i}."
        for name, rows in (("q_proj", 1024), ("k_proj", 128), ("v_proj", 128), ("gate_proj", 1024)):
            mat(b + "self_attn." + name, rows, hid)
        mat(b + "self_attn.o_proj", hid, 1024)
        mat(b + "mlp.gate_proj", ff, hid)
        mat(b + "mlp.up_proj", ff, hid)
        mat(b + "mlp.down_proj", hid, ff)
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            p.add(f"{b}{name}_layernorm.weight", "BF16", (hid,), "small")
    vh, side = 256, 8  # the vision tower: a windowed layer and a full one, and the adapter
    v = "model.vision_tower."

    def layer(name, rows, k, bias=True):
        p.add(name + ".weight", "BF16", (rows, k), "small")
        if bias:
            p.add(name + ".bias", "BF16", (rows,), "small")

    layer(v + "patch_embedder.patch_embedding", vh, 3 * 2 * 14 * 14, bias=False)
    p.add(v + "patch_embedder.position_embedding_table.weight", "BF16", (side * side, vh), "small")
    for name in ("ln_pre", "ln_post", *(f"layers.{i}.norm{k}" for i in range(2) for k in (1, 2))):
        p.add(f"{v}{name}.weight", "BF16", (vh,), "ones")
        p.add(f"{v}{name}.bias", "BF16", (vh,), "small")
    for i in range(2):
        for name, rows, k in (("attn.q_proj", vh, vh), ("attn.k_proj", vh, vh), ("attn.v_proj", vh, vh), ("attn.proj", vh, vh),
                              ("mlp.fc1", 512, vh), ("mlp.fc2", vh, 512)):
            layer(f"{v}layers.{i}.{name}", rows, k)
    layer("model.vision_adapter.fc1", 512, 4 * vh, bias=False)
    layer("model.vision_adapter.fc2", 512, 512, bias=False)
    layer("model.vision_projection", hid, 512, bias=False)
    p.write(out / "model.safetensors")
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model.safetensors" for n in p.tensors}}))

    p = pool()  # the drafter
    taps = [0, 2]

    def linear(b):
        for name, rows, k in (("self_attn.q_proj", 512, hid), ("self_attn.k_proj", 128, hid), ("self_attn.v_proj", 128, hid),
                              ("self_attn.o_proj", hid, 512), ("mlp.gate_proj", ff, hid), ("mlp.up_proj", ff, hid), ("mlp.down_proj", hid, ff)):
            mat(b + name, rows, k)

    mat("fc", hid, len(taps) * hid)
    drafter_layers(p, 2, hid, linear, 4 * hid // 16)
    p.add("candidate_selector.hidden_projection.weight", "BF16", (256, hid), "small")
    for name in ("predecessor", "successor"):
        p.add(f"candidate_selector.{name}_codebook", "BF16", (vocab, 256), "small")
    quantization = {"quant_method": "fractional_q4", "group_size": 256}
    write_config(out / "dflash", {
        "architectures": ["DFlash2DraftModel"], "hidden_size": hid, "vocab_size": vocab, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": ff, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 10000.0}, "sliding_window": 512, "is_causal": False, "quantization_config": quantization,
        "dflash_config": {"block_size": 8, "mask_token_id": 3, "conv_kernel_size": 2, "conv_group_size": 16,
                          "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": taps}})
    p.write(out / "dflash/model.safetensors")
    write_config(out, {
        "model_type": "muse_glimmer", "quantization_config": quantization, "image_token_id": 5,
        "projector_hidden_size": 512, "projector_hidden_act": "gelu", "out_hidden_size": 4 * vh,
        "vision_config": {"num_hidden_layers": 2, "layer_types": ["window_attention", "full_attention"], "hidden_size": vh,
                          "num_attention_heads": 4, "intermediate_size": 512, "patch_size": 14, "merge_size": 2,
                          "pos_emb_height": side, "pos_emb_width": side, "patch_temporal": 2, "hidden_act": "gelu",
                          "layer_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 10000.0}, "use_ij_pos_encoding": True},
        "text_config": {"num_hidden_layers": len(kinds), "layer_types": kinds, "hidden_size": hid,
                        "intermediate_size": ff, "num_attention_heads": 8, "num_key_value_heads": 1, "head_dim": 128,
                        "vocab_size": vocab, "sliding_window": 2048, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-5,
                        "qk_scale_factor": 1.5, "output_multiplier": 0.5, "final_logit_softcapping": 30.0,
                        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                        "layer_rope_theta": [0 if k == "full_attention" else 10000.0 for k in kinds],
                        "bos_token_id": 2, "eos_token_id": 1}})


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("qwen4", "glimmer"):
        sys.exit(__doc__)
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    {"qwen4": qwen4, "glimmer": glimmer}[sys.argv[1]](out)
