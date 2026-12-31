"""Write a tiny random `qwen35` GGUF and a prompt for it, for llama_trace.

    python make_tiny_qwen35.py <llama.cpp b11606>/gguf-py <out folder> [experts]

With `experts` it is a `qwen35moe`: six experts, two a token, and a shared one.

Random weights say nothing, but llama.cpp computes them as it would a real model's. The
sizes are all different where the format lets them be, so that a mix-up shows: three
value heads to a key head, which Qwen3.5-2B does not have (16 to 16), and an output
matrix of its own, which it does not have either.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402

out = pathlib.Path(sys.argv[2])
EXPERTS = len(sys.argv) > 3 and sys.argv[3] == "experts"
ARCH = "qwen35moe" if EXPERTS else "qwen35"
rng = np.random.default_rng(36 if EXPERTS else 35)
LAYERS, WIDTH, FFN, VOCAB = 5, 16, 24, 64
HEADS, KV_HEADS, HEAD = 4, 2, 12
KEY_HEADS, VALUE_HEADS, STATE, KERNEL = 2, 6, 4, 4
CHANNELS = (2 * KEY_HEADS + VALUE_HEADS) * STATE

COUNT, USED, EXPERT_FFN, SHARED_FFN = 6, 2, 20, 28

w = gguf.GGUFWriter(out / "model.gguf", ARCH)
w.add_context_length(256)
w.add_block_count(LAYERS)
w.add_embedding_length(WIDTH)
if EXPERTS:
    w.add_expert_count(COUNT)
    w.add_expert_used_count(USED)
    w.add_expert_feed_forward_length(EXPERT_FFN)
    w.add_expert_shared_feed_forward_length(SHARED_FFN)
else:
    w.add_feed_forward_length(FFN)
w.add_head_count(HEADS)
w.add_head_count_kv(KV_HEADS)
w.add_key_length(HEAD)
w.add_value_length(HEAD)
w.add_layer_norm_rms_eps(1e-6)
w.add_rope_freq_base(10000.0)
w.add_rope_dimension_count(8)
w.add_array(f"{ARCH}.rope.dimension_sections", [2, 1, 1, 0])
w.add_uint32(f"{ARCH}.full_attention_interval", 4)
w.add_uint32(f"{ARCH}.ssm.conv_kernel", KERNEL)
w.add_uint32(f"{ARCH}.ssm.state_size", STATE)
w.add_uint32(f"{ARCH}.ssm.group_count", KEY_HEADS)
w.add_uint32(f"{ARCH}.ssm.time_step_rank", VALUE_HEADS)
w.add_uint32(f"{ARCH}.ssm.inner_size", VALUE_HEADS * STATE)
w.add_uint32(f"{ARCH}.vocab_size", VOCAB)
w.add_string("tokenizer.ggml.model", "none")


def matrix(name, inputs, outputs):
    values = rng.normal(0, 1.5 / np.sqrt(inputs), (outputs, inputs))
    w.add_tensor(name + ".weight", values.astype(np.float32))


def matrices(name, inputs, outputs):
    values = rng.normal(0, 1.5 / np.sqrt(inputs), (COUNT, outputs, inputs))
    w.add_tensor(name + ".weight", values.astype(np.float32))


def vector(name, *shape, around=1.0):
    w.add_tensor(name, (around + rng.normal(0, 0.3, shape)).astype(np.float32))


matrix("token_embd", WIDTH, VOCAB)
matrix("output", WIDTH, VOCAB)
vector("output_norm.weight", WIDTH)
for layer in range(LAYERS):
    b = f"blk.{layer}."
    vector(b + "attn_norm.weight", WIDTH)
    vector(b + "post_attention_norm.weight", WIDTH)
    if EXPERTS:
        matrix(b + "ffn_gate_inp", WIDTH, COUNT)
        matrices(b + "ffn_gate_exps", WIDTH, EXPERT_FFN)
        matrices(b + "ffn_up_exps", WIDTH, EXPERT_FFN)
        matrices(b + "ffn_down_exps", EXPERT_FFN, WIDTH)
        vector(b + "ffn_gate_inp_shexp.weight", WIDTH, around=0.0)
        matrix(b + "ffn_gate_shexp", WIDTH, SHARED_FFN)
        matrix(b + "ffn_up_shexp", WIDTH, SHARED_FFN)
        matrix(b + "ffn_down_shexp", SHARED_FFN, WIDTH)
    else:
        matrix(b + "ffn_gate", WIDTH, FFN)
        matrix(b + "ffn_up", WIDTH, FFN)
        matrix(b + "ffn_down", FFN, WIDTH)
    if layer % 4 == 3:
        matrix(b + "attn_q", WIDTH, 2 * HEADS * HEAD)
        matrix(b + "attn_k", WIDTH, KV_HEADS * HEAD)
        matrix(b + "attn_v", WIDTH, KV_HEADS * HEAD)
        matrix(b + "attn_output", HEADS * HEAD, WIDTH)
        vector(b + "attn_q_norm.weight", HEAD)
        vector(b + "attn_k_norm.weight", HEAD)
    else:
        matrix(b + "attn_qkv", WIDTH, CHANNELS)
        matrix(b + "attn_gate", WIDTH, VALUE_HEADS * STATE)
        matrix(b + "ssm_alpha", WIDTH, VALUE_HEADS)
        matrix(b + "ssm_beta", WIDTH, VALUE_HEADS)
        matrix(b + "ssm_out", VALUE_HEADS * STATE, WIDTH)
        vector(b + "ssm_conv1d.weight", CHANNELS, KERNEL, around=0.2)
        vector(b + "ssm_dt.bias", VALUE_HEADS, around=-2.0)
        vector(b + "ssm_a", VALUE_HEADS, around=-1.0)
        vector(b + "ssm_norm.weight", STATE)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
rng.integers(0, VOCAB, 40).astype(np.uint32).tofile(out / "prompt.u32")
