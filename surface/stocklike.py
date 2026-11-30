"""A tiny stand-in for the stock onnx-community Qwen2.5 export, for testing surface/patch.js.

The real onnx-community/Qwen2.5-0.5B-Instruct graph (the one Transformers.js and Astra's
Return Loop load) has the Hugging Face decoder interface:

  inputs   input_ids [1, q], attention_mask [1, T+q], position_ids [1, q],
           past_key_values.{i}.key / .value [1, n_kv, T, hd]
  outputs  logits [1, q, V], present.{i}.key / .value [1, n_kv, T+q, hd]

and plain attention: one Softmax per layer over [1, heads, q, T+q]. This module exports a
random tiny Qwen2 with exactly that interface and that structure, so the browser-side graph
surgery can be checked against SurfaceQwen here, where Hugging Face is out of reach.

    python surface/stocklike.py OUTDIR     # writes model.onnx, model_q4.onnx, config.json, reference.json
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surface.qwen_surface import SurfaceQwen  # noqa: E402


class StockLike(nn.Module):
    def __init__(self, sq):
        super().__init__()
        self.sq = sq

    def forward(self, input_ids, attention_mask, position_ids, *past):
        sq = self.sq
        L = sq.n_layers
        pk = torch.stack([p[0] for p in past[0::2]])
        pv = torch.stack([p[0] for p in past[1::2]])
        K = pk.shape[2] + input_ids.shape[1]
        # same arithmetic as SurfaceQwen with a zero surface, but laid out like the stock graph:
        # positions come from position_ids, padding from attention_mask
        q_len = input_ids.shape[1]
        pos = position_ids[0].float()
        freqs = pos[:, None] * sq.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        qpos = position_ids[0][:, None]
        kpos = torch.arange(K)[None, :]
        causal = torch.where(kpos > qpos, torch.tensor(-1e9), torch.tensor(0.0))
        causal = causal + (1.0 - attention_mask[0].float())[None, :] * -1e9
        h = sq.embed(input_ids)
        rep = sq.n_heads // sq.n_kv
        presents = []
        for li, layer in enumerate(sq.layers):
            at = layer.self_attn
            x = sq._rms(h, layer.input_layernorm.weight)
            qh = at.q_proj(x).view(1, q_len, sq.n_heads, sq.hd).transpose(1, 2)
            kh = at.k_proj(x).view(1, q_len, sq.n_kv, sq.hd).transpose(1, 2)
            vh = at.v_proj(x).view(1, q_len, sq.n_kv, sq.hd).transpose(1, 2)
            qh = qh * cos + sq._rot(qh) * sin
            kh = kh * cos + sq._rot(kh) * sin
            k_all = torch.cat([pk[li:li + 1], kh], dim=2)
            v_all = torch.cat([pv[li:li + 1], vh], dim=2)
            presents += [k_all, v_all]
            scores = torch.matmul(qh, k_all.repeat_interleave(rep, 1).transpose(2, 3)) * sq.hd ** -0.5
            w = torch.softmax(scores + causal[None, None], dim=-1)
            o = torch.matmul(w, v_all.repeat_interleave(rep, 1)).transpose(1, 2).reshape(1, q_len, -1)
            h = h + at.o_proj(o)
            x = sq._rms(h, layer.post_attention_layernorm.weight)
            m = layer.mlp
            h = h + m.down_proj(nn.functional.silu(m.gate_proj(x)) * m.up_proj(x))
        h = sq._rms(h, sq.norm.weight)
        return (sq.lm_head(h), *presents)


def main(out):
    from torch.export import Dim
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      rope_theta=1e6, tie_word_embeddings=True)
    hf = Qwen2ForCausalLM(cfg).eval()
    sq = SurfaceQwen(hf).eval()
    st = StockLike(sq).eval()
    L, nkv, hd = sq.n_layers, sq.n_kv, sq.hd
    os.makedirs(out, exist_ok=True)
    names_in = ["input_ids", "attention_mask", "position_ids"]
    names_out = ["logits"]
    for i in range(L):
        names_in += [f"past_key_values.{i}.key", f"past_key_values.{i}.value"]
        names_out += [f"present.{i}.key", f"present.{i}.value"]
    T0, q0 = 7, 5
    args = (torch.randint(0, 500, (1, q0)), torch.ones(1, T0 + q0, dtype=torch.int64),
            torch.arange(T0, T0 + q0)[None], *[torch.zeros(1, nkv, T0, hd) for _ in range(2 * L)])
    dyn = {"input_ids": {1: Dim.AUTO}, "attention_mask": {1: Dim.AUTO}, "position_ids": {1: Dim.AUTO},
           "past": tuple({2: Dim.AUTO} for _ in range(2 * L))}
    path = os.path.join(out, "model.onnx")
    torch.onnx.export(st, args, path, input_names=names_in, output_names=names_out, dynamic_shapes=dyn,
                      dynamo=True, external_data=False)
    # a 4-bit copy, like model_q4.onnx (single file, weights inside)
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    import logging
    logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)
    qz = MatMulNBitsQuantizer(onnx.load(path), block_size=32, is_symmetric=True)
    qz.process()
    onnx.save_model(qz.model.model, os.path.join(out, "model_q4.onnx"))
    json.dump(dict(num_hidden_layers=L, num_key_value_heads=nkv, num_attention_heads=sq.n_heads,
                   hidden_size=cfg.hidden_size, head_dim=hd, intermediate_size=cfg.intermediate_size), open(os.path.join(out, "config.json"), "w"))
    # reference: SurfaceQwen with a surface, prefill then one step
    torch.manual_seed(1)
    ids = torch.randint(0, 500, (1, 9))
    s1 = -3 * torch.rand(L, 9)
    nxt = torch.randint(0, 500, (1, 1))
    s2 = -3 * torch.rand(L, 10)
    with torch.no_grad():
        lg1, pk, pv, r1 = sq(ids, *sq.empty_cache(), s1)
        lg2, _, _, r2 = sq(nxt, pk, pv, s2)
    json.dump(dict(ids=ids[0].tolist(), nxt=int(nxt), s1=s1.flatten().tolist(), s2=s2.flatten().tolist(),
                   logits1=lg1[0, -1].tolist(), received1=r1.tolist(), logits2=lg2[0, -1].tolist(),
                   received2=r2.tolist()), open(os.path.join(out, "reference.json"), "w"))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
