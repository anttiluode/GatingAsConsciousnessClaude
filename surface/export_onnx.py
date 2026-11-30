"""Export Qwen-with-a-surface to ONNX, so the surface runs in the browser (onnxruntime-web,
WebGPU).

    pip install torch transformers onnx onnxscript onnxruntime
    python surface/export_onnx.py --model Qwen/Qwen2.5-0.5B-Instruct --out web_model --q4 \
        --push Aluode/Qwen2.5-0.5B-Instruct-surface      # optional: upload for the page's link

Writes into --out:
    model.onnx (+ model.onnx.data)   full precision, the reference
    model_q4.onnx (+ .data)          with --q4: matrix weights in 4 bits (MatMulNBits, the
                                     operator onnxruntime-web runs on WebGPU)
    surface_model.json               shapes and names the page needs
    tokenizer.json, tokenizer_config.json

Graph inputs:  input_ids [1, q] int64, past_keys / past_values [L, n_kv, T, hd] float32,
               surface [L, T+q] float32
Graph outputs: logits [1, 1, V] (newest position), keys / values [L, n_kv, T+q, hd], received [T+q]

The script checks onnxruntime against PyTorch on a few lengths (including an empty cache)
before it writes anything else, and prints the largest differences.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surface.qwen_surface import SurfaceQwen  # noqa: E402

NAMES_IN = ["input_ids", "past_keys", "past_values", "surface"]
NAMES_OUT = ["logits", "keys", "values", "received"]


def export(sq, path, vocab):
    from torch.export import Dim
    L, nkv, hd = sq.n_layers, sq.n_kv, sq.hd
    ids = torch.randint(0, vocab, (1, 5))
    pk = torch.zeros(L, nkv, 7, hd)
    pv = torch.zeros(L, nkv, 7, hd)
    s = torch.zeros(L, 12)
    torch.onnx.export(sq, (ids, pk, pv, s), path, input_names=NAMES_IN, output_names=NAMES_OUT,
                      dynamic_shapes={"input_ids": {1: Dim.AUTO}, "past_keys": {2: Dim.AUTO},
                                      "past_values": {2: Dim.AUTO}, "surface": {1: Dim.AUTO}},
                      dynamo=True, external_data=True)


def check(sq, path, vocab, tol=1e-3):
    import onnxruntime as ort
    so = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    L, nkv, hd = sq.n_layers, sq.n_kv, sq.hd
    worst = 0.0
    for T, q in [(0, 9), (9, 1), (40, 1), (3, 6)]:
        ids = torch.randint(0, vocab, (1, q))
        pk = 0.1 * torch.randn(L, nkv, T, hd)
        pv = 0.1 * torch.randn(L, nkv, T, hd)
        s = -torch.rand(L, T + q)
        with torch.no_grad():
            ref = sq(ids, pk, pv, s)
        out = so.run(None, {"input_ids": ids.numpy(), "past_keys": pk.numpy(), "past_values": pv.numpy(),
                            "surface": s.numpy()})
        d = [float(np.abs(o - r.numpy()).max()) for o, r in zip(out, ref)]
        print(f"  T={T:>2} q={q}: max |onnx - torch| logits {d[0]:.2e}  keys {d[1]:.2e}  values {d[2]:.2e}  received {d[3]:.2e}")
        worst = max(worst, max(d))
    return worst


def quantize_q4(src, dst, block=32):
    import logging
    logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    m = onnx.load(src)
    q = MatMulNBitsQuantizer(m, block_size=block, is_symmetric=True)
    q.process()
    onnx.save_model(q.model.model, dst, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(dst) + ".data")


def size_mb(path):
    tot = os.path.getsize(path)
    if os.path.exists(path + ".data"):
        tot += os.path.getsize(path + ".data")
    return tot / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="web_model")
    ap.add_argument("--q4", action="store_true",
                    help="browser build: embedding as a matrix product, untied output layer, then 4-bit matrices")
    ap.add_argument("--tiny", action="store_true", help="random tiny Qwen2 (for testing the pipeline)")
    ap.add_argument("--push", metavar="REPO", default=None,
                    help="upload the browser build to this Hugging Face model repo (e.g. "
                         "Aluode/Qwen2.5-0.5B-Instruct-surface); needs `huggingface-cli login`")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM
    if a.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                          rope_theta=1e6, tie_word_embeddings=True)
        hf = Qwen2ForCausalLM(cfg).eval()
    else:
        hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    sq = SurfaceQwen(hf, web=a.q4).eval()
    vocab = hf.config.vocab_size
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.onnx")
    print("exporting", path)
    export(sq, path, vocab)
    print(f"  {size_mb(path):.0f} MB")
    print("checking onnxruntime against torch")
    worst = check(sq, path, vocab)
    meta = dict(model=a.model if not a.tiny else "tiny-random-qwen2", n_layers=sq.n_layers, n_kv_heads=sq.n_kv,
                head_dim=sq.hd, n_heads=sq.n_heads, vocab=vocab, inputs=NAMES_IN, outputs=NAMES_OUT,
                files=["model.onnx"], max_abs_diff_fp32=worst)
    if a.q4:
        qpath = os.path.join(a.out, "model_q4.onnx")
        print("quantizing to 4 bits", qpath)
        quantize_q4(path, qpath)
        print(f"  {size_mb(qpath):.0f} MB")
        meta["files"].append("model_q4.onnx")
        import onnxruntime as ort
        so = ort.InferenceSession(qpath, providers=["CPUExecutionProvider"])
        L, nkv, hd = sq.n_layers, sq.n_kv, sq.hd
        ids = torch.randint(0, vocab, (1, 8))
        with torch.no_grad():
            ref = sq(ids, *sq.empty_cache(), torch.zeros(L, 8))[0][0, -1].numpy()
        out = so.run(None, {"input_ids": ids.numpy(), "past_keys": np.zeros((L, nkv, 0, hd), np.float32),
                            "past_values": np.zeros((L, nkv, 0, hd), np.float32),
                            "surface": np.zeros((L, 8), np.float32)})[0][0, -1]
        c = float(np.corrcoef(out, ref)[0, 1])
        meta["q4_logit_correlation"] = c
        print(f"  4-bit vs full logits, correlation {c:.4f}; same top token: {int(out.argmax()) == int(ref.argmax())}")
    if not a.tiny:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)     # tokenizer.json for the page
    with open(os.path.join(a.out, "surface_model.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, repo_type="model", exist_ok=True)
        keep = ["model_q4.onnx", "model_q4.onnx.data", "surface_model.json", "tokenizer.json", "tokenizer_config.json"]
        api.upload_folder(folder_path=a.out, repo_id=a.push, allow_patterns=keep,
                          commit_message="Qwen with a surface input (GatingAsConsciousnessClaude E8)")
        print(f"uploaded. Page: https://anttiluode.github.io/GatingAsConsciousnessClaude/surface.html?model={a.push}")
    print("done. For the page: load this folder's files from disk, or push it with --push <repo>.")


if __name__ == "__main__":
    main()
