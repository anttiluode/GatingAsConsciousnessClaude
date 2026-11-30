"""Checks for E8 on a random Qwen2 of the same architecture (no download needed).

    python surface/test_surface.py

1. SurfaceQwen with surface = 0 equals Hugging Face Qwen2 (prefill and a cached step),
   for the plain build and the browser build.
2. A large negative surface value on one position removes all attention to it.
3. The field runs and changes the surface.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surface.field import SurfaceField  # noqa: E402
from surface.qwen_surface import SurfaceQwen, generate  # noqa: E402


def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      rope_theta=1e6, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).eval()


@torch.no_grad()
def main():
    m = tiny()
    ids = torch.randint(0, 500, (1, 12))
    nxt = torch.randint(0, 500, (1, 1))
    ref1 = m(ids).logits[0, -1]
    ref2 = m(torch.cat([ids, nxt], 1)).logits[0, -1]
    for web in (False, True):
        sq = SurfaceQwen(m, web=web).eval()
        lg, pk, pv, rec = sq(ids, *sq.empty_cache(), torch.zeros(3, 12))
        lg2, _, _, rec2 = sq(nxt, pk, pv, torch.zeros(3, 13))
        d1, d2 = float((lg[0, -1] - ref1).abs().max()), float((lg2[0, -1] - ref2).abs().max())
        print(f"build {'browser' if web else 'plain  '}: |surface - HF| prefill {d1:.1e}, cached step {d2:.1e}")
        assert d1 < 1e-4 and d2 < 1e-4
    s = torch.zeros(3, 13)
    s[:, 3] = -1e4
    _, _, _, rec3 = sq(nxt, pk, pv, s)
    print(f"attention to position 3: {float(rec2[3]):.3f} -> {float(rec3[3]):.3f} under a large negative surface value")
    assert float(rec3[3]) < 1e-6
    unit_of = [0] * 3 + [u for u in range(1, 7) for _ in range(5)] + [7] * 2
    f = SurfaceField("self")
    f.set_prompt(unit_of, list(range(1, 7)), {10})
    generate(sq, torch.randint(0, 500, (1, len(unit_of))), 40, field=f)
    b = f.bias_per_unit()
    print(f"field after 40 tokens: G {f.G:.2f}, biases {min(b):.2f}..{max(b):.2f}, {len(f.hebb)} Hebbian links")
    assert min(b) < 0
    print("ok")


if __name__ == "__main__":
    main()
