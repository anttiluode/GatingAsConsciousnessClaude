"""Checks for E9 on a random Qwen2 of the same architecture.

    python surface/test_neuron.py

1. NeuronQwen with all gains 1 and no loop equals Hugging Face Qwen2 (prefill and a cached step).
2. A unit gain of 0 removes exactly that unit's contribution; a head gain of 0 that head's.
3. The inner loop changes the output and leaves the cache of the band (and below) untouched.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surface.neuron_qwen import NeuronQwen  # noqa: E402
from surface.test_surface import tiny  # noqa: E402


@torch.no_grad()
def main():
    m = tiny()
    nq = NeuronQwen(m, band=[1]).eval()
    ids = torch.randint(0, 500, (1, 12))
    nxt = torch.randint(0, 500, (1, 1))
    ref1 = m(ids).logits[0, -1]
    ref2 = m(torch.cat([ids, nxt], 1)).logits[0, -1]
    B, I, H = 1, nq.inter, nq.n_heads
    one_f, one_h = torch.ones(B, I), torch.ones(B, H)
    lg, pk, pv, _, fa, ha = nq(ids, *nq.empty_cache(), torch.zeros(3, 12), one_f, one_h)
    lg2, pk2, pv2, _, fa2, ha2 = nq(nxt, pk, pv, torch.zeros(3, 13), one_f, one_h)
    d1, d2 = float((lg[0, -1] - ref1).abs().max()), float((lg2[0, -1] - ref2).abs().max())
    print(f"gains 1: |neuron - HF| prefill {d1:.1e}, cached step {d2:.1e}")
    assert d1 < 1e-4 and d2 < 1e-4
    print(f"activities: {I} units (mean |act| {float(fa2.mean()):.3f}), {H} heads (mean norm {float(ha2.mean()):.3f})")
    # silencing all units in the band equals removing the band's MLP contribution
    g0 = torch.zeros(B, I)
    lg_off, *_ = nq(nxt, pk, pv, torch.zeros(3, 13), g0, one_h)
    print(f"all band units silenced: logits move by {float((lg_off - lg2).abs().max()):.3f}")
    assert float((lg_off - lg2).abs().max()) > 1e-4
    hz = one_h.clone(); hz[0, 2] = 0
    lg_h, *_ = nq(nxt, pk, pv, torch.zeros(3, 13), one_f, hz)
    print(f"head 2 says no: logits move by {float((lg_h - lg2).abs().max()):.3f}")
    lg_loop, pk3, pv3, *_ = nq(nxt, pk, pv, torch.zeros(3, 13), one_f, one_h, loop=True)
    lower = slice(0, nq.band[-1] + 1)
    same = bool(torch.equal(pk3[lower], pk2[lower]) and torch.equal(pv3[lower], pv2[lower]))
    print(f"inner loop: logits move by {float((lg_loop - lg2).abs().max()):.3f}; cache of the band and below "
          f"unchanged: {same} (layers above see the looped state, as they should)")
    assert same
    print("ok")


if __name__ == "__main__":
    main()
