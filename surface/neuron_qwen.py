"""E9 · Qwen with a surface of neurons, not words.

Antti: "we are not talking about blocking words at the top. We are talking about blocking
neurons, and LLMs have those too. This surface then is neurons, not words." And: "attention is
the column, output is the yes / no."

In a band of middle layers this forward pass takes two gain inputs and reports two activities:

  ffn_gain  [B, I]  multiplies each feed-forward unit's activation (silu(gate) * up) before it
                    is mixed back (down_proj). 1 = untouched, 0 = silenced, >1 = more excitable.
                    These are the "neurons" (I = 4864 per layer in Qwen2.5-0.5B).
  head_gain [B, H]  multiplies each attention head's output before o_proj. 0 = that head says no
                    this step. The heads are where context enters a position, the closest thing a
                    transformer has to the apical tuft, where Martinotti cells inhibit.
  ffn_act   [B, I]  |activation| of every unit at the newest position
  head_act  [B, H]  output norm of every head at the newest position

and one switch:

  loop      when true, the band runs a second time on the newest position before the upper
            layers see it: one inner pass, no token written in between. Its attention reads the
            cached past plus this position's own pass-2 keys; the band's cache keeps pass-1 keys
            (layers above the band see, and cache, the looped state).

B is the number of layers in the band. With every gain 1 and no loop the model is plain Qwen
(checked in surface/test_neuron.py). The surface on attention positions from E8 stays available.
"""
import torch
import torch.nn as nn

from surface.qwen_surface import SurfaceQwen


class NeuronQwen(SurfaceQwen):
    def __init__(self, hf_model, band=None, web=False):
        super().__init__(hf_model, web=web)
        L = self.n_layers
        self.band = list(band) if band is not None else list(range(L * 3 // 8, L * 5 // 8 + (1 if L > 3 else 0)))
        if not self.band:
            self.band = [L // 2]
        self.inter = hf_model.config.intermediate_size

    def _layer(self, li, layer, h, past_k, past_v, cos, sin, causal, surf_row, fg, hg, received, store):
        """One transformer block. fg/hg: unit and head gains (None = 1). Returns new h and the
        activities of the newest position."""
        q_len = h.shape[1]
        at = layer.self_attn
        x = self._rms(h, layer.input_layernorm.weight)
        qh = at.q_proj(x).view(1, q_len, self.n_heads, self.hd).transpose(1, 2)
        kh = at.k_proj(x).view(1, q_len, self.n_kv, self.hd).transpose(1, 2)
        vh = at.v_proj(x).view(1, q_len, self.n_kv, self.hd).transpose(1, 2)
        qh = qh * cos + self._rot(qh) * sin
        kh = kh * cos + self._rot(kh) * sin
        k_all = torch.cat([past_k, kh], dim=2)
        v_all = torch.cat([past_v, vh], dim=2)
        if store is not None:
            store[0].append(k_all[0])
            store[1].append(v_all[0])
        rep = self.n_heads // self.n_kv
        scores = torch.matmul(qh.float(), k_all.repeat_interleave(rep, 1).float().transpose(2, 3)) * self.hd ** -0.5
        scores = scores + causal[None, None] + surf_row[None, None, None, :]
        w = torch.softmax(scores, dim=-1)
        if received is not None:
            received += w[0, :, -1, :].mean(0)
        o = torch.matmul(w.to(v_all.dtype), v_all.repeat_interleave(rep, 1))          # [1, H, q, hd]
        head_act = o[0, :, -1, :].float().norm(dim=-1)                                 # [H]
        if hg is not None:
            o = o * hg.to(o.dtype)[None, :, None, None]
        o = o.transpose(1, 2).reshape(1, q_len, -1)
        h = h + at.o_proj(o)
        x = self._rms(h, layer.post_attention_layernorm.weight)
        m = layer.mlp
        act = nn.functional.silu(m.gate_proj(x)) * m.up_proj(x)                         # [1, q, I]
        ffn_act = act[0, -1].float().abs()
        if fg is not None:
            act = act * fg.to(act.dtype)[None, None, :]
        h = h + m.down_proj(act)
        return h, ffn_act, head_act

    def forward(self, input_ids, past_keys, past_values, surface, ffn_gain=None, head_gain=None, loop=False):
        q_len = input_ids.shape[1]
        T = past_keys.shape[2]
        K = T + q_len
        dev = input_ids.device
        pos = torch.arange(q_len, device=dev, dtype=torch.float32) + T
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        qpos = (torch.arange(q_len, device=dev) + T)[:, None]
        kpos = torch.arange(K, device=dev)[None, :]
        causal = torch.where(kpos > qpos, torch.tensor(-1e9, device=dev), torch.tensor(0.0, device=dev))
        if self.web:
            h = self.emb_lin((input_ids[..., None] == self.vocab_ids).float())
        else:
            h = self.embed(input_ids)
        new_k, new_v = [], []
        received = torch.zeros(K, device=dev)
        B, I = len(self.band), self.inter
        ffn_act = torch.zeros(B, I, device=dev)
        head_act = torch.zeros(B, self.n_heads, device=dev)
        bidx = {li: bi for bi, li in enumerate(self.band)}
        last_band = self.band[-1]
        for li, layer in enumerate(self.layers):
            bi = bidx.get(li)
            fg = ffn_gain[bi] if (bi is not None and ffn_gain is not None) else None
            hg = head_gain[bi] if (bi is not None and head_gain is not None) else None
            h, fa, ha = self._layer(li, layer, h, past_keys[li:li + 1], past_values[li:li + 1], cos, sin,
                                    causal, surface[li], fg, hg, received, (new_k, new_v))
            if bi is not None:
                ffn_act[bi], head_act[bi] = fa, ha
            if loop and li == last_band and q_len == 1:
                # the inner pass: the band again, on this position, nothing written to the cache
                for lj in self.band:
                    bj = bidx[lj]
                    fg2 = ffn_gain[bj] if ffn_gain is not None else None
                    hg2 = head_gain[bj] if head_gain is not None else None
                    h, _, _ = self._layer(lj, self.layers[lj], h, past_keys[lj:lj + 1], past_values[lj:lj + 1],
                                          cos, sin, causal, surface[lj], fg2, hg2, None, None)
        h = self._rms(h[:, -1:], self.norm.weight)
        logits = self.lm_head(h)
        return logits, torch.stack(new_k), torch.stack(new_v), received / self.n_layers, ffn_act, head_act


@torch.no_grad()
def generate_neuron(nq, input_ids, max_new, nfield=None, tfield=None, eos_ids=(), on_token=None):
    """Greedy generation with the neuron field (units, heads, inner loop) and, optionally, the E8
    token field on attention positions."""
    import numpy as np
    dev = input_ids.device
    pk, pv = nq.empty_cache(dev, next(nq.parameters()).dtype)
    ids, out = input_ids, []
    B, I, H = len(nq.band), nq.inter, nq.n_heads
    for step in range(max_new):
        K = pk.shape[2] + ids.shape[1]
        surf = tfield.surface(K, nq.n_layers, dev) if tfield is not None else torch.zeros(nq.n_layers, K, device=dev)
        if nfield is not None:
            fg, hg, loop = nfield.gains()
            fg = torch.as_tensor(np.asarray(fg, dtype=np.float32), device=dev)
            hg = torch.as_tensor(np.asarray(hg, dtype=np.float32), device=dev)
        else:
            fg = hg = None
            loop = False
        logits, pk, pv, rec, fa, ha = nq(ids, pk, pv, surf, fg, hg, loop=loop)
        nxt = int(logits[0, -1].argmax())
        if nfield is not None:
            nfield.observe(fa.cpu().numpy(), ha.cpu().numpy(), nxt)
        if tfield is not None:
            tfield.observe(rec, nxt)
        out.append(nxt)
        if nxt in eos_ids or (on_token is not None and on_token(nxt, step)):
            break
        ids = torch.tensor([[nxt]], device=dev)
    return out
