"""Qwen2 / Qwen2.5 with a surface on its attention: a model input, not a hook.

Antti: "what would be the way to engineer the sort of cortex surface for real to the
attention of the web Qwen." The stock browser Qwen exposes only a 0/1 attention mask, and
its fused attention kernel may ignore holes in it. So this module re-states the Qwen2
forward pass by hand (same weights, same numbers) with two additions that survive export
to ONNX and run in onnxruntime-web on WebGPU:

  input   surface   [L, K]  added to every attention score that points at context
                            position k, in layer l, in every head. Negative = inhibited
                            (tired), positive = opened. K = past length + new tokens.
  output  received  [K]     the attention the newest token gave each position, averaged
                            over heads and layers: the surface's activity.

Everything else is the plain model: tokens and the KV cache in, the next-token logits and
the updated KV cache out. With surface = 0 it reproduces the Hugging Face model exactly (tested in
surface/test_surface.py on a random Qwen2 of the same architecture).

Batch size 1. The KV cache is packed as two tensors, keys and values, each
[L, n_kv_heads, T, head_dim], so the ONNX graph has a fixed, small set of inputs.
"""
import torch
import torch.nn as nn


def _rope_theta(cfg):
    th = getattr(cfg, "rope_theta", None)
    if th is None:
        rp = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        th = rp.get("rope_theta", 10000.0)
    return float(th)


class SurfaceQwen(nn.Module):
    def __init__(self, hf_model, web=False):
        """web=True prepares the export for the browser (see below)."""
        super().__init__()
        cfg = hf_model.config
        core = hf_model.model
        self.web = web
        if web:
            # Browser build. A gather from a 16-bit table needs a GPU feature many WebGPU
            # devices lack, and a 32-bit table is 0.5 GB for Qwen2.5-0.5B. So the lookup is
            # written as one-hot x matrix: an ordinary constant matrix product that the 4-bit
            # quantizer compresses like every other weight. The output layer gets its own copy.
            w = hf_model.lm_head.weight.detach() if hasattr(hf_model, "lm_head") else core.embed_tokens.weight.detach()
            e = core.embed_tokens.weight.detach()
            self.embed = None
            self.emb_lin = nn.Linear(e.shape[0], e.shape[1], bias=False)
            self.emb_lin.weight = nn.Parameter(e.t().contiguous().clone())
            self.lm_head = nn.Linear(w.shape[1], w.shape[0], bias=False)
            self.lm_head.weight = nn.Parameter(w.clone())
            self.register_buffer("vocab_ids", torch.arange(e.shape[0]), persistent=False)
        else:
            self.embed = core.embed_tokens
            self.lm_head = hf_model.lm_head
        self.layers = core.layers
        self.norm = core.norm
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.eps = cfg.rms_norm_eps
        inv = 1.0 / (_rope_theta(cfg) ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        self.register_buffer("inv_freq", inv, persistent=False)

    def _rms(self, x, w):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return w * x32.to(x.dtype)

    @staticmethod
    def _rot(x):
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def forward(self, input_ids, past_keys, past_values, surface):
        """input_ids [1, q]; past_keys/values [L, n_kv, T, hd] (T may be 0); surface [L, T+q].
        Returns logits [1, 1, V] (newest position only), keys/values [L, n_kv, T+q, hd],
        received [T+q]."""
        q_len = input_ids.shape[1]
        T = past_keys.shape[2]
        K = T + q_len
        pos = torch.arange(q_len, device=input_ids.device, dtype=torch.float32) + T
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]          # [1, 1, q, hd]
        qpos = (torch.arange(q_len, device=input_ids.device) + T)[:, None]
        kpos = torch.arange(K, device=input_ids.device)[None, :]
        causal = torch.where(kpos > qpos, torch.tensor(-1e9, device=input_ids.device),
                             torch.tensor(0.0, device=input_ids.device))  # [q, K]
        if self.web:
            h = self.emb_lin((input_ids[..., None] == self.vocab_ids).float())
        else:
            h = self.embed(input_ids)
        new_k, new_v = [], []
        received = torch.zeros(K, device=input_ids.device)
        rep = self.n_heads // self.n_kv
        scale = self.hd ** -0.5
        for li, layer in enumerate(self.layers):
            at = layer.self_attn
            x = self._rms(h, layer.input_layernorm.weight)
            qh = at.q_proj(x).view(1, q_len, self.n_heads, self.hd).transpose(1, 2)
            kh = at.k_proj(x).view(1, q_len, self.n_kv, self.hd).transpose(1, 2)
            vh = at.v_proj(x).view(1, q_len, self.n_kv, self.hd).transpose(1, 2)
            qh = qh * cos + self._rot(qh) * sin
            kh = kh * cos + self._rot(kh) * sin
            k_all = torch.cat([past_keys[li:li + 1], kh], dim=2)            # [1, n_kv, K, hd]
            v_all = torch.cat([past_values[li:li + 1], vh], dim=2)
            new_k.append(k_all[0])
            new_v.append(v_all[0])
            k_rep = k_all.repeat_interleave(rep, dim=1)
            v_rep = v_all.repeat_interleave(rep, dim=1)
            scores = torch.matmul(qh.float(), k_rep.float().transpose(2, 3)) * scale
            scores = scores + causal[None, None] + surface[li][None, None, None, :]
            w = torch.softmax(scores, dim=-1)
            received = received + w[0, :, -1, :].mean(0)
            o = torch.matmul(w.to(v_rep.dtype), v_rep).transpose(1, 2).reshape(1, q_len, -1)
            h = h + at.o_proj(o)
            x = self._rms(h, layer.post_attention_layernorm.weight)
            m = layer.mlp
            h = h + m.down_proj(nn.functional.silu(m.gate_proj(x)) * m.up_proj(x))
        h = self._rms(h[:, -1:], self.norm.weight)       # only the newest position is needed
        logits = self.lm_head(h)
        return logits, torch.stack(new_k), torch.stack(new_v), received / self.n_layers

    def empty_cache(self, device=None, dtype=torch.float32):
        z = torch.zeros(self.n_layers, self.n_kv, 0, self.hd, device=device, dtype=dtype)
        return z, z.clone()


@torch.no_grad()
def generate(sq, input_ids, max_new, field=None, eos_ids=(), on_token=None):
    """Greedy generation. `field` (surface/field.py) supplies the surface before each forward
    pass and is told what each pass attended to and what token came out."""
    dev = input_ids.device
    pk, pv = sq.empty_cache(dev, next(sq.parameters()).dtype)
    ids = input_ids
    out = []
    for step in range(max_new):
        K = pk.shape[2] + ids.shape[1]
        surf = field.surface(K, sq.n_layers, dev) if field is not None else torch.zeros(sq.n_layers, K, device=dev)
        logits, pk, pv, rec = sq(ids, pk, pv, surf)
        nxt = int(logits[0, -1].argmax())
        if field is not None:
            field.observe(rec, nxt)
        out.append(nxt)
        if nxt in eos_ids or (on_token is not None and on_token(nxt, step)):
            break
        ids = torch.tensor([[nxt]], device=dev)
    return out
