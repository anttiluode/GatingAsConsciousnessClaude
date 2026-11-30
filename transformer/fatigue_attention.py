"""Attention fatigue with one global gain, for any Hugging Face causal LM that uses the
attention interface (Qwen2/Qwen3/Llama/...).

As the model writes, every context position j accumulates fatigue from the attention it has
already received (from the newest query position, averaged over all heads and layers):

    f_j  <-  decay * f_j  +  attention_received_j

On every later step, each attention score to position j gets   - G * f_j   in every head and
layer. G is the one global knob (Antti/Astra's "how much local fatigue counts"). G can be
fixed, or set by a loop: G rises while the output stops making progress.

Usage
    from transformer.fatigue_attention import install, STATE
    install()                                   # registers attn_implementation "fatigue"
    model.set_attn_implementation("fatigue")    # or load with attn_implementation="fatigue"
    STATE.reset(G=1.0, decay=0.9)               # before each generation
    ... generate token by token, calling STATE.step_end() after each forward pass

Prior art: coverage models in machine translation (Tu et al. 2016; See et al. 2017) penalise
attending again to what was already covered, but they are trained in. This is an inference-time
intervention on a frozen model, with a single global gain.
"""
import torch


class FatigueState:
    def __init__(self):
        self.reset()

    def reset(self, G=0.0, decay=0.9, enabled=True, only_first=None, span=None):
        self.G = G
        self.decay = decay
        self.enabled = enabled
        self.fat = None          # (kv_len,) fatigue per position
        self._acc = None         # attention received this step, summed over layer calls
        self._calls = 0
        self.only_first = only_first  # if set, fatigue applies only to positions < only_first (e.g. the prompt)
        self.span = span              # or (start, end): fatigue applies only inside this span (e.g. the list)

    def bias(self, k_len, device, dtype):
        if not self.enabled or self.fat is None or self.G == 0:
            return None
        f = torch.zeros(k_len, device=device, dtype=torch.float32)
        n = min(k_len, self.fat.shape[0])
        f[:n] = self.fat[:n].to(device)
        if self.only_first is not None:
            f[self.only_first:] = 0
        if self.span is not None:
            f[: self.span[0]] = 0
            f[self.span[1]:] = 0
        return (-self.G * f).to(dtype)

    def record(self, last_row):
        """last_row: (batch, heads, k_len) attention of the newest query position."""
        a = last_row.float().mean(dim=(0, 1)).detach()
        if self._acc is None or self._acc.shape[0] != a.shape[0]:
            self._acc = torch.zeros_like(a) if self._acc is None else torch.cat(
                [self._acc, torch.zeros(a.shape[0] - self._acc.shape[0], device=a.device)])
        self._acc = self._acc + a
        self._calls += 1

    def step_end(self):
        """Call once after each forward pass (prefill or one generated token)."""
        if self._acc is None:
            return
        received = self._acc / max(1, self._calls)
        if self.fat is None:
            self.fat = torch.zeros_like(received)
        if self.fat.shape[0] < received.shape[0]:
            self.fat = torch.cat([self.fat, torch.zeros(received.shape[0] - self.fat.shape[0],
                                                        device=self.fat.device)])
        self.fat = self.decay * self.fat + received
        self._acc, self._calls = None, 0


STATE = FatigueState()


def _repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def fatigue_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Eager attention plus the fatigue bias. query: (b, h, q, d); key/value: (b, h_kv, k, d)."""
    n_rep = getattr(module, "num_key_value_groups", 1)
    key = _repeat_kv(key, n_rep)
    value = _repeat_kv(value, n_rep)
    if scaling is None:
        scaling = getattr(module, "scaling", query.shape[-1] ** -0.5)
    scores = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, : key.shape[-2]]
    elif query.shape[-2] > 1:
        # a custom attention function may be handed no mask: apply causality ourselves
        q_len, k_len = query.shape[-2], key.shape[-2]
        qpos = torch.arange(k_len - q_len, k_len, device=scores.device)[:, None]
        kpos = torch.arange(k_len, device=scores.device)[None, :]
        scores = scores.masked_fill(kpos > qpos, torch.finfo(scores.dtype).min)
    b = STATE.bias(key.shape[-2], scores.device, scores.dtype)
    if b is not None:
        scores = scores + b
    weights = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    if STATE.enabled:
        STATE.record(weights[:, :, -1, :])
    out = torch.matmul(weights, value).transpose(1, 2).contiguous()
    return out, weights


def install():
    from transformers import AttentionInterface
    AttentionInterface.register("fatigue", fatigue_attention)


@torch.no_grad()
def generate(model, input_ids, max_new_tokens, eos_id=None, on_token=None, logit_bias=None):
    """Greedy generation with the fatigue state updated after every forward pass.
    on_token(token_id, step) may change STATE.G (the adaptive loop) and may return True to stop.
    logit_bias(logits) -> logits lets fatigue act on the output instead (a frequency penalty)."""
    out = model(input_ids=input_ids, use_cache=True)
    STATE.step_end()
    past = out.past_key_values
    tokens = []
    for step in range(max_new_tokens):
        lg = out.logits[0, -1]
        if logit_bias is not None:
            lg = logit_bias(lg)
        nxt = int(lg.argmax())
        tokens.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
        if on_token is not None and on_token(nxt, step):
            break
        out = model(input_ids=torch.tensor([[nxt]], device=input_ids.device), past_key_values=past, use_cache=True)
        STATE.step_end()
        past = out.past_key_values
    return tokens
