"""E9 · The neuron field: tiredness of units and heads inside Qwen, not of words.

Every generated token, the model reports how strongly each feed-forward unit in the band fired
(ffn_act) and how strongly each attention head spoke (head_act), both at the newest position.
The field turns that history into next token's gains (surface/neuron_qwen.py).

Units ("neurons that fired are tired, neurons that stayed quiet are weighted more"):
  a_u   activity relative to the unit's own running average (so loud and quiet units are fair)
  s_u   facilitation: s <- lam * s + min(a, a_clip). Like the pyramidal-to-Martinotti
        synapse, a single burst does little (it is clipped); sustained firing builds up.
  f_u   fatigue: f <- f * exp(-1/tau) + max(0, s - theta). Recruited only past a threshold:
        with lam = 0.7, steady firing at the unit's own average gives s = 3.3, so theta = 5
        means "sustained at 1.5x its usual level". Ordinary activity costs nothing.
  q_u   quiet time: steps in a row with a < quiet. Long-silent units get up to (1 + beta) gain.
  gain  exp(-G * f) * (1 + beta * (1 - exp(-q / tau_q))), at most g_max

Heads (Martinotti: "a real gate can say no"):
  b_h   output norm relative to the head's running average; S_h <- lam_h * S_h + b_h
  once S_h passes theta_h the head is clamped to 0 for clamp_k tokens, then refractory for
  refr tokens (it cannot be clamped again), then S_h starts over.

Global, with the safe sign (E5, E6, and E8's real run in the browser):
  rep   recent share of tokens that repeat a 4-gram seen in the last 64 tokens (not the
        whole conversation: an assistant's stock phrases would make everything look stale)
  stuck -> the neuron side lets go harder:     G_eff = G * min(2, exp(kappa * (rep - rep0)))
        -> the attention side clamps less:     theta_eff = theta_h * exp(kappa_h * (rep - rep0))
  (E8 did the opposite on attention and ran away into "wonder wonder wonder".)

The inner loop: when any head is clamped this token (the gate is saying no), the band runs once
more before the token is chosen, if the mode asks for it.

Modes
  off       plain Qwen
  neuron    unit fatigue and quiet boost only, fixed G
  full      units + head clamps + global
  full_loop full, plus the inner pass whenever a head is clamped
  shuffled  full, but each layer's unit gains (and head gains) are permuted by a fixed random
            permutation: the same values, given to the wrong units (Astra's control)
  yoked     replays the gain sequence recorded in another run
Ported line for line to surface/neuron_field.js.
"""
import numpy as np

DEFAULTS = dict(G=1.0, tau=8.0, lam=0.7, theta=5.0, beta=0.3, tau_q=20.0, quiet=0.5, m_tc=200.0, g_max=1.5,
                lam_h=0.7, theta_h=6.0, clamp_k=3, refr=6, kappa=2.0, kappa_h=2.0, ngram=4, rep_tc=10.0,
                rep0=0.1, eps=1e-6, a_clip=2.0, rep_window=64, boost_max=2.0)


class NeuronField:
    def __init__(self, B, I, H, mode="full", seed=0, **kw):
        self.p = {**DEFAULTS, **kw}
        self.mode = mode
        self.B, self.I, self.H = B, I, H
        self.m = None
        self.s = np.zeros((B, I)); self.f = np.zeros((B, I)); self.q = np.zeros((B, I))
        self.mh = None
        self.S = np.zeros((B, H)); self.clamp = np.zeros((B, H), int); self.refr = np.zeros((B, H), int)
        self.rep = 0.0
        self.gen = []
        self.log = []              # (ffn_gain float16, head_gain) per step, for yoking
        self.replay = None
        rng = np.random.default_rng(seed)
        self.perm_u = np.stack([rng.permutation(I) for _ in range(B)])
        self.perm_h = np.stack([rng.permutation(H) for _ in range(B)])
        self.n_clamps = 0
        self.n_loops = 0

    def G_eff(self):
        if self.mode in ("full", "full_loop", "shuffled"):
            return self.p["G"] * min(self.p["boost_max"], np.exp(self.p["kappa"] * (self.rep - self.p["rep0"])))
        return self.p["G"]

    def gains(self):
        """(ffn_gain [B, I], head_gain [B, H], loop) for the next forward pass."""
        B, I, H = self.B, self.I, self.H
        if self.mode == "off":
            fg, hg = np.ones((B, I)), np.ones((B, H))
        elif self.mode == "yoked":
            if self.replay:
                fg, hg = self.replay[min(len(self.log), len(self.replay) - 1)]
                fg, hg = fg.astype(np.float64), hg.astype(np.float64)
            else:
                fg, hg = np.ones((B, I)), np.ones((B, H))
        else:
            p = self.p
            boost = 1.0 + p["beta"] * (1.0 - np.exp(-self.q / p["tau_q"]))
            fg = np.minimum(p["g_max"], np.exp(-self.G_eff() * self.f) * boost)
            hg = np.ones((B, H))
            if self.mode != "neuron":
                hg = np.where(self.clamp > 0, 0.0, 1.0)
            if self.mode == "shuffled":
                fg = np.take_along_axis(fg, self.perm_u, 1)
                hg = np.take_along_axis(hg, self.perm_h, 1)
        loop = self.mode == "full_loop" and bool((hg == 0).any())
        self._last = (fg, hg)
        self.log.append((fg.astype(np.float16), hg.astype(np.float16)))
        if loop:
            self.n_loops += 1
        return fg, hg, loop

    def rest(self, n):
        """n token-steps pass without this field's units being driven (e.g. while the user's
        message is read in one pass): fatigue recovers, facilitation and clamps run down."""
        if n <= 0:
            return
        p = self.p
        self.f = self.f * np.exp(-n / p["tau"])
        self.s = self.s * p["lam"] ** n
        self.S = self.S * p["lam_h"] ** n
        left = np.maximum(0, self.clamp - n)
        self.refr = np.where((self.clamp > 0) & (left == 0), np.maximum(0, p["refr"] - (n - self.clamp)),
                             np.maximum(0, self.refr - n))
        self.clamp = left

    def observe(self, ffn_act, head_act, token):
        """ffn_act [B, I], head_act [B, H]: the newest position's activities; token: what came out."""
        p = self.p
        a_raw = np.asarray(ffn_act, dtype=np.float64)
        b_raw = np.asarray(head_act, dtype=np.float64)
        if self.m is None:
            self.m = a_raw.copy() + p["eps"]
            self.mh = b_raw.copy() + p["eps"]
        a = a_raw / (self.m + p["eps"])
        b = b_raw / (self.mh + p["eps"])
        self.m += (a_raw - self.m) / p["m_tc"]
        self.mh += (b_raw - self.mh) / p["m_tc"]
        # repetition
        self.gen.append(int(token))
        n = p["ngram"]
        stale = False
        if len(self.gen) >= n:
            tail = self.gen[-n:]
            hist = self.gen[-p["rep_window"] - 1:-1]          # recent tokens only
            stale = any(hist[i:i + n] == tail for i in range(len(hist) - n + 1))
        self.rep += ((1.0 if stale else 0.0) - self.rep) / p["rep_tc"]
        if self.mode in ("off", "yoked"):
            return
        # units: facilitation, fatigue past threshold, quiet time
        self.s = p["lam"] * self.s + np.minimum(a, p["a_clip"])
        self.f = self.f * np.exp(-1.0 / p["tau"]) + np.maximum(0.0, self.s - p["theta"])
        self.q = np.where(a < p["quiet"], self.q + 1.0, 0.0)
        if self.mode == "neuron":
            return
        # heads: Martinotti clamp with a refractory period
        self.S = p["lam_h"] * self.S + np.minimum(b, p["a_clip"])
        th = p["theta_h"] * np.exp(p["kappa_h"] * (self.rep - p["rep0"]))
        clamped = self.clamp > 0
        ending = clamped & (self.clamp == 1)
        self.clamp = np.where(clamped, self.clamp - 1, self.clamp)
        self.refr = np.where(ending, p["refr"], np.where(~clamped & (self.refr > 0), self.refr - 1, self.refr))
        start = (~clamped) & (self.refr == 0) & (self.S > th)
        self.clamp = np.where(start, p["clamp_k"], self.clamp)
        self.S = np.where(start, 0.0, self.S)
        self.n_clamps += int(start.sum())
