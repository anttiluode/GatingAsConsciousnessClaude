"""The surface field: E7's sheet of seesaws, laid over a language model's context.

The context is cut into units: each line or sentence of the prompt, and each line (or 16
tokens) of what the model writes. Every forward pass the model reports how much attention
its newest token gave each position (`received`, from surface/qwen_surface.py). The field
turns that into one number per unit, its bias on every later attention score pointing at it.

Per unit u:
  activity   m_u   attention received this pass, relative to the average content unit
  fatigue    f_u   f_u <- f_u * exp(-1 / tau_u) + m_u
  pace       tau_u learned from the model's own output (no human, no external check):
                   the model wrote a token that repeats a recent 4-gram  -> the units it was
                   leaning on recover more slowly (tau_u grows with m_u);
                   the token was new  -> they recover a little faster.
  lateral    l_u   units that are attended together are linked (Hebbian, decaying). While
                   the model is writing something new, the partners of the units it leans
                   on are opened a little: the association it is following gets a hearing.
  bias       b_u = -G * f_u + l_u      (clipped)

One global number G: how much every unit's own fatigue counts. In "self" mode it rises
while the model repeats itself and relaxes while it says new things.

Never touched: the first token (attention sink) and the unit the model is writing right
now (local attention is how it keeps a sentence together).

Modes
  off       no surface
  fixed     fatigue with one shared tau and a fixed G; no learning, no lateral
  self      learned tau + Hebbian lateral + adaptive G (everything above)
  yoked     replays the per-unit bias schedule recorded from another run (same timing
            statistics, decoupled from what this run is doing)
  frozen    given tau values (e.g. a self run's learned taus shuffled across units), no learning
The same field is ported to JavaScript in surface.html.
"""
import math
import torch

DEFAULTS = dict(G=2.0, tau=6.0, tau_lo=1.0, tau_hi=200.0, eta=0.3, rho=0.25, ngram=4,
                lat_rate=0.05, lat_decay=0.98, lat_gain=1.0, kappa=2.0, rep_tc=10.0,
                bias_lo=-12.0, bias_hi=3.0, gen_unit_max=16, layers="all")


class SurfaceField:
    def __init__(self, mode="self", **kw):
        self.p = {**DEFAULTS, **kw}
        self.mode = mode
        self.unit_of = []          # unit id per position
        self.n_units = 0
        self.content = []          # bool per unit: may be biased
        self.f = []
        self.tau = []
        self.lat = []
        self.hebb = {}             # (u, v) -> weight, u < v
        self.G = self.p["G"]
        self.rep = 0.0
        self.gen = []              # generated tokens
        self.cur_unit = None
        self.cur_len = 0
        self.break_ids = set()
        self.log = []              # per pass: list of biases per unit (for yoking / plotting)
        self.replay = None
        self.tau_given = None

    # ---- set-up --------------------------------------------------------------------------
    def set_prompt(self, unit_of_pos, content_units, break_ids=()):
        """unit_of_pos: unit id for each prompt position; content_units: ids that may be biased."""
        self.unit_of = list(unit_of_pos)
        self.n_units = max(self.unit_of) + 1
        self.content = [u in set(content_units) for u in range(self.n_units)]
        self.f = [0.0] * self.n_units
        tau0 = self.p["tau"]
        self.tau = [tau0] * self.n_units
        if self.tau_given is not None:
            for u, t in self.tau_given.items():
                if u < self.n_units:
                    self.tau[u] = t
        self.lat = [0.0] * self.n_units
        self.break_ids = set(break_ids)
        self._new_unit()

    def _new_unit(self):
        self.cur_unit = self.n_units
        self.n_units += 1
        self.content.append(False)       # the unit being written is protected
        self.f.append(0.0)
        self.tau.append(self.p["tau"])
        self.lat.append(0.0)
        self.cur_len = 0

    # ---- the bias the model sees -----------------------------------------------------------
    def bias_per_unit(self):
        if self.mode == "off":
            return [0.0] * self.n_units
        if self.mode == "yoked":
            step = len(self.log)
            src = self.replay[min(step, len(self.replay) - 1)] if self.replay else []
            b = [0.0] * self.n_units
            for u in range(min(len(src), self.n_units)):
                if self.content[u]:
                    b[u] = src[u]
            return b
        lo, hi = self.p["bias_lo"], self.p["bias_hi"]
        b = []
        for u in range(self.n_units):
            if not self.content[u]:
                b.append(0.0)
                continue
            v = -self.G * self.f[u] + (self.lat[u] if self.mode == "self" else 0.0)
            b.append(max(lo, min(hi, v)))
        return b

    def surface(self, K, n_layers, device):
        b = self.bias_per_unit()
        self._last_b = b
        per_pos = torch.zeros(K, device=device)
        n = min(K, len(self.unit_of))
        if n:
            idx = torch.tensor(self.unit_of[:n], device=device)
            per_pos[:n] = torch.tensor(b, device=device)[idx]
        per_pos[0] = 0.0                          # the attention sink is never touched
        s = per_pos[None].repeat(n_layers, 1)
        if self.p["layers"] == "upper":
            s[: n_layers // 2] = 0.0
        return s

    # ---- what the model did ----------------------------------------------------------------
    def observe(self, received, token):
        """received: [K] attention of the newest token; token: the token that pass produced."""
        self.log.append(list(self._last_b))
        r = received.detach().float().cpu().tolist()
        mass = [0.0] * self.n_units
        for pos, u in enumerate(self.unit_of[: len(r)]):
            if pos > 0:
                mass[u] += r[pos]
        cont = [u for u in range(self.n_units) if self.content[u]]
        mean = sum(mass[u] for u in cont) / max(len(cont), 1)
        m = [min(3.0, mass[u] / mean) if (self.content[u] and mean > 0) else 0.0 for u in range(self.n_units)]
        # was the token new, or a repeat of a recent n-gram?
        self.gen.append(token)
        n = self.p["ngram"]
        stale = False
        if len(self.gen) >= n:
            tail = tuple(self.gen[-n:])
            hist = self.gen[:-1]
            stale = any(tuple(hist[i:i + n]) == tail for i in range(len(hist) - n + 1))
        self.rep += ((1.0 if stale else 0.0) - self.rep) / self.p["rep_tc"]
        if self.mode in ("fixed", "self", "frozen"):
            for u in cont:
                self.f[u] = self.f[u] * math.exp(-1.0 / self.tau[u]) + m[u]
        if self.mode == "self":
            eta, rho = self.p["eta"], self.p["rho"]
            for u in cont:
                if m[u] > 0:
                    k = 1.0 if stale else -rho / (1 - rho)
                    self.tau[u] = min(self.p["tau_hi"], max(self.p["tau_lo"], self.tau[u] * math.exp(eta * k * m[u])))
            # Hebbian links among the units leaned on together (top few)
            top = sorted(cont, key=lambda u: -m[u])[:4]
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    a, c = min(top[i], top[j]), max(top[i], top[j])
                    self.hebb[(a, c)] = self.hebb.get((a, c), 0.0) * self.p["lat_decay"] + self.p["lat_rate"] * m[a] * m[c]
            self.lat = [x * self.p["lat_decay"] for x in self.lat]
            if not stale:
                for (a, c), w in self.hebb.items():
                    self.lat[a] += self.p["lat_gain"] * w * m[c]
                    self.lat[c] += self.p["lat_gain"] * w * m[a]
            self.G = self.p["G"] * math.exp(self.p["kappa"] * (self.rep - 0.1))
        # the new token joins the unit being written; close it at a line break or length cap
        self.unit_of.append(self.cur_unit)
        self.cur_len += 1
        if token in self.break_ids or self.cur_len >= self.p["gen_unit_max"]:
            self.content[self.cur_unit] = True        # a finished line becomes biasable context
            self._new_unit()
