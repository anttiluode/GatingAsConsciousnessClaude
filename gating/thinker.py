"""A thinker made of associations, with a gate on what comes to the surface.

The picture (Antti, Nov 30 2026, half-listening to Sapolsky): free will might live in
the gating, in what we let come to the surface and what we choose not to think.

World
  N concepts with feature vectors. Each concept has associations to its nearest
  neighbours, a few long lateral links, and one strong *habit* link. Following
  only the strongest association traps thought in habit loops (rumination).

A question
  A target concept far from the start. "Feeling of relevance" to the question is
  the cosine to the target plus noise: a top-down, apical-like signal.

Each step
  The K strongest associations of the current thought *surface* (bottom-up, noisy).
  A gate decides which surfaced candidate becomes the next thought.

Gates
  flow          no gate: the strongest association wins
  boost         relevance adds to strength (a "yes" signal)
  veto          relevance can only reject a surfaced candidate that feels further from
                the question than the current thought ("free won't"); if everything
                is rejected, the strongest intrudes anyway
  veto_blind    rejects at the same rate as `veto`, at random (content-blind control)
  veto_self     veto + the gate is set by recent thoughts: anything thought or rejected
                in the last L steps stays suppressed (inhibition of return / suppression)
  veto_unease   veto_self + the longer there is no progress, the more associations surface
  boost_self    boost + the same self-set suppression

All noise comes from a hash of (trial, step, concept, kind), so two copies of the thinker
given the same trial see exactly the same noise. That is what makes the twin test clean.
"""
import math

import numpy as np

MASK = (1 << 64) - 1


def _mix(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def noise(seed, t, c, kind):
    """Standard normal, a pure function of its arguments."""
    h = _mix(_mix(_mix(_mix(seed) ^ t) ^ c) ^ kind)
    u1 = ((h >> 11) + 1) / (2.0 ** 53 + 1)
    u2 = (_mix(h) >> 11) / 2.0 ** 53
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2 * math.pi * u2)


S_KIND, R_KIND, RC_KIND, B_KIND = 1, 2, 3, 4


class World:
    def __init__(self, seed, N=300, d=6, k_near=5, k_far=2, habit=1.0):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(N, d))
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        sim = self.x @ self.x.T
        self.N = N
        self.nbr = []
        self.w = []
        for i in range(N):
            order = np.argsort(-sim[i])
            near = [int(j) for j in order[1:k_near + 1]]
            far = []
            while len(far) < k_far:
                j = int(rng.integers(N))
                if j != i and j not in near and j not in far:
                    far.append(j)
            nb = near + far
            w = [0.5 + 0.5 * float(sim[i, j]) for j in nb]
            h = int(rng.integers(len(nb)))
            w[h] += habit  # the habitual association
            self.nbr.append(nb)
            self.w.append(w)
        self.sim = sim

    def reachable(self, s, t):
        seen, q = {s}, [s]
        for v in q:
            for u in self.nbr[v]:
                if u not in seen:
                    seen.add(u)
                    q.append(u)
        return t in seen

    def task(self, rng):
        while True:
            s, t = int(rng.integers(self.N)), int(rng.integers(self.N))
            if self.sim[s, t] < -0.3 and self.reachable(s, t):
                return s, t


class Thinker:
    def __init__(self, world, start, target, gate, seed, *, K=3, beta=1.5, margin=0.05,
                 sigma_s=0.3, sigma_r=0.25, memory_len=10, blind_p=0.0, T=80,
                 l1=None, fatigue=None):
        self.W, self.s, self.target, self.gate, self.seed = world, start, target, gate, seed
        self.K0, self.beta, self.margin = K, beta, margin
        self.sigma_s, self.sigma_r, self.L, self.blind_p, self.T = sigma_s, sigma_r, memory_len, blind_p, T
        self.future_seed, self.split = None, 10 ** 9
        # Layer 1 (Astra's MC -> NDNF pathway). None = full apical gain, no dynamics.
        # dict(mode="dynamic"|"cut"|"fixed", N0=slow inhibition at rest, tau=recovery
        #      steps, kappa=how much one Martinotti burst inhibits NDNF, g_fixed=gain if fixed)
        self.l1 = l1
        # Graded per-concept fatigue with one global gain G (Antti/Astra, Nov 30):
        # dict(G=gain, tau=decay steps, mode="fixed"|"adaptive"|"gated"|"adaptive_gated",
        #      G_min, G_max, kappa=steps of no progress to reach ~63% of G_max)
        # Fatigue lowers how strongly a concept can surface: s -= G * F[c].
        self.fat = fatigue
        self.self_set = gate in ("veto_self", "veto_unease", "boost_self")

    def nz(self, t, c, kind):
        sd = self.future_seed if (self.future_seed is not None and t > self.split) else self.seed
        return noise(sd, t, c, kind)

    def rel(self, t, c, kind=R_KIND):
        return float(self.W.sim[c, self.target]) + self.sigma_r * self.nz(t, c, kind)

    def run(self, intervene=None, future_seed=None, split=None):
        """intervene = (t0, 'gate'|'input'): at step t0 the thought the original would
        accept is either rejected by the gate (and, for self-set gates, remembered as
        rejected) or simply fails to surface (no trace)."""
        W = self.W
        self.future_seed = future_seed
        self.split = split if split is not None else (intervene[0] if intervene else 10 ** 9)
        cur = self.s
        path = [cur]
        suppressed = {cur: self.L}  # concept -> step until which it is gated out
        vetoes = intrusions = 0
        best, since = -9.0, 0
        l1 = self.l1
        fat = self.fat
        F = {}
        self.G_trace = []
        self.N = l1["N0"] if l1 else 0.0
        self.gain_trace = []
        for t in range(self.T):
            self.g = (1.0 if not l1 else l1["g_fixed"] if l1["mode"] == "fixed" else 1.0 - self.N)
            self.gain_trace.append(self.g)
            if cur == self.target:
                return dict(reached=True, steps=t, path=path, vetoes=vetoes, intrusions=intrusions,
                            mean_gain=sum(self.gain_trace) / max(1, len(self.gain_trace)),
                            gains=list(self.gain_trace))
            K = self.K0
            if self.gate == "veto_unease":
                K = min(len(W.nbr[cur]), self.K0 + since // 3)
            nb, w = W.nbr[cur], W.w[cur]
            G = 0.0
            if fat:
                if fat["mode"] in ("adaptive", "adaptive_gated"):
                    # the LC-like loop: no progress raises the gain, progress lowers it
                    G = fat["G_min"] + (fat["G_max"] - fat["G_min"]) * (1 - math.exp(-since / fat["kappa"]))
                else:
                    G = fat["G"]
                self.G_trace.append(G)
            s = sorted(((w[i] + self.sigma_s * self.nz(t, nb[i], S_KIND) - G * F.get(nb[i], 0.0), nb[i])
                        for i in range(len(nb))), reverse=True)
            removed = set()
            gate_removed = set()
            if intervene and intervene[0] == t:
                # find what the original would accept, then remove it
                pick = self._choose(t, cur, s[:K], suppressed, set())[0]
                if intervene[1] == "gate":
                    gate_removed.add(pick)
                else:
                    removed.add(pick)
            surfaced = [(sv, c) for sv, c in s if c not in removed][:K]
            nxt, v, intr = self._choose(t, cur, surfaced, suppressed, gate_removed)
            vetoes += v
            intrusions += intr
            if l1 and l1["mode"] != "fixed":
                bursts = v if l1["mode"] == "dynamic" else 0  # each rejection is one Martinotti burst
                self.N = self.N * (1 - l1["kappa"]) ** bursts  # ...which inhibits NDNF
                self.N += (l1["N0"] - self.N) / l1["tau"]      # NDNF inhibition recovers slowly
            if self.self_set:
                for c in gate_removed:
                    suppressed[c] = t + self.L
                suppressed[nxt] = t + self.L
            r_now = float(W.sim[nxt, self.target])
            progressed = r_now > best + 1e-9
            if progressed:
                best, since = r_now, 0
            else:
                since += 1
            if fat:
                decay = 1 - 1 / fat["tau"]
                for c in list(F):
                    F[c] *= decay
                if not (fat["mode"] in ("gated", "adaptive_gated") and progressed):
                    F[nxt] = F.get(nxt, 0.0) + 1.0   # a visit tires the concept (unless it made progress, if gated)
            cur = nxt
            path.append(cur)
        return dict(reached=cur == self.target, steps=self.T, path=path, vetoes=vetoes, intrusions=intrusions,
                    mean_gain=sum(self.gain_trace) / len(self.gain_trace), gains=list(self.gain_trace))

    def _choose(self, t, cur, surfaced, suppressed, gate_removed):
        g = self.gate
        cands = [c for _, c in surfaced]
        if g == "flow":
            return cands[0], 0, 0  # no gate exists, so a 'gate' intervention does nothing
        if g in ("boost", "boost_self"):
            best, arg = None, None
            for sv, c in surfaced:
                if c in gate_removed or (g == "boost_self" and suppressed.get(c, -1) > t):
                    continue
                val = sv + self.beta * self.g * self.rel(t, c)
                if best is None or val > best:
                    best, arg = val, c
            if arg is None:
                return cands[0], 0, 1
            return arg, 0, 0
        rc = self.rel(t, cur, RC_KIND)
        v = 0
        for _, c in surfaced:
            if c in gate_removed:
                v += 1
                continue
            if self.self_set and suppressed.get(c, -1) > t:
                v += 1
                continue
            if g == "veto_blind":
                ok = self.nz(t, c, B_KIND) > _probit(self.blind_p)
            else:
                ok = self.g * (self.rel(t, c) - rc) >= -self.margin  # apical gain scales top-down control
            if ok:
                return c, v, 0
            v += 1
        # everything was rejected: the strongest thought intrudes anyway
        allowed = [c for c in cands if c not in gate_removed]
        return (allowed[0] if allowed else cands[0]), v, 1


def _probit(p):
    """z such that P(N(0,1) < z) = p (bisection; p = rejection probability)."""
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
