"""E7 · A sheet of seesaws reading a world that refreshes at its own pace.

Antti: "huge quantities of these things communicating to each other. The seesaw, the
motion, pulsing, itself becoming a layer with properties both local and global,
influenced by a basic property like fatigue. A knob that has influence over the rest."

The world (precomputed, identical for every reader condition):
  K sources on a ring. Each has a hidden state s_k = +-1. Events flip a contiguous
  stretch of the ring (3-9 sources), so neighbours tend to change together. Event rate
  alternates between calm and storm phases. Each source shows a noisy sample
  x = s + sigma * noise that is redrawn only every r_k ticks (r_k in {1, 2, 4, 8}, fixed
  per source, unknown to the reader). Between redraws, looking again shows the same sample.

The reader: one seesaw unit per source.
  belief      L_k  leaky log-odds; a fresh read adds 2x/sigma^2; a stale read adds nothing
  uncertainty U_k = 1 - |tanh(L_k / 2)|
  fatigue     f_k  set to 1 by a read, recovers with the unit's own time constant tau_k
  drive       U_k - G * f_k ; the unit reads its source when drive > theta

Three layers, each switchable, each with a control:
  local   tau_k learns its source's refresh interval: a stale read lengthens it, a fresh
          read shortens it a little (equilibrium: about rho of reads stale).
          Controls: one shared tau; the learned taus shuffled across units (same
          collection of values, wrong places, as in Astra's wave); no fatigue.
  lateral a surprising fresh read loosens the beliefs of the ring neighbours (doubt
          spreads), which makes them unsure, so they look next: a wave of checking that
          runs along a flipped stretch and stops where the reads stop surprising.
          Controls: none; the same number of links to random units.
  global  one number, arousal, set by the recent surprise per fresh read. By default it
          lowers the firing threshold (more looking when surprised). Alternatives: it
          lowers G, how much every unit's own fatigue counts, or raises the belief leak.
          Controls: off; the same signal shifted by half a storm cycle (same values,
          wrong time); the sign flipped.

Every condition is compared at the same total number of reads (a bisection on the base
firing threshold), so a condition can't win by looking more.
"""
import numpy as np


# ----------------------------------------------------------------------------------------
# world

def make_world(seeds=16, K=64, T=3000, period=300, h_calm=0.02, h_storm=0.35, sigma=1.2,
               refresh=(1, 2, 4, 8), seg=(3, 9), seed0=0):
    S = seeds
    s = np.empty((T, S, K), np.int8)
    x = np.empty((T, S, K), np.float32)
    sid = np.empty((T, S, K), np.int32)
    storm = np.zeros(T, bool)
    r = np.empty((S, K), np.int32)
    for i in range(S):
        rng = np.random.default_rng(1000 + seed0 + i)
        r[i] = rng.choice(refresh, K)
        off = rng.integers(0, 8, K)
        st = rng.choice([-1, 1], K).astype(np.int8)
        cur_x = st + sigma * rng.normal(size=K)
        cur_id = np.zeros(K, np.int32)
        for t in range(T):
            stormy = (t // period) % 2 == 1
            storm[t] = stormy
            n_ev = rng.poisson(h_storm if stormy else h_calm)
            for _ in range(n_ev):
                c = rng.integers(K)
                L = rng.integers(seg[0], seg[1] + 1)
                idx = (c + np.arange(L)) % K
                st[idx] = -st[idx]
            fresh = (t + off) % r[i] == 0
            cur_x = np.where(fresh, st + sigma * rng.normal(size=K), cur_x)
            cur_id = cur_id + fresh
            s[t, i], x[t, i], sid[t, i] = st, cur_x, cur_id
    return dict(s=s, x=x, sid=sid, storm=storm, r=r, sigma=sigma, period=period, K=K, T=T, S=S)


# ----------------------------------------------------------------------------------------
# reader

DEFAULTS = dict(
    leak=0.015,                 # belief leak per tick (all conditions; best fixed value)
    theta=0.4,                  # firing threshold (the budget-matching knob)
    G=2.0,                      # how much a unit's own fatigue counts
    tau0=3.0, tau_lo=0.5, tau_hi=40.0, eta=0.15, rho=0.25,
    local="learned",            # learned | shared | shuffled
    lateral="ring",             # ring | random | none
    w_lat=0.8,                  # how strongly a neighbour's surprise loosens a belief
    glob="adaptive",            # adaptive | none | shifted | flipped
    knob="theta",               # what the global signal turns: "theta" (arousal), "G" (fatigue weight)
                                # or "leak" (how much past evidence counts)
    kappa=1.5, s_tc=20.0,
    never_stale=False,          # reference: a reader that somehow never reads a stale sample
    warmup=600, mod_series=None, tau_values=None,
)


def neighbours(K, kind, S, seed=7):
    if kind == "ring":
        nb = np.array([[(k + d) % K for d in (-2, -1, 1, 2)] for k in range(K)])
        return np.broadcast_to(nb, (S, K, 4)).copy()
    if kind == "random":
        out = np.empty((S, K, 4), int)
        for i in range(S):
            rng = np.random.default_rng(seed + i)
            for k in range(K):
                out[i, k] = rng.choice(np.delete(np.arange(K), k), 4, replace=False)
        return out
    return None


def run(world, record=False, record_seed=0, **kw):
    """One pass of every seed through the world. Returns accuracy, reads per tick, etc."""
    p = {**DEFAULTS, **kw}
    s, x, sid = world["s"], world["x"], world["sid"]
    T, S, K = s.shape
    sig2 = world["sigma"] ** 2
    L = np.zeros((S, K))
    f = np.zeros((S, K))
    tau = np.full((S, K), p["tau0"])
    if p["tau_values"] is not None:              # shared or shuffled: a fixed set, no learning
        tau = np.array(p["tau_values"], float).reshape(S, K) if np.ndim(p["tau_values"]) else np.full((S, K), float(p["tau_values"]))
    learn = p["local"] == "learned"
    last_id = np.full((S, K), -1)
    nb = neighbours(K, p["lateral"], S) if p["lateral"] in ("ring", "random") else None
    sbar = np.zeros(S)
    mod_log = np.zeros((T, S))
    correct = np.zeros(S)
    n_scored = 0
    reads = np.zeros(S)
    stale = np.zeros(S)
    rec = None
    if record:
        rec = dict(active=np.zeros((T, K), bool), fatigue=np.zeros((T, K), np.float32),
                   belief=np.zeros((T, K), np.float32), G=np.zeros(T), theta=np.zeros(T), leak=np.zeros(T),
                   acc_t=np.zeros(T))
    for t in range(T):
        # global signal: recent surprise per fresh read
        if p["glob"] == "adaptive":
            m = sbar
        elif p["glob"] == "flipped":
            m = -sbar
        elif p["glob"] == "shifted":
            m = p["mod_series"][t]
        else:
            m = np.zeros(S)
        mod_log[t] = m if p["glob"] != "flipped" else -m
        theta = np.full(S, p["theta"])
        G = np.full(S, p["G"])
        leak = np.full(S, p["leak"])
        if p["glob"] != "none":
            if p["knob"] == "theta":
                theta = theta - p["kappa"] * m          # surprise lowers the threshold: arousal
            elif p["knob"] == "G":
                G = G * np.exp(-p["kappa"] * m)          # surprise lowers how much fatigue counts
            elif p["knob"] == "leak":
                leak = np.clip(leak * np.exp(p["kappa"] * m), 0, 0.5)   # surprise: the past counts less
        L *= (1 - leak)[:, None]
        U = 1 - np.abs(np.tanh(L / 2))
        drive = U - G[:, None] * f
        active = drive > theta[:, None]
        is_fresh = sid[t] != last_id
        if p["never_stale"]:
            active &= is_fresh
        fr = active & is_fresh
        st_ = active & ~is_fresh
        xr = x[t]
        surprise = np.where(fr, np.maximum(0.0, -xr * np.tanh(L / 2)), 0.0)
        L = np.where(fr, np.clip(L + 2 * xr / sig2, -8, 8), L)
        # lateral: a neighbour's surprise loosens this unit's belief (doubt spreads)
        if nb is not None:
            got = np.take_along_axis(surprise, nb.reshape(S, -1), 1).reshape(S, K, 4).sum(2)
            L = L * np.exp(-p["w_lat"] * got)
        last_id = np.where(active, sid[t], last_id)
        reads += active.sum(1)
        stale += st_.sum(1)
        f = np.where(active, 1.0, f * np.exp(-1.0 / tau))
        if learn:
            up = np.exp(p["eta"])
            down = np.exp(-p["eta"] * p["rho"] / (1 - p["rho"]))
            tau = np.clip(np.where(st_, tau * up, np.where(fr, tau * down, tau)), p["tau_lo"], p["tau_hi"])
        n_fr = fr.sum(1)
        mean_s = np.where(n_fr > 0, surprise.sum(1) / np.maximum(n_fr, 1), sbar)
        sbar = sbar + (mean_s - sbar) / p["s_tc"]
        ok = np.where(L == 0, 0.5, (np.sign(L) == s[t]).astype(float))
        if t >= p["warmup"]:
            correct += ok.sum(1)
            n_scored += K
        if record:
            i = record_seed
            rec["active"][t] = active[i]
            rec["fatigue"][t] = f[i]
            rec["belief"][t] = L[i]
            rec["G"][t] = G[i]
            rec["theta"][t] = theta[i]
            rec["leak"][t] = leak[i]
            rec["acc_t"][t] = ok[i].mean()
    acc_seed = correct / n_scored
    out = dict(acc=float(acc_seed.mean()), acc_seed=acc_seed,
               reads_per_tick=float(reads.sum() / (T * S)), stale_share=float(stale.sum() / max(reads.sum(), 1)),
               tau=tau, mod_log=mod_log, reads_seed=reads / T)
    if record:
        rec["tau"] = tau[record_seed].copy()
        out["rec"] = rec
    return out


def match_budget(world, target, lo=-3.0, hi=1.5, iters=18, **kw):
    """Bisect the threshold so the condition reads `target` sources per tick on average."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        r = run(world, **{**kw, "theta": mid})
        if r["reads_per_tick"] > target:     # reads fall as the threshold rises
            lo = mid
        else:
            hi = mid
    best = run(world, **{**kw, "theta": (lo + hi) / 2})
    best["theta"] = (lo + hi) / 2
    return best
