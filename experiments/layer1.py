"""E3 · Astra's layer-1 circuit inside the thinker.

Astra (GatingAsConsciousness, LAYER1.md): a Martinotti cell can inhibit a tuft *and*
inhibit the NDNF layer-1 cells that keep tufts under slow inhibition. So a rejection
can change how receptive the tuft is to what comes next.

Here: slow NDNF inhibition N sets the apical gain g = 1 - N (how strongly the feeling
of relevance controls the gate). Every rejection is one Martinotti burst,
which inhibits NDNF: N is multiplied by (1-kappa) per burst, then recovers toward N0 with
time constant tau.

Conditions
  full gain   g = 1, no dynamics (the original thinker)
  cut         g = 1 - N0 always (Martinotti -> NDNF connection removed)
  matched     g fixed at the average gain the dynamic pathway produced (same amount, no timing)
  dynamic     the pathway

    python experiments/layer1.py [--quick]
"""
import argparse
import itertools
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gating.thinker import World, Thinker  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
WORLDS, Q = (2, 20) if a.quick else (5, 80)
tasks = []
for wi in range(WORLDS):
    W = World(100 + wi)
    rng = np.random.default_rng(900 + wi)
    for q in range(Q):
        s, t = W.task(rng)
        tasks.append((W, s, t, 10_000 * wi + q))
BASE = dict(N0=0.6, tau=6.0, kappa=0.5)


def run_all(gate, l1, subset=None):
    return [Thinker(W, s, t, gate, seed, l1=l1).run() for W, s, t, seed in (subset or tasks)]


def rate(runs):
    return round(sum(r["reached"] for r in runs) / len(runs), 3)


def conditions(gate, p, subset=None):
    dyn = run_all(gate, dict(mode="dynamic", **p), subset)
    gbar = statistics.mean(r["mean_gain"] for r in dyn)
    out = {
        "full gain (original)": rate(run_all(gate, None, subset)),
        "cut (MC->NDNF removed)": rate(run_all(gate, dict(mode="cut", **p), subset)),
        "matched mean gain, no timing": rate(run_all(gate, dict(mode="fixed", g_fixed=gbar, **p), subset)),
        "dynamic pathway": rate(dyn),
    }
    return out, round(gbar, 3)


R = {"params": BASE}
t0 = time.time()

# E3a: does the pathway help steer?
R["E3a_answered"] = {}
for g in ("veto", "veto_unease", "boost"):
    res, gbar = conditions(g, BASE)
    R["E3a_answered"][g] = {"rates": res, "mean_gain_dynamic": gbar}
    print("E3a", g, res, gbar, flush=True)

# E3b: robustness over a parameter grid (veto gate)
grid = list(itertools.product((0.4, 0.6, 0.8), (3.0, 6.0, 12.0), (0.3, 0.6)))
sub = tasks[:: 2]
R["E3b_grid"] = []
for N0, tau, kappa in grid:
    res, gbar = conditions("veto", dict(N0=N0, tau=tau, kappa=kappa), sub)
    R["E3b_grid"].append(dict(N0=N0, tau=tau, kappa=kappa, gbar=gbar, **res))
    print("E3b", N0, tau, kappa, res, flush=True)


# E3c: twins. Does a rejection now leave a footprint an input change doesn't?
def pad(p, n):
    return p + [p[-1]] * (n - len(p))


def twins(gate, l1, t_int=3):
    out = {"gate": [], "input": []}
    for W, s, t, seed in tasks:
        th = Thinker(W, s, t, gate, seed, l1=l1)
        o = th.run()
        if o["reached"] and o["steps"] <= t_int + 1:
            continue
        for kind in out:
            tw = th.run(intervene=(t_int, kind))
            n = max(len(o["path"]), len(tw["path"]))
            po, pt = pad(o["path"], n), pad(tw["path"], n)
            same = [po[i] == pt[i] for i in range(t_int + 1, n)]
            rejoined = [i for i, x in enumerate(same) if x]
            # Astra's signature: the twins think the same thought, then part again later
            reparted = bool(rejoined) and any(not x for x in same[rejoined[0]:])
            a_, b_ = set(po[t_int + 1:]), set(pt[t_int + 1:])
            go, gt = pad(o["gains"], n), pad(tw["gains"], n)
            dg = {d: abs(go[t_int + d] - gt[t_int + d]) for d in (1, 2, 3, 5, 10) if t_int + d < n}
            # Astra's middle row: same thought, different hidden gain
            hidden = sum(1 for i in range(t_int + 1, n) if po[i] == pt[i] and abs(go[i] - gt[i]) > 0.01)
            out[kind].append(dict(rejoined=bool(rejoined), reparted=reparted, dg=dg, hidden=hidden,
                                  shared=len(a_ & b_) / max(1, len(a_ | b_)),
                                  outcome=o["reached"] != tw["reached"]))
    res = {}
    for k, v in out.items():
        rj = [x for x in v if x["rejoined"]]
        res[k] = {"pairs": len(v),
                  "later_thoughts_shared": round(statistics.mean(x["shared"] for x in v), 3),
                  "outcome_changed": round(statistics.mean(x["outcome"] for x in v), 3),
                  "rejoined_same_thought": round(len(rj) / len(v), 3),
                  "parted_again_after_rejoining": round(sum(x["reparted"] for x in rj) / max(1, len(rj)), 3),
                  "gain_difference_after": {f"+{d}": round(statistics.mean(x["dg"][d] for x in v if d in x["dg"]), 4)
                                            for d in (1, 2, 3, 5, 10)},
                  "pairs_with_same_thought_different_gain": round(statistics.mean(x["hidden"] > 0 for x in v), 3)}
    return res


R["E3c_twins"] = {}
for name, l1 in (("cut", dict(mode="cut", **BASE)), ("dynamic", dict(mode="dynamic", **BASE))):
    for g in ("veto", "veto_self"):
        R["E3c_twins"][f"{g}, {name}"] = twins(g, l1)
        print("E3c", g, name, R["E3c_twins"][f"{g}, {name}"], flush=True)

R["meta"] = {"worlds": WORLDS, "questions_per_world": Q, "seconds": round(time.time() - t0, 1)}
out = os.path.join(os.path.dirname(__file__), "..", "results", "layer1_quick.json" if a.quick else "layer1.json")
json.dump(R, open(out, "w"), indent=1)
print("done", R["meta"])
