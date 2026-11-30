"""E5 · One global number for how much local fatigue counts (Antti + Astra, Nov 30).

Every concept keeps its own fatigue F[c] (+1 per visit, decaying with tau = 10 steps).
A single global gain G sets how much fatigue lowers a concept's chance to surface again:
    s(c) = association + noise - G * F[c]
The field keeps the *where*; G is only *how much* (acetylcholine / noradrenaline in Astra's
reading, both of which reduce spike-frequency adaptation).

Conditions
  none            no fatigue
  fixed G         G in {0.1, 0.3, 0.6, 1, 2}
  adaptive        the LC-like loop: G = G_max * (1 - exp(-since/kappa)), where `since` is how
                  long thinking has gone without getting closer to the question. Progress lowers
                  the gain (stay with it), stagnation raises it (let go).
  gated           fixed G, but a visit that got closer to the question does not tire the concept
  adaptive_gated  both

Applying the same fatigue to every concept (a global fatigue *value*) cannot change any
choice, since every candidate's strength drops by the same amount, so it is not run.

    python experiments/fatigue_gain.py [--quick]
"""
import argparse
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

CONDS = {"none": None}
for G in (0.1, 0.3, 0.6, 1.0, 2.0, 4.0, 8.0, 16.0):
    CONDS[f"fixed G={G}"] = dict(mode="fixed", G=G, tau=10.0)
CONDS["adaptive (G 0 -> 2 as progress stalls)"] = dict(mode="adaptive", G_min=0.0, G_max=2.0, kappa=4.0, tau=10.0)
CONDS["adaptive (G 0 -> 8 as progress stalls)"] = dict(mode="adaptive", G_min=0.0, G_max=8.0, kappa=4.0, tau=10.0)
CONDS["gated, G=0.6"] = dict(mode="gated", G=0.6, tau=10.0)
CONDS["adaptive + gated"] = dict(mode="adaptive_gated", G_min=0.0, G_max=2.0, kappa=4.0, tau=10.0)
CONDS["adaptive, inverted (progress raises G)"] = "inverted"


R = {}
t0 = time.time()
for gate in ("flow", "veto", "boost"):
    R[gate] = {}
    for name, fat in CONDS.items():
        runs = []
        for W, s, t, seed in tasks:
            if fat == "inverted":  # control: the same loop with the sign flipped
                th = Thinker(W, s, t, gate, seed, fatigue=dict(mode="adaptive", G_min=2.0, G_max=0.0,
                                                               kappa=4.0, tau=10.0))
            else:
                th = Thinker(W, s, t, gate, seed, fatigue=fat)
            r = th.run()
            r["meanG"] = statistics.mean(th.G_trace) if th.G_trace else 0.0
            runs.append(r)
        reached = [r for r in runs if r["reached"]]
        R[gate][name] = {
            "answered": round(len(reached) / len(runs), 3),
            "mean_thoughts_when_answered": round(statistics.mean(r["steps"] for r in reached), 1) if reached else None,
            "repeat_share": round(statistics.mean(1 - len(set(r["path"])) / len(r["path"]) for r in runs), 3),
            "mean_G": round(statistics.mean(r["meanG"] for r in runs), 3),
        }
        print(gate, name, R[gate][name], flush=True)
R["meta"] = {"worlds": WORLDS, "questions_per_world": Q, "seconds": round(time.time() - t0, 1)}
out = os.path.join(os.path.dirname(__file__), "..", "results", "fatigue_gain_quick.json" if a.quick else "fatigue_gain.json")
json.dump(R, open(out, "w"), indent=1)
print("done", R["meta"])
