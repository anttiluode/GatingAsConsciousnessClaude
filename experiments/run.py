"""Run every experiment and write results/results.json.

    python experiments/run.py           # 5 worlds x 80 questions
    python experiments/run.py --quick

E1  Can a gate steer a train of thought to a question's answer? Which kind of gate?
E2  The twin test (Astra's open experiment). Two copies share all future noise and
    differ in one decision at step t0: the gate rejects the thought the original
    accepted ('gate'), or that thought simply never surfaces ('input'). Do the
    trains diverge, how long does the difference last, does the outcome change?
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
WORLDS = 2 if a.quick else 5
Q = 20 if a.quick else 80
GATES = ["flow", "boost", "veto", "veto_blind", "veto_self", "veto_unease", "boost_self"]

tasks = []
for wi in range(WORLDS):
    W = World(100 + wi)
    rng = np.random.default_rng(900 + wi)
    for q in range(Q):
        s, t = W.task(rng)
        tasks.append((W, s, t, 10_000 * wi + q))


def summarize(runs):
    reached = [r for r in runs if r["reached"]]
    steps = sum(r["steps"] for r in runs)
    return {
        "reached": len(reached), "runs": len(runs),
        "mean_steps_when_reached": round(statistics.mean(r["steps"] for r in reached), 1) if reached else None,
        "vetoes_per_step": round(sum(r["vetoes"] for r in runs) / max(1, steps), 3),
        "intrusions_per_step": round(sum(r["intrusions"] for r in runs) / max(1, steps), 3),
        "revisit_share": round(statistics.mean(1 - len(set(r["path"])) / len(r["path"]) for r in runs), 3),
    }


t0 = time.time()
R = {"E1_gates": {}, "E2_twins": {}}

# matched rejection rate for the content-blind control
probe = [Thinker(W, s, t, "veto", seed).run() for W, s, t, seed in tasks]
considered = sum(r["vetoes"] + (r["steps"] - r["intrusions"]) for r in probe)
blind_p = sum(r["vetoes"] for r in probe) / considered
R["blind_rejection_rate"] = round(blind_p, 4)

for g in GATES:
    runs = [Thinker(W, s, t, g, seed, blind_p=blind_p).run() for W, s, t, seed in tasks]
    R["E1_gates"][g] = summarize(runs)
    print("E1", g, R["E1_gates"][g], flush=True)


def pad(path, n):
    return path + [path[-1]] * (n - len(path))


def shared_noise_twins(g, t_int):
    """E2a: twins share ALL future noise. Do they go on to notice different things?"""
    out = {"gate": [], "input": []}
    for W, s, t, seed in tasks:
        th = Thinker(W, s, t, g, seed, blind_p=blind_p)
        orig = th.run()
        if orig["reached"] and orig["steps"] <= t_int + 1:
            continue
        for kind in out:
            tw = th.run(intervene=(t_int, kind))
            a, b = set(orig["path"][t_int + 1:]), set(tw["path"][t_int + 1:])
            out[kind].append(dict(overlap=len(a & b) / max(1, len(a | b)),
                                  outcome=orig["reached"] != tw["reached"]))
    return {k: {"pairs": len(v),
                "later_thoughts_shared": round(statistics.mean(x["overlap"] for x in v), 3),
                "outcome_changed": round(statistics.mean(x["outcome"] for x in v), 3)} for k, v in out.items()}


WINDOWS = {"steps_1_5": (1, 6), "steps_6_15": (6, 16), "steps_16_30": (16, 31)}
M = 8 if a.quick else 24


def tv(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys)


def dist(paths, t_int, lo, hi):
    c = {}
    n = 0
    for pth in paths:
        pth = pad(pth, t_int + hi + 1)
        for i in range(t_int + lo, t_int + hi):
            c[pth[i]] = c.get(pth[i], 0) + 1
            n += 1
    return {k: v / n for k, v in c.items()}


def reproducible_influence(g, t_int, subset):
    """E2b: flip one decision at t_int, then let the future noise vary (M draws).
    Influence = how far the distribution of later thoughts moves, minus how far it
    moves between two unflipped ensembles (the noise floor)."""
    acc = {k: {w: [] for w in WINDOWS} for k in ("gate", "input")}
    reach = {k: [] for k in ("none", "gate", "input")}
    for W, s, t, seed in subset:
        th = Thinker(W, s, t, g, seed, blind_p=blind_p)
        orig = th.run()
        if orig["reached"] and orig["steps"] <= t_int + 1:
            continue
        f1 = [seed * 1000 + 1 + m for m in range(M)]
        f2 = [seed * 1000 + 500 + m for m in range(M)]
        A = [th.run(future_seed=f, split=t_int) for f in f1]
        A2 = [th.run(future_seed=f, split=t_int) for f in f2]
        X = {k: [th.run(intervene=(t_int, k), future_seed=f) for f in f2] for k in ("gate", "input")}
        reach["none"].append(statistics.mean(r["reached"] for r in A2))
        for k in X:
            reach[k].append(statistics.mean(r["reached"] for r in X[k]))
        for w, (lo, hi) in WINDOWS.items():
            pa = dist([r["path"] for r in A], t_int, lo, hi)
            floor = tv(pa, dist([r["path"] for r in A2], t_int, lo, hi))
            for k in X:
                acc[k][w].append(tv(pa, dist([r["path"] for r in X[k]], t_int, lo, hi)) - floor)
    res = {k: {w: round(statistics.mean(v), 4) for w, v in acc[k].items()} for k in acc}
    res["reach_prob"] = {k: round(statistics.mean(v), 3) for k, v in reach.items()}
    res["questions"] = len(reach["none"])
    return res


subset = [x for i, x in enumerate(tasks) if (x[3] % 10_000) < (10 if a.quick else 40)]
for g in GATES:
    R["E2_twins"][g] = {"shared_noise": shared_noise_twins(g, 3),
                        "reproducible": reproducible_influence(g, 3, subset)}
    print("E2", g, json.dumps(R["E2_twins"][g]), flush=True)

R["meta"] = {"worlds": WORLDS, "questions_per_world": Q, "seconds": round(time.time() - t0, 1)}
out = os.path.join(os.path.dirname(__file__), "..", "results", "results_quick.json" if a.quick else "results.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(R, open(out, "w"), indent=1)
print("done", R["meta"])
