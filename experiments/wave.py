"""E4 · Who sets the direction of a travelling wave: fatigue (history) or wiring (structure)?

    python experiments/wave.py          # writes results/wave.json and results/wave.png
    python experiments/wave.py --quick

Sheet: annulus of 96 angles x 5 rings (gating/sheet.py), theta=0.3, c=1.2, tau=12,
where a single cued pulse travels around cleanly.

A. Reflect the fatigue. A wave is cued counterclockwise and allowed to settle (150 steps).
   A twin gets the identical activity with only its fatigue reflected. Both run 250 more
   steps. Wiring: isotropic, axial (the paper's circular axons: around, either way) and
   chiral with twist eps favouring the ORIGINAL (counterclockwise) direction, so the
   reflected twin has to travel against the twist. Swept over eps and fatigue strength c.
B. The fork. A symmetric patch with no fatigue cue and small noise. Which way does it go?
   Fraction counterclockwise vs twist eps (many noise seeds).
C. Circular axons. Does axial wiring help a wave keep travelling around? Fraction of a
   (theta, c, tau) grid where a cued pulse makes at least one clean turn, and its speed.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gating.sheet import Sheet  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
BASE = dict(theta=0.3, c=1.2, tau=12.0)
ALPHA = 1.0
R = {"base": BASE, "alpha_axial": ALPHA}


def turns(trace):
    return trace[-1] / (2 * np.pi) if trace else 0.0


def reflect_test(wiring, eps=0.0, c=BASE["c"], warm=150, cont=250):
    S = Sheet(wiring=wiring, alpha=ALPHA if wiring != "isotropic" else 0.0, eps=eps,
              theta=BASE["theta"], c=c, tau=BASE["tau"])
    u, v = S.patch(0.0, fatigue_side="cw")
    u, v, tr, alive = S.run(u, v, warm)
    if not alive:
        return dict(alive=False)
    w_turns = turns(tr)
    _, _, t1, al1 = S.run(u.copy(), v.copy(), cont)
    _, _, t2, al2 = S.run(u.copy(), S.reflect_fatigue(u, v), cont)
    tw = np.array(t2) / (2 * np.pi) if t2 else np.zeros(1)
    if al2 and tw[-1] < -0.25:
        fate = "reversed and kept going"
    elif not al2 and tw.min() < -0.1:
        fate = "reversed, then died"
    elif al2 and tw[-1] > 0.25:
        fate = "kept the original direction"
    else:
        fate = "died without moving" if not al2 else "stalled"
    return dict(alive=True, warm_turns=round(w_turns, 3),
                original_turns=round(turns(t1), 3), original_alive=al1,
                twin_turns=round(turns(t2), 3), twin_alive=al2, twin_fate=fate,
                twin_reversed_distance=round(float(-tw.min()), 3), twin_lifetime=len(t2),
                traces=dict(original=[round(x / (2 * np.pi), 4) for x in t1],
                            twin=[round(x / (2 * np.pi), 4) for x in t2]))


# ---------------------------------------------------------------- A
A = {}
eps_list = [0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5] if not a.quick else [0.0, 0.02, 0.2]
c_list = [0.9, 1.2, 1.6] if not a.quick else [1.2]
A["isotropic"] = reflect_test("isotropic")
A["axial"] = reflect_test("axial")
A["chiral"] = {}
for c in c_list:
    for eps in eps_list:
        r = reflect_test("chiral", eps=eps, c=c)
        A["chiral"][f"c={c}, eps={eps}"] = r
        print("A", c, eps, {k: v for k, v in r.items() if k != "traces"}, flush=True)
print("A iso", {k: v for k, v in A["isotropic"].items() if k != "traces"})
print("A axial", {k: v for k, v in A["axial"].items() if k != "traces"})
R["A_reflect_fatigue"] = A

# ---------------------------------------------------------------- B
B = {}
seeds = 40 if not a.quick else 8
cases = [("isotropic", 0.0, nz) for nz in (0.01, 0.03, 0.05, 0.08)] + [("axial", 0.0, 0.01)] + \
        [("chiral", e, 0.01) for e in (0.02, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1)] + \
        [("chiral", e, 0.05) for e in (0.01, 0.02, 0.05)]
for wiring, eps, nz in cases:
    ccw = cw = split = died = 0
    for sd in range(seeds):
        S = Sheet(wiring=wiring, alpha=ALPHA if wiring != "isotropic" else 0.0, eps=eps,
                  noise=nz, seed=1000 + sd, **BASE)
        u, v = S.patch(0.0)                    # symmetric: no fatigue cue
        u, v, tr, alive = S.run(u, v, 300)
        nseg = S.segments(u)
        if not alive:
            died += 1
        elif nseg != 1:
            split += 1
        elif turns(tr) > 0.25:
            ccw += 1
        elif turns(tr) < -0.25:
            cw += 1
        else:
            split += 1
    key = (wiring if wiring != "chiral" else f"chiral eps={eps}") + f", noise {nz}"
    B[key] = dict(counterclockwise=ccw, clockwise=cw, split_both_ways=split, died=died, runs=seeds)
    print("B", key, B[key], flush=True)
R["B_fork"] = B

# ---------------------------------------------------------------- C
C = {}
grid = [(th, c, tau) for th in (0.27, 0.3, 0.33) for c in (0.9, 1.2, 1.6, 2.2) for tau in (8.0, 12.0, 20.0)]
if a.quick:
    grid = grid[::4]
for wiring in ("isotropic", "axial"):
    ok, speeds = 0, []
    for th, c, tau in grid:
        S = Sheet(wiring=wiring, alpha=ALPHA if wiring == "axial" else 0.0, theta=th, c=c, tau=tau)
        u, v = S.patch(0.0, fatigue_side="cw")
        u, v, tr, alive = S.run(u, v, 400)
        nseg = S.segments(u)
        if alive and nseg == 1 and turns(tr) >= 1.0 and np.mean(np.diff(tr) > 0) > 0.95:
            ok += 1
            speeds.append(turns(tr) / 400)
    C[wiring] = dict(clean_travel=ok, settings=len(grid),
                     mean_turns_per_100_steps=round(100 * float(np.mean(speeds)), 3) if speeds else None)
    print("C", wiring, C[wiring], flush=True)
R["C_circular_axons"] = C

json.dump(R, open(os.path.join(OUT, "wave_quick.json" if a.quick else "wave.json"), "w"), indent=1)

# ---------------------------------------------------------------- figure
if not a.quick:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [("isotropic wiring", A["isotropic"]), ("axial (circular axons)", A["axial"])]
    panels.append(("chiral twist eps=0.05 (c=1.2)", A["chiral"]["c=1.2, eps=0.05"]))
    for ax, (title, r) in zip(axes, panels):
        if r.get("alive"):
            ax.plot(r["traces"]["original"], color="#c8553d", label="original")
            ax.plot(r["traces"]["twin"], color="#2f7f86", label="twin: fatigue reflected")
            if not r["twin_alive"]:
                tx = len(r["traces"]["twin"]) - 1
                ax.plot([tx], [r["traces"]["twin"][-1]], "x", color="#2f7f86", ms=10, mew=2)
                ax.annotate("twin's wave dies", (tx, r["traces"]["twin"][-1]), textcoords="offset points",
                            xytext=(8, -14), fontsize=9, color="#2f7f86")
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("steps after the reflection")
        ax.set_ylabel("turns (+ = counterclockwise)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Same visible activity, fatigue reflected: does the wave reverse against its wiring?", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "wave.png"), dpi=130)
print("done")
