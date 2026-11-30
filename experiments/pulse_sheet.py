"""E7 · A sheet of seesaws: local recovery, lateral doubt, one global knob.

Every condition is matched to the same number of reads per tick (bisection on the firing
threshold), on the same precomputed worlds, so differences are about *where and when* the
sheet looks, never about how much. Paired differences against the full sheet, mean +- SEM
over worlds.

python experiments/pulse_sheet.py          # ~6 min, writes results/pulse_sheet.json + .png
python experiments/pulse_sheet.py --quick  # ~40 s
"""
import json, sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gating.pulse_sheet import make_world, run, match_budget

QUICK = "--quick" in sys.argv
SEEDS = 8 if QUICK else 24
BUDGETS = [12] if QUICK else [6, 12, 20]
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def paired(r, ref):
    d = 100 * (r["acc_seed"] - ref["acc_seed"])
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def main():
    t0 = time.time()
    W = make_world(seeds=SEEDS)
    out = dict(seeds=SEEDS, K=int(W["K"]), T=int(W["T"]), period=int(W["period"]), budgets={})
    for B in BUDGETS:
        full = match_budget(W, B)
        rng = np.random.default_rng(0)
        shuffled = np.array([rng.permutation(t) for t in full["tau"]])
        med = float(np.median(full["tau"]))
        conds = [
            ("local", "one shared recovery time, tau = 3", dict(local="shared", tau_values=3.0)),
            ("local", f"one shared recovery time, the learned median ({med:.2f})", dict(local="shared", tau_values=med)),
            ("local", "learned recovery times shuffled across units", dict(local="shuffled", tau_values=shuffled)),
            ("local", "no fatigue at all (G = 0)", dict(G=0.0)),
            ("local", "reference: learned, and never reads a stale sample", dict(never_stale=True)),
            ("lateral", "no lateral links", dict(lateral="none")),
            ("lateral", "same number of links, to random units", dict(lateral="random")),
            ("global", "no global signal (fixed threshold)", dict(glob="none")),
            ("global", "same signal, shifted by half a storm cycle", dict(glob="shifted", mod_series=np.roll(full["mod_log"], W["period"], 0))),
            ("global", "sign flipped (surprise calms)", dict(glob="flipped")),
            ("global", "signal turns fatigue weight G instead", dict(knob="G")),
            ("global", "signal turns belief leak instead", dict(knob="leak")),
        ]
        rows = []
        for layer, name, kw in conds:
            r = match_budget(W, B, **kw)
            d, se = paired(r, full)
            rows.append(dict(layer=layer, condition=name, acc=r["acc"], reads=r["reads_per_tick"],
                             stale=r["stale_share"], d_vs_full=d, sem=se))
            print(f"B={B:>2} {layer:8s} {name:52s} acc {100*r['acc']:.2f}%  stale {100*r['stale_share']:4.1f}%  vs full {d:+.2f} ± {se:.2f}", flush=True)
        # phase split for the full sheet and its global ablation (all seeds)
        split = {}
        for name, kw in [("full", {}), ("no global signal", dict(glob="none"))]:
            r = full if name == "full" else match_budget(W, B, glob="none")
            split[name] = phase_split(W, dict(kw, theta=r["theta"]))
        R = W["r"]
        tau_by_r = {int(v): [float(np.percentile(full["tau"][R == v], q)) for q in (25, 50, 75)] for v in (1, 2, 4, 8)}
        out["budgets"][str(B)] = dict(full=dict(acc=full["acc"], reads=full["reads_per_tick"], stale=full["stale_share"],
                                                theta=full["theta"]),
                                      rows=rows, phase_split=split, learned_tau_by_refresh=tau_by_r)
        print(f"B={B:>2} full sheet acc {100*full['acc']:.2f}%  stale {100*full['stale_share']:.1f}%   tau by refresh {tau_by_r}", flush=True)
        print(f"     phases {split}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pulse_sheet.json" if not QUICK else "pulse_sheet_quick.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    if not QUICK:
        figure(W)
    print(f"done in {time.time()-t0:.0f}s")


def phase_split(W, kw):
    """Reads per tick and accuracy, calm vs storm, all seeds (recompute with per-tick logging)."""
    st = W["storm"][600:]
    reads_c, reads_s, acc_c, acc_s = [], [], [], []
    for i in range(W["S"]):
        rr = run(W, record=True, record_seed=i, **kw)["rec"]
        a = rr["active"].sum(1)[600:]
        acc = rr["acc_t"][600:]
        reads_c.append(a[~st].mean()); reads_s.append(a[st].mean())
        acc_c.append(acc[~st].mean()); acc_s.append(acc[st].mean())
    return dict(reads_calm=float(np.mean(reads_c)), reads_storm=float(np.mean(reads_s)),
                acc_calm=float(np.mean(acc_c)), acc_storm=float(np.mean(acc_s)))


def figure(W):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    B = 12
    full = match_budget(W, B)
    rr = run(W, record=True, theta=full["theta"])["rec"]
    t0, t1 = 1350, 1650                 # calm -> storm boundary at 1500 (storm on odd periods)
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 2, 1]))
    ext = [t0, t1, 0, W["K"]]
    ax[0].imshow(W["s"][t0:t1, 0].T, aspect="auto", cmap="coolwarm", origin="lower", extent=ext)
    ax[0].set_ylabel("world\n(hidden state)")
    ax[1].imshow(np.tanh(rr["belief"][t0:t1].T / 2), aspect="auto", cmap="coolwarm", origin="lower", extent=ext, vmin=-1, vmax=1)
    ax[1].set_ylabel("belief")
    ax[2].imshow(rr["fatigue"][t0:t1].T, aspect="auto", cmap="Greys", origin="lower", extent=ext, vmin=0, vmax=1)
    ys, xs = np.nonzero(rr["active"][t0:t1].T)
    ax[2].scatter(xs + t0, ys + 0.5, s=3, c="#c8553d")
    ax[2].set_ylabel("units: reads (red)\nfatigue (grey)")
    ax[3].plot(np.arange(t0, t1), rr["active"][t0:t1].sum(1), lw=0.8, color="#2f7f86", label="reads per tick")
    ax[3].set_ylabel("reads per tick", color="#2f7f86")
    a2 = ax[3].twinx()
    a2.plot(np.arange(t0, t1), rr["theta"][t0] - rr["theta"][t0:t1], lw=1.6, color="#c8553d")
    a2.set_ylabel("arousal\n(threshold drop)", color="#c8553d")
    ax[3].axvline(1500, color="k", ls="--", lw=0.8)
    ax[3].set_xlabel("tick (storm begins at the dashed line)")
    for a in ax[:3]:
        a.axvline(1500, color="k", ls="--", lw=0.8)
    fig.suptitle("E7 · one sheet of seesaws reading a ring world (seed 0, 12 reads per tick on average)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pulse_sheet.png"), dpi=110)


if __name__ == "__main__":
    main()
