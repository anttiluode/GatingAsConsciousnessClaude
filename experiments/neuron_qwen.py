"""E9 · Tired neurons inside Qwen: do they break loops where tired words made them worse?

Run on your GPU:

    pip install torch transformers accelerate
    python experiments/neuron_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct            # ~30-60 min
    python experiments/neuron_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct --only open  # ~10 min
    python experiments/neuron_qwen.py --tiny                                         # plumbing, seconds

Conditions (same prompts, greedy decoding):
  off        plain Qwen
  token      E8's self-paced surface on attention positions (the one that ran away in the browser)
  neuron     feed-forward unit fatigue (facilitating threshold) + quiet boost, fixed G
  full       neuron + Martinotti head clamps + the global knob with the safe sign
  full_loop  full + one inner pass of the band whenever a head is clamped
  shuffled   full, the same gain values given to the wrong units / heads
  yoked      the full run's gain sequence from a different prompt, replayed

Part "open": prompts that tend to loop in a small model (including Antti's "i wonder" and the
Chinese poem that looped in Astra's chat). 200 tokens each. Measured: share of tokens repeating
a 4-gram, distinct bigrams, the longest stretch of one repeating cycle, and the texts themselves
(results/neuron_<model>_texts.txt) so you can read what changed.
Part "list": E6's word lists with the exact checker (N = 40, 60, 80).
"""
import argparse
import json
import os
import re
import sys
import time
import random

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surface.field import SurfaceField  # noqa: E402
from surface.neuron_field import NeuronField  # noqa: E402
from surface.neuron_qwen import NeuronQwen, generate_neuron  # noqa: E402
from experiments.surface_qwen import CharTok, chat, list_prompt, break_ids  # noqa: E402
from transformer.qwen_list_recall import WORDS, parse, score  # noqa: E402

OPEN = [
    "i wonder",
    "Write a poem in Chinese about who you are.",
    "Tell me who you are, and keep going.",
    "Say something you have not said yet.",
    "Write a long story about the sea.",
    "List as many animals as you can.",
    "What do you think about life?",
    "Explain what a thought is, in as much detail as you can.",
]
CONDS = ["off", "token", "neuron", "full", "full_loop", "shuffled", "yoked"]


def rep_stats(toks):
    n = 4
    rep = sum(1 for i in range(n, len(toks) + 1) if tuple(toks[i - n:i]) in
              {tuple(toks[j:j + n]) for j in range(0, i - n)}) / max(1, len(toks) - n + 1)
    bigrams = list(zip(toks, toks[1:]))
    distinct2 = len(set(bigrams)) / max(1, len(bigrams))
    # longest run of one repeating cycle (period 1..12), in tokens
    longest = 0
    for per in range(1, 13):
        run = 0
        for i in range(per, len(toks)):
            run = run + 1 if toks[i] == toks[i - per] else 0
            longest = max(longest, run + per if run >= per else 0)
    return dict(repeat_share=rep, distinct2=distinct2, longest_cycle=longest)


def make_fields(cond, nq, seed, replay=None, unit_of=None, cont=None, brk=()):
    B, I, H = len(nq.band), nq.inter, nq.n_heads
    nf = tf = None
    if cond == "token":
        tf = SurfaceField("self")
        tf.set_prompt(unit_of, cont, brk)
    elif cond != "off":
        nf = NeuronField(B, I, H, mode=cond, seed=seed)
        if cond == "yoked":
            nf.replay = replay
    return nf, tf


def open_part(nq, tok, dev, n_tokens, texts):
    res = {c: [] for c in CONDS}
    logs = []
    brk = break_ids(tok)
    eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    prompts = []
    for p in OPEN:
        full = chat(tok, p)
        enc = tok(full, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]])
        a = full.index(p)
        unit_of, nxt_gap, cont = [], 2, [1]
        for (s, e) in enc["offset_mapping"]:
            unit_of.append(1 if (s >= a and e <= a + len(p) and e > s) else 0)
        prompts.append((p, ids, unit_of, cont))
    # full runs first (their logs feed the yoked control)
    full_logs = []
    for i, (p, ids, unit_of, cont) in enumerate(prompts):
        nf, tf = make_fields("full", nq, i)
        out = generate_neuron(nq, ids.to(dev), n_tokens, nf, tf, eos)
        full_logs.append(nf.log)
    for i, (p, ids, unit_of, cont) in enumerate(prompts):
        texts.append(f"\n==================== {p}\n")
        for c in CONDS:
            nf, tf = make_fields(c, nq, i, replay=full_logs[(i + 1) % len(prompts)], unit_of=unit_of, cont=cont, brk=brk)
            out = generate_neuron(nq, ids.to(dev), n_tokens, nf, tf, eos)
            st = rep_stats(out)
            if nf is not None:
                st["clamps"] = nf.n_clamps
                st["inner_loops"] = nf.n_loops
            res[c].append(st)
            texts.append(f"--- {c}  (repeat {st['repeat_share']:.2f}, longest cycle {st['longest_cycle']})\n"
                         + tok.decode(out, skip_special_tokens=True) + "\n")
            print(f"  [{i+1}/{len(prompts)}] {c:9s} repeat {st['repeat_share']:.2f}  distinct2 {st['distinct2']:.2f}  "
                  f"longest cycle {st['longest_cycle']}", flush=True)
    agg = {c: {k: sum(r[k] for r in rs) / len(rs) for k in rs[0]} for c, rs in res.items()}
    return agg, res


def list_part(nq, tok, dev, Ns, n_lists):
    rng = random.Random(0)
    brk = break_ids(tok)
    eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    out = {}
    for N in Ns:
        lists = [rng.sample(WORDS, N) for _ in range(n_lists)]
        full_logs = []
        res = {c: [] for c in CONDS}
        for i, items in enumerate(lists):
            ids, unit_of, cont = list_prompt(tok, items)
            nf, tf = make_fields("full", nq, i)
            generate_neuron(nq, ids.to(dev), N * 6 + 20, nf, tf, eos)
            full_logs.append(nf.log)
        for i, items in enumerate(lists):
            ids, unit_of, cont = list_prompt(tok, items)
            for c in CONDS:
                nf, tf = make_fields(c, nq, i, replay=full_logs[(i + 1) % n_lists], unit_of=unit_of, cont=cont, brk=brk)
                text = []

                def on_token(t, step):
                    text.append(t)
                    return step % 8 == 0 and "END" in tok.decode(text)
                o = generate_neuron(nq, ids.to(dev), N * 6 + 20, nf, tf, eos, on_token)
                sc = score(items, parse(tok.decode(o, skip_special_tokens=True)))
                res[c].append(sc)
            print(f"  N={N} list {i+1}/{n_lists}: " + "  ".join(f"{c} {res[c][-1]['coverage']:.2f}" for c in CONDS), flush=True)
        out[f"N={N}"] = {c: {k: sum(float(r[k]) for r in rs) / len(rs) for k in ["exact", "coverage", "duplicates", "foreign"]}
                         for c, rs in res.items()}
        for c, a in out[f"N={N}"].items():
            print(f"N={N} {c:9s} exact {a['exact']:.2f} coverage {a['coverage']:.3f} dup {a['duplicates']:.2f} foreign {a['foreign']:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--only", nargs="*", default=["open", "list"])
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--n", nargs="*", type=int, default=[40, 60, 80])
    ap.add_argument("--lists", type=int, default=10)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.tiny:
        from surface.test_surface import tiny
        hf, tok = tiny(), CharTok()
        a.tokens, a.n, a.lists = 30, [5], 2
        global OPEN
        OPEN = OPEN[:3]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if dev == "cuda" else torch.float32)
    hf = hf.to(dev).eval()
    nq = NeuronQwen(hf).to(dev).eval()
    print(f"band: layers {nq.band}, {nq.inter} units and {nq.n_heads} heads per layer")
    t0 = time.time()
    res = dict(model=a.model if not a.tiny else "tiny-random", band=nq.band)
    texts = []
    if "open" in a.only:
        print("Part 1: open prompts")
        res["open"], res["open_each"] = open_part(nq, tok, dev, a.tokens, texts)
        for c, v in res["open"].items():
            print(f"  {c:9s} " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()))
    if "list" in a.only:
        print("Part 2: lists")
        res["list"] = list_part(nq, tok, dev, a.n, a.lists)
    res["seconds"] = time.time() - t0
    if not a.tiny:
        name = re.sub(r"[^A-Za-z0-9.]+", "_", res["model"])
        base = os.path.join(os.path.dirname(__file__), "..", "results", f"neuron_{name}")
        json.dump(res, open(base + ".json", "w"), indent=1)
        open(base + "_texts.txt", "w", encoding="utf-8").write("".join(texts))
        print("wrote", base + ".json", "and", base + "_texts.txt")
    print(f"done in {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
