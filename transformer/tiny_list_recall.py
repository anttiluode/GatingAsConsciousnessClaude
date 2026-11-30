"""E6 · Attention fatigue in a real transformer: list recall with an exact checker.

A tiny Qwen2-architecture model (same attention code path as the Qwen models Antti runs)
is trained from scratch on CPU to read a list of N distinct items and then write every item
exactly once, in any order:

    BOS  i1 i2 ... iN  SEP  (the same items, any order)  EOS

It is trained on N = 4..12 and tested on N up to 24, where it starts to repeat and forget.
Then, without touching the weights, attention fatigue (transformer/fatigue_attention.py) is
switched on with one global gain G: fixed, or set by a loop that raises G while the output
repeats itself (and the same loop with its sign flipped).

Checker: the output is correct only if every listed item appears exactly once and nothing else.

    python transformer/tiny_list_recall.py           # trains (~minutes on CPU) and evaluates
    python transformer/tiny_list_recall.py --quick
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformer.fatigue_attention import STATE, generate, install  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--steps", type=int, default=None)
ap.add_argument("--only", default=None, help="run only conditions whose name contains this; merge into the results file")
a = ap.parse_args()

PAD, BOS, SEP, EOS = 0, 1, 2, 3
N_ITEMS = 64
V = 4 + N_ITEMS
TRAIN_N = (4, 12)
HERE = os.path.dirname(__file__)
CKPT = os.path.join(HERE, "tiny_list_recall.pt")
torch.manual_seed(0)
random.seed(0)
torch.set_num_threads(max(1, os.cpu_count() or 1))


def make(n, rng):
    items = rng.sample(range(4, 4 + N_ITEMS), n)
    answer = items[:]
    rng.shuffle(answer)
    return [BOS] + items + [SEP], answer + [EOS]


def build_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=V, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=True, pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS)
    return Qwen2ForCausalLM(cfg)


def train(model, steps):
    rng = random.Random(1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    model.train()
    t0 = time.time()
    for step in range(steps):
        batch, labels = [], []
        for _ in range(64):
            p, ans = make(rng.randint(*TRAIN_N), rng)
            seq = p + ans
            batch.append(seq)
            labels.append([-100] * len(p) + ans)
        L = max(map(len, batch))
        ids = torch.tensor([s + [PAD] * (L - len(s)) for s in batch])
        lab = torch.tensor([l + [-100] * (L - len(l)) for l in labels])
        att = (ids != PAD).long()
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()


def score(items, out):
    body = [t for t in out if t != EOS]
    got = [t for t in body if t in items]
    return dict(exact=(sorted(body) == sorted(items)),
                coverage=len(set(got)) / len(items),
                duplicates=len(got) - len(set(got)),
                foreign=len(body) - len(got))


def evaluate(model, n, lists, cond):
    rng = random.Random(1000 + n)
    res = []
    for _ in range(lists):
        p, _ = make(n, rng)
        items = p[1:-1]
        mode = cond["mode"]
        where = cond.get("where", "attention")
        STATE.reset(G=cond.get("G", 0.0), decay=cond.get("decay", 0.9), enabled=(mode != "off" and where == "attention"),
                    only_first=len(p) if cond.get("prompt_only", True) else None)
        seen, since = set(), [0]

        def on_token(tok, step):
            # progress = a new listed item; a repeat or a stray token is no progress
            if tok in items and tok not in seen:
                seen.add(tok)
                since[0] = 0
            else:
                since[0] += 1
            if mode == "adaptive":
                STATE.G = cond["G_max"] * (1 - math.exp(-since[0] / cond["kappa"]))
            elif mode == "inverted":   # control: the loop with its sign flipped
                STATE.G = cond["G_max"] * math.exp(-since[0] / cond["kappa"])
            return False

        if mode in ("adaptive",):
            STATE.G = 0.0
        if mode == "inverted":
            STATE.G = cond["G_max"]
        counts = {}

        def logit_bias(lg):
            # output-level fatigue: every token already written loses G per earlier use
            if where != "output" or not counts:
                return lg
            lg = lg.clone()
            for tok, c in counts.items():
                lg[tok] -= STATE.G * c
            return lg

        def on_token_counted(tok, step):
            counts[tok] = counts.get(tok, 0) + 1
            return on_token(tok, step)

        out = generate(model, torch.tensor([p]), max_new_tokens=2 * n + 4, eos_id=EOS,
                       on_token=on_token_counted, logit_bias=logit_bias)
        res.append(score(items, out))
    return {k: round(sum(r[k] for r in res) / len(res), 3) for k in res[0]}


def main():
    install()
    model = build_model()
    steps = a.steps or (300 if a.quick else 3000)
    if os.path.exists(CKPT) and not a.quick:
        model.load_state_dict(torch.load(CKPT))
        model.eval()
        print("loaded", CKPT)
    else:
        train(model, steps)
        if not a.quick:
            torch.save(model.state_dict(), CKPT)
    model.set_attn_implementation("fatigue")
    conds = {"off (plain model)": dict(mode="off")}
    for G in (0.5, 1.0, 2.0, 4.0, 8.0):
        conds[f"fixed G={G}"] = dict(mode="fixed", G=G)
    conds["adaptive: G 0 -> 8 while repeating"] = dict(mode="adaptive", G_max=8.0, kappa=1.0)
    conds["inverted: G 8 -> 0 while repeating"] = dict(mode="inverted", G_max=8.0, kappa=1.0)
    conds["fixed G=4, all positions (not just the list)"] = dict(mode="fixed", G=4.0, prompt_only=False)
    for G in (0.5, 2.0, 8.0):
        conds[f"OUTPUT fatigue, fixed G={G}"] = dict(mode="fixed", G=G, where="output")
    conds["OUTPUT fatigue, adaptive G 0 -> 8"] = dict(mode="adaptive", G_max=8.0, kappa=1.0, where="output")
    conds["OUTPUT fatigue, inverted G 8 -> 0"] = dict(mode="inverted", G_max=8.0, kappa=1.0, where="output")
    Ns = (8, 12, 16, 20, 24) if not a.quick else (8, 16)
    lists = 120 if not a.quick else 20
    out = os.path.join(HERE, "..", "results", "transformer_quick.json" if a.quick else "transformer.json")
    R = {"train_N": TRAIN_N, "lists_per_N": lists, "results": {}}
    if a.only and os.path.exists(out):
        R = json.load(open(out))
    for name, cond in conds.items():
        if a.only and a.only not in name:
            continue
        R["results"][name] = {}
        for n in Ns:
            R["results"][name][f"N={n}"] = evaluate(model, n, lists, cond)
        print(name, R["results"][name], flush=True)
    json.dump(R, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
