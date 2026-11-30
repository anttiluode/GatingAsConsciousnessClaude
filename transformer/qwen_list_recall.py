"""E6 on a real model: attention fatigue in Qwen, word-list recall with an exact checker.

Run on your own GPU (RTX 3060 12 GB is plenty for 0.5B-1.7B models):

    pip install torch transformers accelerate
    python transformer/qwen_list_recall.py --model Qwen/Qwen2.5-0.5B-Instruct
    python transformer/qwen_list_recall.py --model Qwen/Qwen3-1.7B --n 40 60 80

The model sees a list of N distinct words and is asked to write each exactly once, one per
line, then END. Attention fatigue (transformer/fatigue_attention.py) applies only to the list's
own tokens: as the model attends to a word while writing it, that word tires, and one global
gain G sets how much the tiredness counts. Conditions: plain model, fixed G, an adaptive loop
(G rises while the model repeats itself or writes words not on the list), the same loop with its
sign flipped, and OUTPUT fatigue (the same gain applied to the logits of list tokens already
written, i.e. a frequency penalty), which on the tiny model worked where attention fatigue failed.

Checker: correct only if the written set equals the list, with no repeats and nothing extra.
Writes results/qwen_<model>.json.
"""
import argparse
import json
import math
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformer.fatigue_attention import STATE, generate, install  # noqa: E402

WORDS = """apple river candle mirror pencil garden window ladder rocket violin tiger blanket
anchor button castle dragon engine forest guitar hammer island jacket kettle lemon magnet
needle orange parrot quilt rabbit saddle tomato umbrella velvet wagon yogurt zipper bottle
camera desert feather glacier harbor igloo jungle kitten lantern meadow napkin oyster pillow
pyramid raven shovel teapot tunnel valley walnut whistle anvil barrel cactus dolphin falcon
goblet helmet iceberg jigsaw koala lobster marble nectar orchid pepper quartz rhubarb sponge
thimble turnip vortex wallet yacht zebra acorn beacon cobweb dagger emerald fossil gravel""".split()


def parse(text):
    text = text.split("END")[0]
    out = []
    for line in re.split(r"[\n,]", text):
        w = re.sub(r"[^a-z]", "", line.lower())
        if w:
            out.append(w)
    return out


def score(items, words):
    got = [w for w in words if w in items]
    return dict(exact=(sorted(words) == sorted(items)), coverage=len(set(got)) / len(items),
                duplicates=len(got) - len(set(got)), foreign=len(words) - len(got))


def build_prompt(tok, items):
    head = "Here is a list of words:\n"
    body = "\n".join(items)
    tail = "\n\nWrite every word from the list exactly once, one per line, in any order. Then write END."
    msgs = [{"role": "user", "content": head + body + tail}]
    kw = {"enable_thinking": False} if "qwen3" in tok.name_or_path.lower() else {}
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    ids = tok(full, return_tensors="pt").input_ids
    # locate the list's tokens: everything between the end of `head` and the start of `tail`
    a = full.index(head) + len(head)
    b = full.index(tail)
    enc = tok(full, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    span = [i for i, (s, e) in enumerate(offs) if s >= a and e <= b]
    return ids, (min(span), max(span) + 1)


def run(model, tok, items, cond, max_new):
    ids, span = build_prompt(tok, items)
    ids = ids.to(model.device)
    mode = cond["mode"]
    where = cond.get("where", "attention")
    STATE.reset(G=cond.get("G", 0.0), decay=cond.get("decay", 0.9), enabled=(mode != "off" and where == "attention"),
                span=span)
    # token-level output fatigue: only tokens of the list that contain letters
    # (fix: the list span also holds the newline tokens, which must never be tired)
    list_tokens = {t for t in ids[0, span[0]:span[1]].tolist() if re.search(r"[A-Za-z]", tok.decode([t]))}
    counts = {}
    # word-level output fatigue, prefix-safe and format-robust:
    # the first token of each listed word in four surface forms (bare, space, Capitalised, space+Capitalised)
    forms = (lambda w: w, lambda w: " " + w, lambda w: w.capitalize(), lambda w: " " + w.capitalize())
    first = [{} for _ in forms]        # form -> word -> first token id
    owners = [{} for _ in forms]       # form -> first token id -> words starting with it
    for fi, f in enumerate(forms):
        for w in items:
            t0 = tok(f(w), add_special_tokens=False).input_ids
            if t0:
                first[fi][w] = t0[0]
                owners[fi].setdefault(t0[0], set()).add(w)
    written = {}
    dump = {"text": ""}
    if mode == "adaptive":
        STATE.G = 0.0
    if mode == "inverted":
        STATE.G = cond["G_max"]
    text, seen, since, n_words = [""], set(), [0], [0]

    def logit_bias(lg):
        if where == "output" and counts:
            lg = lg.clone()
            for tk, c in counts.items():
                lg[tk] -= STATE.G * c
        elif where == "output_word" and written and (text[0] == "" or not text[0][-1].isalpha()):
            # at any word boundary (after a newline, space, comma, "1." ...): tire the first token of each
            # word already written, unless an unwritten listed word starts with that same token
            done = set(w for w in written if w in items)
            lg = lg.clone()
            hit = set()
            for w, c in written.items():
                for fi in range(len(forms)):
                    t0 = first[fi].get(w)
                    if t0 is None or t0 in hit:
                        continue
                    if owners[fi][t0] - done:      # shared with a word still to write: leave it alone
                        continue
                    lg[t0] -= STATE.G * c
                    hit.add(t0)
        return lg

    def on_token(t, step):
        if t in list_tokens:
            counts[t] = counts.get(t, 0) + 1
        text[0] += tok.decode([t])
        words = parse(text[0])
        # a word is complete once any non-letter follows it (newline, comma, space...), so comma lists don't lag
        complete = words if (text[0] and not text[0][-1].isalpha()) else words[:-1]
        while n_words[0] < len(complete):          # a word was just finished
            w = complete[n_words[0]]
            n_words[0] += 1
            written[w] = written.get(w, 0) + 1
            if w in items and w not in seen:
                seen.add(w)
                since[0] = 0
            else:
                since[0] += 1
        if mode == "adaptive":
            STATE.G = cond["G_max"] * (1 - math.exp(-since[0] / cond["kappa"]))
        elif mode == "inverted":
            STATE.G = cond["G_max"] * math.exp(-since[0] / cond["kappa"])
        return "END" in text[0]

    generate(model, ids, max_new_tokens=max_new, eos_id=tok.eos_token_id, on_token=on_token, logit_bias=logit_bias)
    r = score(items, parse(text[0]))
    r["_text"] = text[0]
    return r


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, nargs="+", default=[20, 40, 60])
    ap.add_argument("--lists", type=int, default=30)
    ap.add_argument("--only", nargs="+", default=None, help="run only conditions whose name contains any of these")
    ap.add_argument("--dump", action="store_true", help="write the raw text of looping/strayed lists to results/")
    a = ap.parse_args()
    install()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if torch.cuda.is_available()
                                                 else torch.float32, attn_implementation="fatigue")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    conds = {"off (plain model)": dict(mode="off")}
    for G in (0.5, 1.0, 2.0, 4.0, 8.0):
        conds[f"fixed G={G}"] = dict(mode="fixed", G=G)
    conds["adaptive: G 0 -> 8 while repeating"] = dict(mode="adaptive", G_max=8.0, kappa=1.0)
    conds["inverted: G 8 -> 0 while repeating"] = dict(mode="inverted", G_max=8.0, kappa=1.0)
    for G in (0.5, 2.0, 8.0):
        conds[f"OUTPUT fatigue, fixed G={G}"] = dict(mode="fixed", G=G, where="output")
    conds["OUTPUT fatigue, adaptive G 0 -> 8"] = dict(mode="adaptive", G_max=8.0, kappa=1.0, where="output")
    for G in (2.0, 8.0):
        conds[f"OUTPUT word fatigue (prefix-safe, any format), fixed G={G}"] = dict(mode="fixed", G=G,
                                                                                   where="output_word")
    conds["OUTPUT word fatigue (prefix-safe, any format), adaptive G 0 -> 8"] = dict(
        mode="adaptive", G_max=8.0, kappa=1.0, where="output_word")
    tag = re.sub(r"[^A-Za-z0-9.]+", "_", a.model) + (f"_lists{a.lists}" if a.lists != 30 else "")
    out = os.path.join(os.path.dirname(__file__), "..", "results", "qwen_" + tag + ".json")
    R = {"model": a.model, "lists_per_N": a.lists, "results": {}}
    if os.path.exists(out):                 # fix: never wipe earlier conditions, merge into them
        R = json.load(open(out))
        R.setdefault("results", {})
    dump_path = os.path.join(os.path.dirname(__file__), "..", "results", "qwen_" + tag + "_failures.txt")
    for name, cond in conds.items():
        if a.only and not any(o in name for o in a.only):
            continue
        R["results"][name] = {}
        for n in a.n:
            rng = random.Random(1000 + n)
            rs = []
            for li in range(a.lists):
                items = rng.sample(WORDS, n)
                r = run(model, tok, items, cond, max_new=n * 6 + 20)
                if a.dump and (r["duplicates"] > 0 or r["foreign"] > 2):
                    with open(dump_path, "a", encoding="utf-8") as fh:
                        fh.write(f"=== {name} | N={n} | list {li} | dup={r['duplicates']} foreign={r['foreign']}\n")
                        fh.write(r["_text"][:3000] + "\n\n")
                rs.append(r)
            R["results"][name][f"N={n}"] = {k: round(sum(r[k] for r in rs) / len(rs), 3)
                                             for k in rs[0] if not k.startswith("_")}
        print(name, R["results"][name], flush=True)
        json.dump(R, open(out, "w"), indent=1)   # save after every condition
    print("wrote", out)


if __name__ == "__main__":
    main()
