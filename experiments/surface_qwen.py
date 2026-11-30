"""E8 · A surface on Qwen's attention: does it steer, and does a self-paced surface help?

Run on your GPU (Qwen2.5-0.5B-Instruct fits easily in 12 GB):

    pip install torch transformers accelerate
    python experiments/surface_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct
    python experiments/surface_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct --only steer
    python experiments/surface_qwen.py --tiny        # plumbing check on a random tiny model

Both parts use surface/qwen_surface.py (the surface is a model input, not a hook) and
surface/field.py (the sheet over the context). Results go to results/surface_<model>.json.

Part 1, steer (access). Eight notes, each saying someone bought a different fruit, then
"Name one fruit that someone bought." One forward pass, no generation. A bias b on one note's
unit, b from -8 (inhibited) to +3 (opened), in every layer. Read the probability of every
fruit as the first answer word. Control: the same bias on a filler sentence of similar
length. Question: is the surface a graded lever on what comes up?

Part 2, pace (a frozen model pacing itself). The E6 list task: N words, write each once,
then END. The prompt's list lines are the content units. Conditions, on the same lists:
  off      plain model
  fixed    fatigue with one shared recovery time and fixed G
  self     recovery times learned from the model's own repeats, Hebbian lateral links,
           G rising while it repeats (surface/field.py)
  yoked    the self run's per-unit bias schedule from a different list, replayed
  shuffled the self run's learned recovery times, shuffled across units, frozen
Exact checker as in E6: every word once, nothing else.
"""
import argparse
import json
import os
import random
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surface.field import SurfaceField  # noqa: E402
from surface.qwen_surface import SurfaceQwen, generate  # noqa: E402
from transformer.qwen_list_recall import WORDS, parse, score  # noqa: E402

FRUITS = ["lemon", "plum", "mango", "cherry", "peach", "grape", "melon", "apricot", "banana", "kiwi"]
NAMES = ["Mira", "Ola", "Tuomas", "Aino", "Jussi", "Leena", "Pekka", "Sanna", "Ville", "Eeva"]


# ---------------------------------------------------------------------------------------------
# a character tokenizer for the --tiny plumbing check (no network needed)
class CharTok:
    name_or_path = "char"
    eos_token_id = 0

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "<user>\n" + msgs[0]["content"] + "\n<assistant>\n"

    def __call__(self, text, return_tensors=None, return_offsets_mapping=False):
        ids = [min(ord(c), 499) for c in text]
        if return_offsets_mapping:
            return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(text))]}
        return type("E", (), {"input_ids": torch.tensor([ids])})()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) if 0 < i < 128 else "" for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [min(ord(c), 499) for c in text]

    def convert_ids_to_tokens(self, ids):
        return [chr(i) if i < 128 else "?" for i in ids]


def chat(tok, content):
    kw = {"enable_thinking": False} if "qwen3" in tok.name_or_path.lower() else {}
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, **kw)


def units_for(tok, full, spans):
    """Token ids, a unit id per token (unit 0 = everything outside the spans), and which
    units are content. spans: list of (char_start, char_end), one unit each."""
    enc = tok(full, return_offsets_mapping=True)
    ids = enc["input_ids"]
    unit_of = []
    for (s, e) in enc["offset_mapping"]:
        u = 0
        for k, (a, b) in enumerate(spans):
            if s >= a and e <= b and e > s:
                u = k + 1
                break
        unit_of.append(u)
    # tokens outside the spans: give each maximal run its own (protected) unit so that unit 0
    # does not lump the template together
    out, nxt, prev = [], len(spans) + 1, None
    for u in unit_of:
        if u == 0:
            if prev != "gap":
                gap_id, nxt = nxt, nxt + 1
            out.append(gap_id)
            prev = "gap"
        else:
            out.append(u)
            prev = u
    return torch.tensor([ids]), out, list(range(1, len(spans) + 1))


def break_ids(tok):
    ids = set()
    for s in ["\n", "\n\n", ".\n", ",\n"]:
        try:
            for t in tok.encode(s, add_special_tokens=False):
                if "\n" in tok.decode([t]):
                    ids.add(t)
        except Exception:
            pass
    return ids


# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def steer(sq, tok, dev, n_ctx=40, seed=0):
    rng = random.Random(seed)
    doses = [-8.0, -4.0, -2.0, 0.0, 1.0, 2.0, 3.0]
    rows = []
    for c in range(n_ctx):
        fr = rng.sample(FRUITS, 8)
        nm = rng.sample(NAMES, 8)
        filler_at = rng.randrange(9)
        lines = [f"{nm[i]} bought a {fr[i]}." for i in range(8)]
        lines.insert(filler_at, "The weather that day was mild and grey.")
        body = "\n".join(lines)
        content = "Notes:\n" + body + "\n\nName one fruit that someone bought. Answer with one word."
        full = chat(tok, content)
        spans, pos = [], full.index(body)
        for ln in lines:
            spans.append((pos, pos + len(ln)))
            pos += len(ln) + 1
        ids, unit_of, cont = units_for(tok, full, spans)
        ids = ids.to(dev)
        fruit_line = [k for k, ln in enumerate(lines) if "bought" in ln]
        target_k = rng.choice(fruit_line)                      # line index in `lines`
        target_fruit = lines[target_k].split()[-1].strip(".")
        filler_k = filler_at

        def first_ids(w):
            out = set()
            for v in [w, w.capitalize(), " " + w, " " + w.capitalize()]:
                t = tok.encode(v, add_special_tokens=False)
                if t:
                    out.add(t[0])
            return sorted(out)

        fids = {f: first_ids(f) for f in fr}

        def probs(unit, b):
            per_pos = torch.zeros(ids.shape[1], device=dev)
            if unit is not None:
                mask = torch.tensor([u == unit for u in unit_of], device=dev)
                per_pos[mask] = b
            s = per_pos[None].repeat(sq.n_layers, 1)
            pk, pv = sq.empty_cache(dev, next(sq.parameters()).dtype)
            lg, _, _, _ = sq(ids, pk, pv, s)
            p = torch.softmax(lg[0, -1].float(), -1)
            return {f: float(p[fids[f]].sum()) for f in fr}

        base = probs(None, 0.0)
        for where, k in [("target note", target_k), ("filler line", filler_k)]:
            for b in doses:
                pr = probs(k + 1, b)
                tot = sum(pr.values())
                rows.append(dict(ctx=c, where=where, dose=b, p_target=pr[target_fruit],
                                 p_target_base=base[target_fruit],
                                 share_target=pr[target_fruit] / max(tot, 1e-12),
                                 top_is_target=max(pr, key=pr.get) == target_fruit))
    summary = {}
    for where in ["target note", "filler line"]:
        for b in doses:
            sel = [r for r in rows if r["where"] == where and r["dose"] == b]
            summary[f"{where} | bias {b:+g}"] = dict(
                share_of_target_fruit=sum(r["share_target"] for r in sel) / len(sel),
                target_is_top=sum(r["top_is_target"] for r in sel) / len(sel))
    return summary


# ---------------------------------------------------------------------------------------------
def list_prompt(tok, items):
    head = "Here is a list of words:\n"
    body = "\n".join(items)
    tail = "\n\nWrite every word from the list exactly once, one per line, in any order. Then write END."
    full = chat(tok, head + body + tail)
    spans, pos = [], full.index(body)
    for w in items:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1
    return units_for(tok, full, spans)


@torch.no_grad()
def pace_one(sq, tok, items, field, max_new, dev, brk):
    ids, unit_of, cont = list_prompt(tok, items)
    if field is not None:
        field.set_prompt(unit_of, cont, brk)
    text = []

    def on_token(t, step):
        text.append(t)
        return step % 8 == 0 and "END" in tok.decode(text)

    eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    generate(sq, ids.to(dev), max_new, field=field, eos_ids=eos, on_token=on_token)
    words = parse(tok.decode(text, skip_special_tokens=True))
    sc = score(items, words)
    # longest run of the same word sequence repeating (a loop), in words
    longest = 0
    for n in range(1, 6):
        for i in range(len(words) - 2 * n + 1):
            if words[i:i + n] == words[i + n:i + 2 * n]:
                longest = max(longest, n)
    sc["loop_len"] = longest
    return sc


def pace(sq, tok, dev, Ns, n_lists, seed=0):
    rng = random.Random(seed)
    brk = break_ids(tok)
    out = {}
    for N in Ns:
        lists = [rng.sample(WORDS, N) for _ in range(n_lists)]
        max_new = N * 6 + 20
        res = {c: [] for c in ["off", "fixed", "self", "yoked", "shuffled"]}
        logs, taus = [], []
        for i, items in enumerate(lists):
            f = SurfaceField("self")
            res["self"].append(pace_one(sq, tok, items, f, max_new, dev, brk))
            logs.append(f.log)
            taus.append({u: f.tau[u] for u in range(1, N + 1)})
            res["off"].append(pace_one(sq, tok, items, None, max_new, dev, brk))
            res["fixed"].append(pace_one(sq, tok, items, SurfaceField("fixed"), max_new, dev, brk))
            print(f"  N={N} list {i+1}/{n_lists}: off {res['off'][-1]['coverage']:.2f}  fixed {res['fixed'][-1]['coverage']:.2f}"
                  f"  self {res['self'][-1]['coverage']:.2f}", flush=True)
        for i, items in enumerate(lists):
            y = SurfaceField("yoked")
            y.replay = logs[(i + 1) % n_lists]
            res["yoked"].append(pace_one(sq, tok, items, y, max_new, dev, brk))
            vals = list(taus[i].values())
            random.Random(i).shuffle(vals)
            fz = SurfaceField("frozen")
            fz.tau_given = {u: v for u, v in zip(taus[i].keys(), vals)}
            res["shuffled"].append(pace_one(sq, tok, items, fz, max_new, dev, brk))
        agg = {}
        for c, rs in res.items():
            agg[c] = {k: sum(float(r[k]) for r in rs) / len(rs) for k in ["exact", "coverage", "duplicates", "foreign", "loop_len"]}
            agg[c]["lists_with_loops"] = sum(r["loop_len"] >= 2 for r in rs)
        out[f"N={N}"] = agg
        for c, a in agg.items():
            print(f"N={N} {c:9s} exact {a['exact']:.2f} coverage {a['coverage']:.3f} dup {a['duplicates']:.2f} "
                  f"foreign {a['foreign']:.2f} loops {a['lists_with_loops']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--only", nargs="*", default=["steer", "pace"])
    ap.add_argument("--n", nargs="*", type=int, default=[40, 60, 80])
    ap.add_argument("--lists", type=int, default=20)
    ap.add_argument("--ctx", type=int, default=40)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                          rope_theta=1e6, tie_word_embeddings=True)
        hf = Qwen2ForCausalLM(cfg).eval()
        tok = CharTok()
        a.n, a.lists, a.ctx = [6], 2, 2
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if dev == "cuda" else torch.float32)
    hf = hf.to(dev).eval()
    sq = SurfaceQwen(hf).to(dev).eval()
    t0 = time.time()
    res = dict(model=a.model if not a.tiny else "tiny-random", device=dev)
    if "steer" in a.only:
        print("Part 1: steer")
        res["steer"] = steer(sq, tok, dev, n_ctx=a.ctx)
        for k, v in res["steer"].items():
            print(f"  {k:28s} share of target fruit {v['share_of_target_fruit']:.3f}  target on top {v['target_is_top']:.2f}")
    if "pace" in a.only:
        print("Part 2: pace")
        res["pace"] = pace(sq, tok, dev, a.n, a.lists)
    res["seconds"] = time.time() - t0
    name = re.sub(r"[^A-Za-z0-9.]+", "_", res["model"])
    path = os.path.join(os.path.dirname(__file__), "..", "results", f"surface_{name}.json")
    if not a.tiny:
        with open(path, "w") as fh:
            json.dump(res, fh, indent=1)
        print("wrote", path)
    print(f"done in {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
