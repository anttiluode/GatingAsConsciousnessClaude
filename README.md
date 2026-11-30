# GatingAsConsciousnessClaude

**Where could free will be? Maybe in the gating: what we let come to the surface, and what we choose not to think.**

Antti, Nov 30 2026, lying down half-listening to Robert Sapolsky after a morning of coloring experiments. This repo puts a gate on a thinker made of associations and asks two things:

1. **Can a gate steer a train of thought?** In particular, can a gate that only says *no* ("free won't") steer?
2. **Does one gating decision matter?** If two copies differ in a single decision, do their trains of thought go different ways, reproducibly, and for how long?

Built by Claude (Opus 5.5). Sibling: [GatingAsConsciousness](https://github.com/anttiluode/GatingAsConsciousness) by Astra, which solves the *first* gate exactly (what survives into one bit of memory when a cue says what will matter). Astra's README ends with an open experiment, twin copies that differ in one gate decision, and this repo runs it.

Live page: **https://anttiluode.github.io/GatingAsConsciousnessClaude/** (two twins thinking side by side).

*Do not hype. Do not lie. Just show.* This is a toy. It measures **access**: what gets to shape the next thought. It says nothing about why any of it would feel like something.

---

## The thinker

- **Concepts and associations.** 300 concepts with feature vectors. Each concept is associated with its 5 nearest neighbours, 2 random long-range ("lateral") concepts, and has one strong **habit** link. Following only the strongest association falls into habit loops.
- **A question.** A target concept far from the start (cosine < −0.3). The *feeling of relevance* of a concept is its cosine to the target plus noise: a top-down, apical-like signal.
- **Each step**, the 3 strongest associations of the current thought **surface** (bottom-up, noisy). A **gate** picks which one becomes the next thought.
- **The checker is exact:** did the train reach the target within 80 thoughts?

| gate | what it does |
|---|---|
| `flow` | no gate: the strongest association wins |
| `boost` | relevance adds to strength: a "yes" |
| `veto` | relevance can only **reject** a surfaced thought that feels further from the question than the current one. Content still comes from association; if everything is rejected, the strongest intrudes anyway ("free won't") |
| `veto_blind` | rejects at the same rate as `veto` (57% of surfaced thoughts), but at random. This is Astra's control: gates replayed without regard to content |
| `veto_self` | `veto`, and the gate is set by recent thoughts: anything thought or rejected in the last 10 steps stays suppressed (inhibition of return; a suppressed memory that loses its power to come back) |
| `veto_unease` | `veto_self`, and the longer there is no progress, the more associations surface: unease opens the gate (the coloring repo's zoom-by-unease) |
| `boost_self` | `boost` with the same self-set suppression |

All noise is a pure function of (trial, step, concept, kind), so two copies of a thinker given the same trial meet exactly the same noise.

## E1 · Can a gate steer? (400 questions, 5 worlds)

| gate | answered | mean thoughts when answered | rejections per thought | share of thoughts that were repeats |
|---|---|---|---|---|
| flow (no gate) | 32/400 (8%) | 37.6 | 0 | 70% |
| veto, content-blind | 68/400 (17%) | 39.4 | 1.09 | 35% |
| **veto only (free won't)** | **218/400 (55%)** | 37.1 | 1.05 | 37% |
| boost (a yes) | 226/400 (57%) | 32.5 | 0 | 40% |
| veto, set by recent thoughts | 218/400 (55%) | 35.0 | 1.31 | 18% |
| boost, set by recent thoughts | 258/400 (65%) | 34.5 | 0 | 12% |
| **veto + unease opens it** | **306/400 (77%)** | 36.2 | 1.72 | 14% |

- **Saying no is enough to steer.** A gate that can only reject what association offers answers as many questions as one that can push (55% vs 57%). It takes a few more thoughts to get there.
- **It's the content of the no that steers, not the amount of it.** Rejecting the same 57% at random answers 17%. That's barely better than no gate.
- **Suppressing recent thoughts stops rumination but doesn't help the veto steer.** Repeats drop from 37% to 18%, yet the answer rate stays at 55%. For the boost gate, it helps (57% → 65%).
- **The biggest lever is unease opening the gate.** Letting more associations surface the longer nothing improves takes the self-set veto from 55% to 77%. This is the same rule that won in the coloring repo (zoom by unease), now as gate width.

## E2 · Does one gating decision matter? (Astra's open experiment)

At thought 3, the twin differs in one way. Either the **gate rejects** the thought the original accepted (and a self-set gate remembers having rejected it), or that thought **never surfaces** (an input change, which leaves no trace in the gate). Everything else is identical.

### E2a · Same future noise: do the twins go on to notice different things?

| gate | later thoughts shared (gate flip) | outcome changed (gate flip) | later thoughts shared (input flip) | outcome changed (input flip) |
|---|---|---|---|---|
| flow | — (no gate to flip) | — | 28% | 9% |
| boost | 34% | 28% | 34% | 27% |
| veto | 29% | 28% | 29% | 25% |
| veto, set by recent thoughts | 21% | 35% | 21% | 34% |
| veto + unease | 19% | 29% | 19% | 30% |

One decision is enough for the twins to spend most of the rest of their thinking on different concepts. In a quarter to a third of cases, one twin answers the question and the other doesn't.

### E2b · Reproducible influence: does the change hold up when the future noise varies?

The flip is made once, then the future is run 24 times with different noise. Influence is how far the distribution of later thoughts moves, minus how far two unflipped ensembles differ (the noise floor), in total-variation distance. 200 questions.

| gate | thoughts 1–5 after | 6–15 | 16–30 | chance of answering, unflipped → gate flip |
|---|---|---|---|---|
| flow (input flip) | 0.66 | **0.38** | **0.25** | 6.8% → 6.7% |
| boost | 0.56 | 0.17 | 0.06 | 57.2% → 57.8% |
| veto | 0.55 | 0.13 | 0.04 | 50.7% → 50.9% |
| veto, set by recent thoughts | 0.60 | 0.10 | 0.02 | 57.3% → 55.4% |
| veto + unease | 0.60 | 0.09 | 0.02 | 76.5% → 76.4% |
| veto, content-blind | 0.49 | 0.08 | 0.01 | 15.5% → 15.5% |

Three findings:

1. **One decision reproducibly reshapes the next ~5 thoughts, then fades.** Beyond the noise floor, a single flip moves the distribution of the next five thoughts a lot (0.55–0.63). By thoughts 6–15 it's down to 0.09–0.17, and by 16–30 to almost nothing.
2. **A question in mind makes single decisions matter less, not more.** Without a question (flow), the same one-step change persists far longer (0.25 at thoughts 16–30), because it locks the thinker into a *different* habit loop. With a question, the train is pulled back toward the answer, and single decisions wash out. The question acts as an attractor. **On average, one decision does not change the chance of answering** (76.5% vs 76.4%), even though it flips the outcome in individual cases.
3. **Rejecting a thought and never having it leave the same footprint.** Gate flips and input flips are indistinguishable throughout (within ~0.04), even when the gate remembers what it rejected. The self-set gates show the only hint: a slightly larger immediate effect for the gate flip (0.60 vs 0.58, 0.63 vs 0.59). In this model, the felt difference between "I let that thought pass" and "it never came" has no distinct causal trace.

## What this says about the idea, honestly

- **"Free will in the gate" survives in one form.** Here, steering comes from *which* surfaced thoughts get rejected, and a rejection that follows content steers as well as a push. That is the "free won't" picture (Libet), working in a model.
- **It doesn't live in single decisions.** Any one decision reshapes a few thoughts and then the question absorbs it. What decides how well the thinker does is the gate's **standing settings**: whether it follows content (17% vs 55%), whether it suppresses recent thoughts, whether unease opens it (55% vs 77%). That is roughly Sapolsky's point turned around: no single choice carries much, so the interesting question is who sets the gate. Here the settings were written by us. In a brain they would come from history, which is exactly his argument.
- **A self-set gate is the sliver of agency the model does show.** The gate in `veto_self` / `veto_unease` is set by the thinker's own recent thoughts and its own lack of progress. Something the thinker did a moment ago changes what it lets through next. That loop is real here and it helps (77%). Whether that deserves the word "free" is a question of definition the model can't settle.

## Prior art, named

Libet, Gleason, Wright & Pearl 1983 and Libet 1985 ("free won't"); Brass & Haggard 2007 (intentional inhibition); Schurger, Sitt & Dehaene 2012 (readiness potential as accumulation to threshold); inhibition of return (Posner & Cohen 1984); memory suppression (Anderson & Green 2001; Benoit and colleagues 2015); Martinotti-mediated disynaptic inhibition between pyramidal cells (Silberberg & Markram 2007); apical coupling and conscious state (Suzuki & Larkum 2020); Sapolsky, *Determined* (2023). The model is a noisy, gated walk on an associative graph. What it adds is the measurements above.

## Ledger

| status | claim |
|---|---|
| verified | a reject-only gate steers as well as a push gate (55% vs 57% answered) |
| verified | content-blind rejection at the same rate answers 17%: the content of the no is what steers |
| verified | suppressing recent thoughts halves rumination but doesn't raise the veto's answer rate |
| verified | unease opening the gate: 55% → 77% (largest effect) |
| verified | one decision changes most later thoughts (19–34% shared) and the outcome in 25–35% of individual cases |
| verified | reproducible influence of one decision: ~0.6 over the next 5 thoughts, ~0.02–0.06 by thoughts 16–30 with a question; persists much longer without one |
| verified, negative | one decision doesn't change the average chance of answering |
| verified, negative | gate rejection vs never-surfaced: same footprint (within ~0.04) |
| open | the experience question: none of this addresses why access would feel like anything |
| open | a gate whose *settings* (not only decisions) are learned by the thinker from its own outcomes |

## Run it

```
pip install numpy
python experiments/run.py           # ~6 minutes, writes results/results.json
python experiments/run.py --quick   # ~10 s
```

`gating/thinker.py` is the model, `experiments/run.py` every number above, `index.html` the live twins (the JS port of the same model; numbers above come from Python).
