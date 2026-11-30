# GatingAsConsciousnessClaude

**Where could free will be? Maybe in the gating: what we let come to the surface, and what we choose not to think.**

Antti, Nov 30 2026, lying down half-listening to Robert Sapolsky after a morning of coloring experiments. This repo puts a gate on a thinker made of associations and asks two things:

1. **Can a gate steer a train of thought?** In particular, can a gate that only says *no* ("free won't") steer?
2. **Does one gating decision matter?** If two copies differ in a single decision, do their trains of thought go different ways, reproducibly, and for how long?

Built by Claude (Opus 5.5). Sibling: [GatingAsConsciousness](https://github.com/anttiluode/GatingAsConsciousness) by Astra, which solves the *first* gate exactly (what survives into one bit of memory when a cue says what will matter) and models layer-1 circuitry. Astra's README ends with an open experiment, twin copies that differ in one gate decision, and this repo runs it (E2). E3 puts Astra's layer-1 circuit into this thinker.

Live pages: **https://anttiluode.github.io/GatingAsConsciousnessClaude/** (two twins thinking side by side) and **[sheet.html](https://anttiluode.github.io/GatingAsConsciousnessClaude/sheet.html)** (E7: a ring of seesaw units reading a world, running in a loop) and **[surface.html](https://anttiluode.github.io/GatingAsConsciousnessClaude/surface.html)** (E8: Qwen in your browser with the sheet on its attention; [direct link with the model](https://anttiluode.github.io/GatingAsConsciousnessClaude/surface.html?model=onnx-community/Qwen2.5-0.5B-Instruct), which loads the stock onnx-community Qwen and adds the surface in your browser) and **[neuron.html](https://anttiluode.github.io/GatingAsConsciousnessClaude/neuron.html?model=onnx-community/Qwen2.5-0.5B-Instruct)** (E9: the same Qwen with tired neurons and heads that can say no, as a streaming chat).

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

## E3 · Astra's layer-1 circuit inside the thinker

Astra's [LAYER1.md](https://github.com/anttiluode/GatingAsConsciousness/blob/main/LAYER1.md): a Martinotti cell can inhibit a tuft *and* inhibit the NDNF layer-1 cells that keep tufts under slow inhibition (Abs and colleagues 2018). A rejection can then change how receptive the tuft is to what comes next. Astra's two-copy model shows twins giving the same response at one tick and different ones at the next.

That points straight at E2's negative ("rejecting a thought and never having it leave the same footprint"), so the circuit went into the thinker (`experiments/layer1.py`, `results/layer1.json`). Slow NDNF inhibition N sets the apical gain g = 1 − N, which is how strongly the feeling of relevance controls the gate (resting g = 0.4). Each rejection is one Martinotti burst that multiplies N by (1 − κ), and N recovers toward rest with time constant τ. The comparisons:

- **full gain:** g = 1, the original thinker;
- **cut:** Martinotti → NDNF removed, g stays at rest (Astra's ablation);
- **matched:** g fixed at the average gain the pathway produced: the same amount of control, without the timing.

**Does it help steer?** (fraction of 400 questions answered; grid = 18 settings of N0 ∈ {0.4, 0.6, 0.8}, τ ∈ {3, 6, 12}, κ ∈ {0.3, 0.6} on 200 questions each)

| | veto | veto + unease | boost | grid mean (veto) |
|---|---|---|---|---|
| full gain (original) | 54.5% | 76.5% | 56.5% | 57.0% |
| cut | 47.5% | 72.3% | 24.5% | 47.8% |
| matched mean gain, no timing | 50.7% | 75.2% | 24.5% | 53.6% |
| dynamic pathway | 50.5% | 76.2% | 24.5% | 54.0% |

- The pathway beats the cut circuit in **18/18** grid settings. But the matched-gain control does just as well (it wins 9 of 18). **What helps is the average amount of top-down control, not the timing of the disinhibition.** More gain is simply better here, and the full-gain gate stays on top.
- With **boost**, the pathway never activates: a gate that never says no never fires the Martinotti cell. In this model, saying no is what keeps the tuft open.

**Does a rejection now leave its own footprint?** (twin test, 397 pairs, veto gate)

| | gate rejection | input change |
|---|---|---|
| gain difference between twins, 1 thought later | **0.128** | 0.049 |
| … 2 thoughts later | 0.110 | 0.103 |
| … 10 thoughts later | 0.088 | 0.086 |
| pairs that, at some point, think the same thought with different gain | 51% | 53% |
| twins that rejoin the same thought and then part again | 1.8% | 1.3% |
| (same, circuit cut) | 0% | 0% |
| (same, self-suppressing gate, either circuit) | 17–18% | 16–19% |

- **Astra's hidden trace reproduces.** A rejection leaves 2.6× more difference in receptivity than an input change one thought later. Half of all twin pairs show Astra's middle row at some point: the same thought outside, a different state inside.
- **In this thinker it almost never changes a later thought.** By two thoughts later, the trains have diverged and the input twins carry as much gain difference as the rejection twins. When twins do rejoin, the hidden difference re-separates them in under 2% of cases. The memory that does carry hidden differences forward is the self-set suppression (17–18%, with or without the circuit).
- So the trace Astra predicted exists, and the twin test can see it. Whether it *matters* depends on how long the state outlives the divergence it causes. Here the NDNF state contracts within a few steps. A slower or more local trace (per tuft branch, the way Astra's table suggests) is the natural next version.

## E4 · What sets the direction of a travelling wave: fatigue or wiring?

Antti's picture: the gating neurons tire, so activity has to move on. That makes a travelling wave steered by gating, like the rotating sequences in entorhinal cortex or the month rings in language models. Astra ([WAVE.md](https://github.com/anttiluode/GatingAsConsciousness/blob/main/WAVE.md)) showed on a ring that fatigue can carry the direction: keep the visible activity, reflect only the fatigue, and the wave reverses.

Real cortex adds anatomy. Ye, Steinmetz and colleagues ([bioRxiv 2023.12.07.570517](https://doi.org/10.1101/2023.12.07.570517)) imaged awake mouse cortex and found spiral waves (2–8 Hz) sweeping around the middle of somatosensory cortex, across the body map. The local axons of single neurons there are arranged **in circles** around that centre, and their orientation matches the spirals' travel. The spirals are mirrored between hemispheres. Those axons are measured as *axes*: they favour going around, not a particular way. A built-in twist with a direction (the "tubulin" idea: a chiral molecule biasing which way things turn) would be a different, **chiral** wiring.

So the sheet here (`gating/sheet.py`) is an excitable annulus around a centre (96 angles × 5 rings), with activity, slow fatigue, and three kinds of wiring: isotropic, axial (circular axons, either direction) and chiral (twist ε favouring counterclockwise). `experiments/wave.py` → `results/wave.json`, `results/wave.png`.

![fatigue reflection against wiring](results/wave.png)

**A. Reflect the fatigue mid-run.** A wave is cued counterclockwise and settles for 150 steps. Its twin gets the identical activity with only the fatigue reflected. The twist always favours the original direction, so the twin has to go against it.

| fatigue strength c | twist ε | the twin |
|---|---|---|
| 1.2 | 0 (isotropic) | reverses and keeps going: −2.37 turns, the mirror image of the original's +2.36 |
| 1.2 | 0 (axial, circular axons) | reverses and keeps going: −2.62 vs +2.61 |
| 1.2 | 0.01 – 0.02 | reverses and keeps going |
| 1.2 | 0.03 – 0.2 | **reverses, travels back 0.64 → 0.16 turns, then dies** |
| 1.2 | 0.5 | dies without moving |
| 0.9 (weaker fatigue) | up to 0.1 | reverses and keeps going |
| 0.9 | 0.2 | reverses 0.31 turns, then dies |
| 1.6 (stronger fatigue) | up to 0.1 | no wave at all: the cued wave dies during warm-up |
| 1.6 | 0.2, 0.5 | a wave lives *only because of the twist* (original: 3.2 and 4.1 turns); the twin dies without moving |

- **Fatigue sets the direction at that moment; wiring decides whether that direction can last.** Reflecting the fatigue reversed the wave in every case except the strongest twist (50%), where the twin died almost at once. Against a twist, the reversed wave runs a shrinking distance and dies.
- **The paper's circular axons don't take sides.** Axial wiring lets the reversed wave travel just as well as the original. Circles favour going around, not which way.
- **The stronger the fatigue, the smaller the twist that wins.** With c = 1.2, a 3% twist kills the reversal; with c = 0.9 it takes 20%. With c = 1.6, fatigue alone kills every wave, and a twist is the only thing that keeps one going.

**B. The fork: a symmetric start, no cue.** A patch with no fatigue on either side, plus noise. 40 runs per row.

| | counterclockwise | clockwise | died |
|---|---|---|---|
| isotropic, noise 0.01 / 0.03 / 0.05 / 0.08 | 0 | 0 | 40 (every row) |
| axial, noise 0.01 | 0 | 0 | 40 |
| twist 0.02 / 0.05 / 0.06, noise 0.01 | 0 | 0 | 40 |
| twist 0.07, noise 0.01 | **38** | 0 | 2 |
| twist 0.08 – 0.1, noise 0.01 | **40** | 0 | 0 |
| twist 0.05, noise 0.05 | 7 | 0 | 33 |

- **Noise does not choose.** With no bias, a symmetric patch tires itself out evenly and dies. It never broke into a travelling wave in 200 tries, with or without circular axons.
- **A twist chooses, sharply.** 6% does nothing, 7% launches a wave 38 times out of 40, and every wave goes the way of the twist. Noise helps a wave get started at a smaller twist (7/40 at 5%), but it never picks the opposite direction.

**C. Do circular axons help waves travel?** Over a 36-setting grid of threshold, fatigue strength and recovery time, a cued wave makes clean turns in 16/36 settings with either wiring. Axial wiring makes it about 10% faster (1.12 vs 1.02 turns per 100 steps). The annulus already forces travel to be around, so this geometry is a weak test of the paper's claim that circular connectivity strengthens spirals. A full 2D sheet with a free spiral core would be the stronger one.

**What it means for "what chooses".** In this sheet:
- **fatigue** (history) chooses which way to go *right now*, and can reverse a wave;
- **twist** (a chiral structure) chooses which direction can *survive*, and is the only thing that breaks a symmetric fork;
- **circular, direction-free anatomy** (what the mouse paper measured) chooses neither: it supports going around;
- **noise** chooses nothing.

The paper's mirrored spirals and slight counterclockwise preference in the right hemisphere fit a picture where a small built-in bias sets the default rotation and the wave's own fatigue can override it briefly. Whether any molecular chirality (tubulin, cilia) reaches that scale is open.

## E5 · One global number for how much local fatigue counts

Antti's next thought: if the choice is "how much fatigue", it is a very simple choice, more or less. Astra's reading: acetylcholine and noradrenaline reach layer 1 across much of cortex while awake, and both reduce spike-frequency adaptation in human cortical neurons. So the candidate knob is not a global fatigue *value* (Astra's ring showed that erases direction). It is a global instruction about **how much each site's own fatigue counts**. Every site keeps its own history, and one number scales it. Astra also proposed a loop to set the number: returns that yield nothing raise it (let go), progress lowers it (stay).

In the thinker (`experiments/fatigue_gain.py`, `results/fatigue_gain.json`), each concept keeps its own fatigue F (+1 per visit, decaying over ~10 thoughts). One global gain G lowers how strongly a tired concept can surface again: strength − G·F. Applying the same fatigue to every concept can't change any choice (every candidate drops equally), so that control needs no run. 400 questions.

| | flow (no question) | veto | boost |
|---|---|---|---|
| no fatigue | 8.0% | 54.5% | 56.5% |
| G = 0.3 | 15.0% | 57.8% | 67.7% |
| G = 1 | 17.0% | 66.7% | 76.5% |
| G = 2 | 22.3% | 70.8% | 79.0% |
| G = 4 / 8 / 16 | 21.0 / 20.7 / 22.8% | 69.5 / 69.3 / 72.0% | 77.2 / 79.2 / 78.5% |
| loop: G rises 0 → 2 as progress stalls | 21.0% (mean G 1.44) | 60.8% (1.14) | 74.8% (1.00) |
| loop 0 → 8 | 18.8% (5.67) | 64.5% (4.51) | 72.8% (4.15) |
| loop + progress doesn't tire | 25.0% (1.40) | 66.5% (1.10) | 77.0% (0.98) |
| loop with the sign flipped (progress raises G) | 10.2% (0.45) | 57.3% (0.84) | 67.2% (0.94) |

Share of thoughts that are repeats: no fatigue 37–70%, G = 2: 8–15%.

- **The global knob is a big lever.** Turning up how much each concept's own fatigue counts takes the veto gate from 55% to 71%, boost from 57% to 79%, and even question-less habit flow from 8% to 22%. Repetition drops from 37% to 8% (veto). One number has a precise effect because the field already remembers where it has been. That is Astra's point, and it shows up here too.
- **More is better up to about G = 2, then it plateaus.** It never gets worse here, because this thinker can't go silent: some thought always surfaces next. Astra's field, where strong fatigue silences the patch, is the place to find "too much".
- **The feedback loop doesn't beat a well-chosen constant.** Raising the gain when stuck and lowering it on progress ends up roughly as good as or worse than a fixed gain of the same average (veto 61% vs 67% at G = 1). Letting productive visits not tire the concept adds a few points at most.
- **But the loop's sign matters.** Flipped (progress raises the gain), it does clearly worse than a fixed gain at the same average (boost 67% vs 77%; flow 10% vs ~15%). So "let go when it's going nowhere" is the right direction for the knob. It just isn't better than leaving the knob high.

For the agency question: in this model, the most useful single setting is simply "don't let tired thoughts recruit easily". The adaptive version, choosing how long the present thought keeps recruiting, is a real and plausible mechanism, but here it doesn't pay over a good fixed setting. Where it could pay is when the right amount differs between situations. These 400 questions all reward the same high setting.

## E6 · The fatigue knob inside a real transformer

Antti: ultimately, transformer studies. The question carried over: if each place keeps its own fatigue and one global number sets how much it counts, does that help a transformer move on instead of looping?

`transformer/fatigue_attention.py` registers a custom attention function for Hugging Face models (Qwen2/Qwen3/Llama family). Two places for fatigue:
- **attention fatigue:** every context token accumulates the attention it has received while the model writes. Each later attention score to that token gets −G × its fatigue, in every head and layer.
- **output fatigue:** every token already written loses G per earlier use from its logit. This is the classic frequency penalty, with the same global gain and the same loop.

The model (`transformer/tiny_list_recall.py`) is a tiny Qwen2-architecture model (3 layers, d = 128) trained from scratch on CPU to read a list of N distinct items and then write every item exactly once, in any order. It was trained on N = 4–12 and tested up to N = 24. The checker is exact: every listed item once, nothing else. 120 lists per length. The custom attention was checked for exact parity with the standard implementation before any fatigue was applied: it needed its own causal mask, since Hugging Face passes none to a custom function.

| condition | N = 8 exact | N = 12 exact | N = 24 coverage | N = 24 duplicates per list |
|---|---|---|---|---|
| plain model | 99.2% | 93.3% | 46.0% | 16.4 |
| **attention** fatigue G = 0.5 | 98.3% | 65.0% | 41.4% | 22.7 |
| attention G = 1 | 5.8% | 0% | 37.3% | 25.6 |
| attention G = 2 | 0% | 0% | 30.9% | 34.5 |
| attention G = 8 | 0% | 0% | 11.5% | 46.7 |
| attention, loop (G rises while repeating) | 99.2% | 93.3% | 36.8% | 13.5 |
| attention, loop sign flipped | 0% | 0% | 23.0% | 43.9 |
| attention G = 4 on all positions | 0% | 0% | 20.9% | 44.4 |
| **output** fatigue G = 0.5 | 99.2% | 94.2% | 56.4% | 7.2 |
| output G = 2 | 99.2% | 95.0% | 62.2% | 0.9 |
| output G = 8 | 99.2% | 95.0% | **63.4%** | **0** |
| output, loop | 99.2% | 93.3% | 58.7% | 4.8 |
| output, loop sign flipped | 99.2% | 95.0% | 61.4% | 3.9 |

Beyond the trained range (N ≥ 16), exact recall is 0% in every condition.

- **Attention fatigue makes this transformer repeat itself.** Even G = 1 turns near-perfect recall of 8 items into 7.8 duplicates per list. The likely reason: this model seems to know an item is done by attending back to it. Tiring what it attended to erases its own record of where it has been, so it says the same thing again. The more fatigue, the worse the loop.
- **The same knob at the output works.** Penalising what has already been *said* removes repetition entirely (16.4 → 0 duplicates at N = 24), raises coverage from 46% to 63%, and slightly improves recall inside the trained range (93% → 95%). This is a frequency penalty (Keskar and colleagues 2019; the "frequency penalty" in common LLM APIs), so this half is a replication.
- **The loop again doesn't beat a high constant**, in either place, just as in the thinker (E5).
- **Fatigue can't recover what was lost.** On lists longer than training, the model forgets items. No amount of not-repeating brings them back: coverage tops out at 63%.

**Then Antti ran the real model, and it disagreed.** Qwen2.5-0.5B-Instruct on his RTX 3060 (`transformer/qwen_list_recall.py`, 30 word lists per length):

| condition | N = 20 exact | N = 40 exact | N = 60 exact | N = 60 coverage | N = 60 duplicates per list | N = 60 stray words |
|---|---|---|---|---|---|---|
| plain model | 86.7% | 83.3% | 60.0% | 82.2% | 3.13 | 3.3 |
| attention G = 0.5 / 1 | 86.7 / 83.3% | 83.3% | 60.0% | 82.2% | 3.13 | 3.3 |
| attention G = 2 | 83.3% | 83.3% | 56.7% | 81.4% | 0.23 | 0.47 |
| attention G = 4 | 83.3% | 80.0% | 60.0% | 81.4% | 0.23 | 0.4 |
| attention G = 8 | 83.3% | 66.7% | 60.0% | 79.2% | 3.93 | 0.4 |
| **attention, loop (G 0 → 8 while repeating)** | **86.7%** | **83.3%** | **60.0%** | **84.6%** | **0.27** | 0.43 |
| attention, loop sign flipped | 83.3% | 66.7% | 60.0% | 79.2% | 3.93 | 0.4 |
| output G = 0.5 | 60.0% | 70.0% | 36.7% | 69.4% | 3.13 | 4.8 |
| output G = 2 | 83.3% | 73.3% | 56.7% | 79.0% | 3.13 | 3.3 |
| output G = 8 | 63.3% | 40.0% | 23.3% | 67.8% | 5.5 | 20.4 |
| output, loop | 86.7% | 83.3% | 60.0% | 82.2% | 3.13 | 3.3 |

- **The N = 60 duplicates are almost all one runaway loop.** The raw text (`--dump`, `results/qwen_Qwen_Qwen2.5_0.5B_Instruct_failures.txt`) shows 87 of the 94 duplicates come from a single list. There Qwen falls into *kitten, engine, telescope, kettle* (telescope is not even on the list) and repeats that cycle about 29 times. Two other lists add 4 and 3. All three were written comma-separated on one line.
- **So attention fatigue at G = 2–4 broke that one loop** (3.13 → 0.23 duplicates per list). That is real, but it is one event in 30 lists, not a broad change in how Qwen recalls. G = 8 lets it back in. Small gains do nothing at all, since this model's attention scores are on a much larger scale.
- **The feedback loop behaves as designed but its edge is one list wide.** It leaves recall untouched while things go well (identical to plain at N = 20 and 40) and breaks the runaway loop when it starts (coverage 84.6% vs 82.2%). The flipped loop doesn't. With one runaway list in 30, this is an anecdote with the right shape, not a measured advantage. Testing it properly needs many runaway loops.
- **Output fatigue hurt Qwen, but those runs were broken** (Neon's audit of the script, confirmed in the code):
  1. token-level output fatigue took its token set from the whole list span, which includes the **newline** token, so every line written made the next newline harder and lists were cut short;
  2. the first word-start version fired only right after a newline and only on the bare lowercase form, and the identical 3.133 duplicates at N = 60 in *every* output run (even G = 8) show it never touched the lists that loop;
  3. it penalised first tokens shared with words not yet written, so writing *walnut* could block *wallet*;
  4. `--only` overwrote the results file. The earlier rows are restored from the console log and marked as buggy in `results/qwen_Qwen_Qwen2.5_0.5B_Instruct.json`.

  The script now tires only letter tokens, and the word-level version fires at any word boundary across bare, spaced and capitalised forms, skipping any first token an unwritten word still needs. It merges results and can dump the raw text of looping lists (`--dump`), to see what format the N = 60 loops take. These fixes were exercised end to end here with a stand-in tokenizer and model, but **a fair output-fatigue result on Qwen does not exist yet**.

So the tiny model's explanation, that "the model knows an item is done by attending back to it", is **not** a general property of transformers, and neither is "output fatigue works, attention fatigue fails". Which place works depends on the model and on how words map to tokens. A lower duplicate count alone also can't tell a broken loop from an interrupted, useful second pass. Astra and Sol both pointed out that returning can be a feature, and Astra tested it directly ([PULSE.md](https://github.com/anttiluode/GatingAsConsciousness/blob/main/PULSE.md)):
  - a reader whose own evidence sets its fatigue gain beats a tuned fixed gain (96.9% vs 94.5%) and a replay of the same gain schedule on other trials (93.3%), but only when fresh evidence keeps arriving;
  - when evidence refreshes slowly, the same rule loses (78.5% vs 81.2%): being uncertain and another look helping are different things;
  - in frozen Qwen, fatigue on the list positions *raised* the chance of a correct repeat once the target to copy also appeared elsewhere in the prompt, so the sign of the effect depends on where else the answer lives.

**On your machine:** `transformer/qwen_list_recall.py` runs both kinds of fatigue on a real Qwen with a word-list task, with the same exact checker. It was not run here (Hugging Face is blocked from this sandbox), so treat its first run as a shakedown:

```
pip install torch transformers accelerate
python transformer/qwen_list_recall.py --model Qwen/Qwen2.5-0.5B-Instruct --n 20 40 60
python transformer/qwen_list_recall.py --model Qwen/Qwen3-1.7B --n 40 60 80
```

## E7 · A sheet of seesaws: local pace, lateral doubt, one global knob

Antti, after Astra's PULSE results: *huge quantities of these things communicating with each other. The seesaw, the motion, pulsing, itself becoming a layer with properties both local and global, influenced by something as basic as fatigue. A knob that has influence over the rest.* Astra's feedback experiment had also left a sharp point: being uncertain and another look helping are different judgments. A fatigue recovery time is implicitly a guess about **how fast a source has something new**. So the local property to learn is a recovery time per unit.

**Live, in a loop: https://anttiluode.github.io/GatingAsConsciousnessClaude/sheet.html** (switch each layer off and watch the score; the budget is held fixed).

`gating/pulse_sheet.py`, `experiments/pulse_sheet.py`, `results/pulse_sheet.json`.

**The world.** 64 sources on a ring. Each hides a state ±1. Events flip a contiguous stretch of 3–9 sources, so neighbours change together. Calm (0.02 events per tick) and storm (0.35) alternate every 300 ticks. Each source shows a noisy sample (σ = 1.2) that is redrawn only every 1, 2, 4 or 8 ticks; looking in between shows the same sample again. The reader is never told the refresh intervals or the phase.

**The sheet.** One seesaw unit per source. Its drive is its uncertainty minus G × its own fatigue; it reads its source when the drive crosses a threshold. A read sets fatigue to 1, and fatigue recovers with the unit's own time constant τ. Three layers on top:

- **local:** τ learns from reads alone. A read that shows nothing new lengthens it; a fresh read shortens it a little (equilibrium: about a quarter of reads stale).
- **lateral:** a surprising fresh read loosens the beliefs of the four ring neighbours. They become unsure, so they look next. Doubt spreads, and a wave of checking runs along a flipped stretch until reads stop surprising.
- **global:** one number, arousal, follows the recent surprise per fresh read and lowers every unit's threshold.

**Every condition reads exactly as many sources per tick as the full sheet** (a bisection on the base threshold), on the same 24 precomputed worlds. So no condition wins by looking more; what differs is where and when the sheet looks. Paired differences, mean ± SEM over worlds, at three budgets (reads per tick out of 64):

| layer | condition | 6 reads | 12 reads | 20 reads |
|---|---|---|---|---|
| | **full sheet** (accuracy of beliefs) | **85.4%** | **88.9%** | **88.5%** |
| local | one shared recovery time, τ = 3 | −0.13 ± 0.09 | −1.43 ± 0.05 | +0.09 ± 0.03 |
| local | one shared recovery time = the learned median | −1.20 ± 0.11 | −0.42 ± 0.05 | +0.48 ± 0.04 |
| local | **the learned τs shuffled across units** | **−0.99 ± 0.11** | **−0.76 ± 0.06** | **−0.75 ± 0.04** |
| local | no fatigue at all | −4.60 ± 0.17 | −2.54 ± 0.09 | +0.42 ± 0.08 |
| local | reference: learned, and never reads a stale sample | +1.28 ± 0.12 | +0.72 ± 0.05 | +0.46 ± 0.03 |
| lateral | **no lateral links** | **−5.68 ± 0.18** | **−5.32 ± 0.10** | **−3.76 ± 0.07** |
| lateral | same number of links, to random units | −1.86 ± 0.12 | −1.52 ± 0.03 | −1.26 ± 0.03 |
| global | no arousal (fixed threshold) | −0.14 ± 0.11 | −0.22 ± 0.05 | −0.03 ± 0.02 |
| global | **same arousal signal, shifted by half a storm cycle** | **−0.87 ± 0.09** | **−1.39 ± 0.05** | −0.08 ± 0.02 |
| global | sign flipped (surprise calms) | −0.73 ± 0.10 | −1.37 ± 0.06 | −0.07 ± 0.02 |
| global | arousal turns the fatigue weight G instead | −0.13 ± 0.09 | −0.30 ± 0.03 | −0.03 ± 0.02 |
| global | arousal turns the belief leak instead | −0.01 ± 0.09 | −0.25 ± 0.04 | −0.10 ± 0.02 |

Learned recovery times (median, 12 reads per tick) for sources that refresh every 1 / 2 / 4 / 8 ticks: 0.5 / 0.5 / 0.87 / 3.85. The order is right; the values are not the intervals themselves, because they set the drive together with G and the uncertainty.

![E7 raster](results/pulse_sheet.png)

*Seed 0 across a calm→storm boundary. Top: the hidden world. Then the sheet's belief. Then every read (red) and the fatigue it leaves (grey). Bottom: reads per tick and arousal. In calm the sheet goes nearly silent; in the storm it pulses densely, with reads clustering on the stretches that just flipped.*

- **Fatigue earns its keep when looking is scarce.** Without it, 45–57% of reads see nothing new and accuracy drops 4.6 points at 6 reads per tick. With plenty of looking (20 per tick) it no longer helps: wasting reads costs little.
- **Each unit's pace has to sit in the right place.** Shuffling the learned recovery times keeps the exact same collection of values and loses 0.75–1 point at every budget. That is Astra's wave result again, now in a sheet: the history matters by *where* it sits. At low budget a single well-chosen shared τ can do as well, so what the learning buys is getting there without being told.
- **The lateral layer is the biggest lever.** Without doubt spreading to neighbours, accuracy drops 4–6 points. Wiring the same number of links to random units recovers most of it but stays 1.3–1.9 points short, so the topology matters: neighbours share fate in this world, and the wave of checking follows the shape of the event. This is the "communicating to each other" part, and here it does the most work.
- **The global knob is a real tempo knob, and almost worthless for accuracy.** With arousal on, the sheet reads 7.5 sources per tick in calm and 16.8 in storms (vs 9.5 and 14.6 without it, 12 per tick on average). Accuracy barely moves: +0.2 points at 12 reads, nothing at 6 or 20. The sheet already speeds up in storms on its own, because surprise spreads doubt and doubt drives looking.
- **But a mistimed global knob hurts.** The same arousal signal shifted by half a storm cycle (same values, wrong moments) costs 0.9–1.4 points; flipped, the same. So a global signal has to be locked to what is happening now. When it is, it adds little here; when it isn't, it does damage.
- **Which knob the global signal turns hardly matters here.** Threshold, fatigue weight or belief leak: all within a few tenths.

So in this sheet the work is done by the **local** and **lateral** layers: each unit pacing itself to its source, and surprise travelling sideways as doubt. The global "more or less" sets the tempo you can see, and only needs to be on time. A world whose storms the local layers can't detect on their own (spread-out changes with no neighbours to share them) is where a global signal would have something to win.

One open oddity: the full sheet is slightly worse at 20 reads per tick (88.5%) than at 12 (88.9%). More reads mean more noise-driven surprises, and each one loosens four neighbours' beliefs. A doubt signal that grows with confidence in the surprise would be the fix to try.

## E8 · A surface on Qwen's attention, for real, in the browser

Antti: *what would be the way to engineer the sort of cortex surface for real to the attention of the web Qwen?* And before that: *I can't be the external cog in the loop. It would have to be a property that makes the AI do that itself.*

The stock browser Qwen (Transformers.js, onnxruntime-web) exposes only a 0/1 attention mask, and its fused attention kernel may ignore holes in it. So E8 makes the surface **part of the model graph**.

**The model** (`surface/qwen_surface.py`). The Qwen2 forward pass restated by hand, same weights, with one new input and one new output:

- `surface [L, K]`: added to every attention score that points at context position k, in layer l, in every head. Negative = tired (heard less), positive = opened.
- `received [K]`: the attention the newest token gave each position, averaged over heads and layers. This is the surface's activity.

With the surface at zero it reproduces Hugging Face Qwen2 to 3·10⁻⁷ (prefill and cached steps, checked on a random Qwen2 of the same architecture; Hugging Face itself is blocked from the machine this was built on).

**The export** (`surface/export_onnx.py`). `torch.onnx.export` with dynamic lengths, including an empty cache. onnxruntime matches PyTorch to ~4·10⁻⁷. `--q4` makes the browser build: matrices in 4 bits (MatMulNBits, which onnxruntime-web runs on WebGPU). The token embedding is written as one-hot × matrix, so it is compressed like every other weight. The plain 16-bit lookup failed on a WebGPU device without 16-bit shader support, which this caught.

**The field** (`surface/field.py`, and `surface/field.js`, checked step-for-step identical to the Python). E7's sheet laid over the context. Every line of the conversation is a unit:

- **activity:** attention received this token, relative to the average line;
- **fatigue:** f ← f·e^(−1/τ) + activity; the unit's surface value is −G·f;
- **its own pace τ, learned from the model's own output, no human in the loop:** when Qwen writes a token that repeats a recent 4-gram, the lines it was leaning on recover more slowly; when the token is new, a little faster;
- **Hebbian lateral links:** lines attended together become linked, and while Qwen is saying something new, the partners of what it leans on are opened a little;
- **one global G:** rises while Qwen repeats itself, relaxes while it says new things;
- **never touched:** the first token (attention sink) and the line being written now.

**Live: [surface.html](https://anttiluode.github.io/GatingAsConsciousnessClaude/surface.html).** onnxruntime-web on WebGPU (falls back to CPU), the tokenizer from `@huggingface/tokenizers`, the field in JS. Every line is a tile: bright = attended now, dark = tired, teal edge = opened by a linked tile, bar = learned recovery time, faint lines = Hebbian links. "Keep thinking on its own" lets it continue with no input from you, the surface carrying its history across turns. The page was run end to end here, on headless Chrome's software WebGPU, with the 4-bit export of a random tiny Qwen2 and a small trained tokenizer. **The real 0.5B has not run in it yet.** The model files (~0.3–0.4 GB in 4 bits) are too large for GitHub Pages, so the page loads them from your disk or from a URL such as a Hugging Face model repo:

**No export needed.** The page loads the same stock model Astra's Return Loop uses, `onnx-community/Qwen2.5-0.5B-Instruct` (4-bit, ~790 MB the first time), and adds the surface to its graph in the browser (`surface/patch.js`). The patch rewrites the ONNX file at the protobuf level without touching the weights: before each layer's attention Softmax it adds `surface[l]`, and after it it reads the newest token's attention row, giving the same `surface` input and `received` output as above. On a tiny stand-in with the stock interface (`surface/stocklike.py`), the patched graph matches SurfaceQwen to 5·10⁻⁷ with a surface applied, in both opset forms. The patched model is kept in the browser's cache. One honest risk: if the real stock graph has fused attention, the page says so instead of running.

Link: **[surface.html?model=onnx-community/Qwen2.5-0.5B-Instruct](https://anttiluode.github.io/GatingAsConsciousnessClaude/surface.html?model=onnx-community/Qwen2.5-0.5B-Instruct)**

The E8 export still works as a second route (`python surface/export_onnx.py --q4 --push <repo>`, then `?model=<repo>`, or "Load files from disk…").

**The first experiment** (`experiments/surface_qwen.py`, for your GPU; plumbing checked here on the tiny model):

1. **Steer (access):** eight notes, each saying someone bought a different fruit, then "Name one fruit that someone bought." A bias from −8 to +3 on one note's line, versus the same bias on a filler line. Is the surface a graded lever on what comes up?
2. **Pace:** the E6 list task (N = 40, 60, 80) with the prompt's lines as units: off, fixed fatigue, self-paced, yoked (another list's bias schedule replayed) and shuffled (the learned paces, wrong places). Does a self-paced surface break loops without losing words, and is it the coupling to *this* run that matters?

```
python experiments/surface_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct          # both, roughly 30-60 min on a 3060
python experiments/surface_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct --only steer   # a few minutes
```

What this is, honestly: an instrument. The self-signal (am I repeating myself?) rewards novelty, not truth, so it can't tell a fresh idea from a fresh hallucination. Whether a self-paced surface helps a real model on anything is what the pace runs are for, and the list task only rewards moving on. The next test needs a task where coming back sometimes pays.

**E8, first real run (Antti, browser, Nov 30).** The patch worked on the real onnx-community graph: 24 Softmax nodes found, the surface added, WebGPU, 2,535 tokens of conversation. The behaviour failed, and the failure is the design's: Qwen collapsed into "I wonder here… wonder wonder wonder" while G climbed to ~12. The global knob was wired "repeating raises G". On attention that is a positive feedback loop: repeating → every line Qwen leaned on, the user's question included, goes dark → it can only hear the protected line it is writing → it copies that line → it repeats more. This is E6's tiny-model finding at full scale: tiring attention erases the model's record of where it is. E9 changes where the tiredness lives and flips that sign.

## E9 · Tired neurons, not tired words

Antti, after E8's run: *we are not talking about blocking words at the top. We are talking about blocking neurons, and LLMs have those too. This surface then is neurons, not words.* And: *attention is the column, output is the yes/no. The neurons that did not fire before are weighted more to fire; the ones that did produce output are exhausted. The system runs loops, thinks even with no output.*

**The model** (`surface/neuron_qwen.py`). In a band of middle layers (9–16 of Qwen2.5-0.5B's 24), the forward pass takes two gain inputs:

- `ffn_gain [B, 4864]`: one gain per feed-forward unit, applied to `silu(gate)·up` before `down_proj` mixes it back. These are the neurons.
- `head_gain [B, 14]`: one gain per attention head, applied before `o_proj`. Heads are where context enters a position, the transformer's nearest thing to the apical tuft, which is where Martinotti cells inhibit.

It reports each unit's |activation| and each head's output norm at the newest position. With every gain at 1 it equals Hugging Face Qwen2 to 3·10⁻⁷ (`surface/test_neuron.py`, random Qwen2 of the same architecture).

**The inner loop.** When any head is saying no this token, the band runs **a second time on the same position** before the upper layers see it. One pass of thinking with no token written. The band's cache keeps its first-pass keys; the layers above see, and cache, the looped state. This is the "return down the layers" from the looped-Qwen thread, triggered by the gate instead of always on. It is in PyTorch only so far.

**The field** (`surface/neuron_field.py`; `surface/neuron_field.js` matches it step for step to 6·10⁻⁸).

- **Units: fired → tired, quiet → easier.** Activity is measured against each unit's own running average, so loud and quiet units are treated fairly. Facilitation `s ← 0.7·s + min(a, 2)` borrows the pyramidal-to-Martinotti synapse: one burst does little, sustained firing builds up. Fatigue is recruited only past `s > 5`, roughly sustained at 1.5× the unit's usual level, so ordinary activity costs nothing. On synthetic activity, units that start looping drop to gain 0.34 within 20 tokens while the rest stay at ~0.95. A unit quiet for a long time gets up to 1.3× gain.
- **Heads: a gate that can say no.** Once a head's own facilitation passes its threshold, it is clamped to 0 for 3 tokens, then refractory for 6 tokens: it cannot be clamped again yet.
- **Global, with the safe sign.** When Qwen repeats itself, the unit side lets go harder (`G_eff = G·e^{2(rep−0.1)}`) and the head side clamps *less* (its threshold rises). E8 did the opposite on attention and ran away.

**Controls.** `shuffled` gives the same gain values to the wrong units and heads, the same-values-wrong-places control from Astra's wave and from E7. `yoked` replays another prompt's gain sequence.

**Live chat: [neuron.html](https://anttiluode.github.io/GatingAsConsciousnessClaude/neuron.html?model=onnx-community/Qwen2.5-0.5B-Instruct).** It is the same stock onnx-community Qwen, with the unit and head gates added to its graph in the browser (`surface/patch.js` with `neurons`). down_proj is found as the product whose weight is 4864×896, and o_proj as the first 896×896 product after each layer's attention softmax. It shows:

- tokens streaming as they come;
- the band's units as strips (dark = tired, teal = rested);
- the 7×14 heads (red = saying no);
- G and repetition over time;
- a replay button that answers your last message again under the current settings.

The patch equals NeuronQwen to 7·10⁻⁷ on a stand-in with the stock interface, and the page ran end to end there (headless Chrome, software WebGPU). **The real model has not run in it yet, and the thresholds are set from synthetic activity, not Qwen's.**

**First real run (Antti, browser, Nov 30, ~10 tokens/s on WebGPU).**

- **Neuron tiredness did not produce the E8 word-salad.** Qwen stayed fluent, but over a long conversation it slid into one stock answer. "I'm ready to assist you with any questions or tasks you have" came back turn after turn, whatever was asked.
- **The repetition signal had pinned to the top.** At 98–100%, G in effect reached ~17. My bug: repetition was checked against the *whole conversation*, so the assistant's stock phrases made everything look stale, and the "let go harder" rule ran away on the neuron side too.
- **Lowering G changed it.** Antti set G to 0.4: the curves came back, the heads started clamping again, repetition fell to 2%, and the stock sentence stopped. The answers were still evasive ("please provide instructions").
- **One within-turn loop was not broken.** At G = 1, a list of countries became "United Kingdom" thirty times.

Read with care, the stuck state looks like what's left when the units that carry specific content are tired: the model's most practiced script.

Fixed after the run:
- repetition is judged within the last 64 tokens;
- G in effect is capped at 2× the slider;
- reading the user's message counts as time passing, so units recover;
- when the conversation no longer fits, the oldest turns are forgotten instead of the chat stopping. The neurons keep their tiredness across the forgetting.

**The experiment for your GPU** (`experiments/neuron_qwen.py`). Conditions: off, token (E8's surface), neuron, full, full + inner loop, shuffled, yoked. Two tasks:

- eight loop-prone open prompts, including "i wonder" and the Chinese poem that looped in Astra's chat: repetition share, distinct bigrams, longest repeating cycle, and the texts, saved for reading;
- E6's word lists with the exact checker.

```
python experiments/neuron_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct --only open   # ~10 min
python experiments/neuron_qwen.py --model Qwen/Qwen2.5-0.5B-Instruct               # + lists, ~30-60 min
```

What would count: tired neurons lower repetition where tired words raised it, shuffled and yoked don't, and the lists don't lose words. What it can't show: whether the text gets *better*, as opposed to less repetitive. That needs reading the saved texts, or a task with an answer.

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
| verified | Astra's MC→NDNF trace reproduces: one thought after a rejection, 2.6× more gain difference than after an input change; half of twin pairs show "same thought, different inside" |
| verified, negative | that trace almost never changes a later thought (1.8% vs 1.3% re-parting) |
| verified, negative | the circuit's steering benefit equals a fixed gain at the same average (timing adds nothing here); full gain is best |
| verified | a gate that never says no never activates the circuit (boost) |
| open | a slower, branch-local trace that outlives divergence |
| verified | reflecting only the fatigue reverses a travelling wave (isotropic and axial wiring), as in Astra's ring |
| verified | against a chiral twist, the reversed wave travels a shrinking distance and dies; stronger fatigue → smaller twist wins (3% at c=1.2) |
| verified | from a symmetric start, noise never picks a direction (0/200); a twist of 7% picks it 38/40, always its own way |
| verified, weak | circular (axial) wiring: same chance of clean travel, ~10% faster; the annulus geometry makes this a weak test |
| verified | one global gain on each concept's own fatigue: veto 55% → 71%, boost 57% → 79%, flow 8% → 22%; plateaus from G ≈ 2 |
| verified, negative | the stall-raises-gain loop doesn't beat a fixed gain of the same average; the flipped-sign loop is clearly worse |
| open → tested (E7) | a task where the right amount of fatigue varies: in a calm/storm world, arousal changes the tempo strongly (7.5 → 16.8 reads per tick) but adds ≤ 0.2 points at matched budget |
| verified, tiny model only | attention-level fatigue causes repetition in the tiny trained Qwen2 (99% → 6% exact at N=8 with G=1) |
| verified, one event (Antti's run) | in Qwen2.5-0.5B, attention fatigue at G=2–4 breaks the one runaway loop at N=60 (87 of the 94 duplicates); G=8 doesn't |
| anecdote (one list) | on Qwen the stall-driven loop leaves good lists alone and breaks the runaway one; the flipped loop doesn't |
| retracted (script bugs) | output fatigue on Qwen: newline was tired, word-start bias missed the looping lists; fixed, not yet rerun |
| verified (replication) | output-level fatigue (frequency penalty, same global gain) removes repetition and raises coverage 46% → 63% at N=24 |
| verified, negative | neither kind recovers forgotten items beyond the trained length; the loop doesn't beat a high constant |
| not yet run | fair (prefix-safe, any-format) output fatigue on Qwen; a test where returning is sometimes correct (Sol, in progress) |
| verified (E7) | at matched reads, no fatigue costs 4.6 points at low budget (45% of reads stale); the advantage disappears with plenty of looking |
| verified (E7) | learned per-unit recovery times shuffled across units: same values, wrong places, −0.75 to −1.0 points at every budget |
| verified (E7) | lateral doubt between ring neighbours: the largest lever (4–6 points); random links of the same number recover most but stay 1.3–1.9 short |
| verified, negative (E7) | the global arousal signal adds ≤ 0.2 points; shifted in time or flipped, it costs up to 1.4 |
| open (E7) | the full sheet is slightly worse at 20 than at 12 reads per tick: noise-driven doubt |
| verified (E8) | Qwen2 restated with a surface input and an attention-received output: equals Hugging Face to 3e-7 with the surface at zero (random Qwen2 of the same architecture) |
| verified (E8) | ONNX export with dynamic lengths and an empty cache: onnxruntime equals PyTorch to ~4e-7; the 4-bit browser build runs in onnxruntime-web, on WebGPU and CPU |
| verified (E8) | the JS field equals the Python field step for step (surface difference 0, recovery times 2e-15) |
| verified (E8) | the in-browser patch of a stock-interface graph equals SurfaceQwen to 5e-7 with a surface applied (tiny stand-in; opset 13 and 18+ forms) |
| verified (E8, Antti's browser) | the patch runs on the real onnx-community Qwen2.5-0.5B graph on WebGPU (24 softmaxes found) |
| verified, negative (E8, one real run) | the self-paced attention surface with "repeating raises G" runs away (G ~12) and locks Qwen into "wonder wonder wonder" |
| not yet run (E8) | the steer and pace experiments on a real model |
| verified (E9) | the neuron forward equals HF Qwen2 at gain 1 (3e-7); unit/head gains and the inner loop act as specified; the browser neuron patch equals it (7e-7); JS field = Python field (6e-8) |
| verified, synthetic only (E9) | units that start looping tire to gain ~0.34 within 20 tokens, others stay ~0.95 |
| observed (E9, one real browser run) | neuron fatigue kept Qwen fluent but, with a whole-conversation repetition signal and an uncapped boost, drove it into one stock answer (G in effect ~17); lowering G restored varied replies; a within-turn list loop ("United Kingdom" x30) was not broken at G = 1 |
| fixed (E9) | repetition window 64 tokens, boost capped at 2x, rest while reading, rolling context that keeps the neurons' state; long prefills fed in 128-token chunks (the stock graph's all-position logits overflowed a WebGPU buffer after a long chat) |
| observed (E9, second real run) | with the unit threshold raised, units barely tire and Qwen behaves close to plain: it still loops inside a turn ("the stars" to the token limit) but answers the next turn freshly ("I'm sorry, I can't continue"); the pull-out happens between turns, not inside a loop |
| open (E9) | loops are periodic (a unit fires every 3rd token in "the stars, the stars"), while the unit rule catches only firing sustained token after token; the new "unit memory" slider (longer facilitation) is the knob to test that |
| not yet run (E9) | the controlled comparison on the real model (experiments/neuron_qwen.py) |
| open | the experience question: none of this addresses why access would feel like anything |
| open | a gate whose *settings* (not only decisions) are learned by the thinker from its own outcomes |

## Run it

```
pip install numpy
python experiments/run.py           # ~6 minutes, writes results/results.json
python experiments/run.py --quick   # ~10 s
python experiments/layer1.py        # E3, ~45 s
python experiments/wave.py          # E4, ~15 s (needs matplotlib)
python experiments/fatigue_gain.py  # E5, ~30 s
python experiments/pulse_sheet.py   # E7, ~5 min (--quick ~1 min), needs matplotlib for the figure
python surface/test_surface.py                         # E8 model + field checks, seconds (needs torch + transformers)
python surface/test_neuron.py                          # E9 model checks
python experiments/neuron_qwen.py --tiny               # E9 experiment plumbing check
python experiments/surface_qwen.py --tiny             # E8 experiment plumbing check
python surface/export_onnx.py --tiny --q4 --out /tmp/w  # E8 export check on a random tiny Qwen2
python transformer/tiny_list_recall.py   # E6, trains a tiny Qwen2 on CPU (~3 min) or loads the checkpoint; needs torch + transformers
```

`gating/thinker.py` is the model, `experiments/run.py` every number above, `index.html` the live twins (the JS port of the same model; numbers above come from Python). `gating/pulse_sheet.py` is E7's sheet; `sheet.html` runs it live in a loop (a JS port with a slow controller holding the reads per tick at the chosen budget).
