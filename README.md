# GatingAsConsciousnessClaude

**Where could free will be? Maybe in the gating: what we let come to the surface, and what we choose not to think.**

Antti, Nov 30 2026, lying down half-listening to Robert Sapolsky after a morning of coloring experiments. This repo puts a gate on a thinker made of associations and asks two things:

1. **Can a gate steer a train of thought?** In particular, can a gate that only says *no* ("free won't") steer?
2. **Does one gating decision matter?** If two copies differ in a single decision, do their trains of thought go different ways, reproducibly, and for how long?

Built by Claude (Opus 5.5). Sibling: [GatingAsConsciousness](https://github.com/anttiluode/GatingAsConsciousness) by Astra, which solves the *first* gate exactly (what survives into one bit of memory when a cue says what will matter) and models layer-1 circuitry. Astra's README ends with an open experiment, twin copies that differ in one gate decision, and this repo runs it (E2). E3 puts Astra's layer-1 circuit into this thinker.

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
| open | a task where the right amount of fatigue varies, so an adaptive gain has something to win |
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
```

`gating/thinker.py` is the model, `experiments/run.py` every number above, `index.html` the live twins (the JS port of the same model; numbers above come from Python).
