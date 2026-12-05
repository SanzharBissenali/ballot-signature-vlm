# Project blog

A running log of what we did, what we found, and what we decided. Newest
entries at the top. Technical details live in [docs/PIPELINE.md](docs/PIPELINE.md).

---

## 2026-11-30 — Why GRPO: plain fine-tuning stops at the answer

GRPO never changed AUC, and on SigComp plain fine-tuning on the same 30
writers (the control) did as well, so the obvious objection is that RL adds
nothing. We asked the control to write a comparison before its verdict, as
GRPO does, on SigComp test and CEDAR test.

| 2B, same SigComp writers | AUC SigComp | AUC CEDAR | Answers with no comparison |
|---|---|---|---|
| Control, one word | 0.900 | 0.926 | – |
| Control, asked to explain | 0.897 | 0.919 | 50% · 49% |
| GRPO | 0.893 | 0.916 | 0% · 0% |

- AUC is the same (GRPO − control: −0.004 and −0.003, intervals cover zero).
- The control skips the comparison in half its answers, and in 72% of CEDAR
  forgeries; it just writes "Answer: forged". GRPO writes one every time,
  and longer (≈ 53 vs 30 tokens).
- **Decision (Sanzhar).** This is the reason for GRPO: a written comparison on
  every verdict at no cost in accuracy. Whether the comparisons are faithful
  to the images is still open.

## 2026-11-28 (night) — Class-collected sheets: the final test

**Data.** Sanzhar scanned the sheets: 27 pages, one sheet scanned twice, so
26 writers and 156 pairs (52 genuine, 104 imitations by classmates). Getting
clean crops took three fixes to the cropper (faint box borders, students
signing on the border line, stray specks that stretched the model's input
to the whole box); Sanzhar checked the exact model inputs before scoring.

**A new shortcut: the pen.** Each student signed A and B with their own pen
and the imitations came from other students' pens, so the difference in
stroke width alone separates genuine from forged pairs with AUC 0.83. Real
ballots do not come with this cue, so every table also has a pen-adjusted
AUC (AUC within bins of that difference).

**Results** (11 systems, list and thresholds fixed before scoring):

| System | AUC [95% CI] | Pen-adjusted AUC | Accuracy @val threshold |
|---|---|---|---|
| Inkling 2 Mini + LoRA | 0.898 [0.84, 0.95] | 0.850 | 80.8% |
| Qwen3.5-9B + LoRA | 0.815 [0.73, 0.88] | 0.791 | 74.4% |
| 9B GRPO | 0.808 [0.75, 0.86] | 0.800 | 73.7% |
| 2B control | 0.777 [0.70, 0.85] | 0.739 | 66.7% |
| Qwen3.5-2B + LoRA | 0.762 [0.67, 0.85] | 0.758 | 68.6% |
| 2B GRPO | 0.760 [0.67, 0.85] | 0.736 | 66.0% |
| GPT-6 Luna | 0.735 [0.66, 0.81] | 0.680 | 71.2% |
| Inkling 2 Mini zero-shot | 0.664 [0.59, 0.75] | 0.530 | 58.3% |
| Claude Haiku 5.5 | 0.661 [0.58, 0.74] | 0.660 | 64.1% |
| Qwen3.5-9B zero-shot | 0.613 [0.54, 0.69] | 0.584 | 62.8% |
| Qwen3.5-2B zero-shot | 0.545 [0.48, 0.61] | 0.492 | 54.5% |

- Every model we also scored on CEDAR does worse here, and the ranking from CEDAR and
  SigComp holds: Inkling + LoRA first, then the fine-tuned Qwen models, then
  the API and zero-shot models.
- Inkling + LoRA beats Qwen-9B + LoRA (+0.083 [+0.017, +0.165]), Luna
  (+0.163) and Haiku (+0.237). Fine-tuning on CEDAR adds about +0.2 AUC to
  each open model on handwriting it never saw.
- GRPO changes nothing measurable here either (9B: −0.007 [−0.040, +0.030]).
- Thresholds carry over unevenly: at its own verdict GPT-6 Luna accepts 80%
  of the imitations.

**Next.** Calibration and error analysis, figures, write-up.

## 2026-11-28 — GRPO on Qwen3.5-9B: same AUC, higher accuracy, readable verdicts

**What ran.** The 2B GRPO recipe, unchanged, on Qwen3.5-9B from its CEDAR
adapter: 240 steps on the 30 SigComp train writers (19 h), then the final
checkpoint on SigComp val, SigComp test and CEDAR test (6 h). No SFT control
this time (Sanzhar's call); Inkling 2 Mini was too slow to sample from.

**Results.**

| | 9B before | 9B GRPO | Difference in AUC |
|---|---|---|---|
| SigComp test AUC (16 held-out writers) | 0.888 | 0.878 | −0.010 [−0.028, +0.009] |
| SigComp test accuracy @0.5 | 72.7% | 80.7% | |
| CEDAR test AUC (first dataset) | 0.972 | 0.965 | −0.007 [−0.019, +0.004] |
| CEDAR test accuracy @0.5 | 91.1% | 91.4% | |

- The ranking of pairs (AUC) did not improve on either test set, and CEDAR
  did not drop beyond noise. Accuracy at 0.5 went up on SigComp because the
  model accepts fewer forgeries (FAR 51.6% → 32.3%; FRR 3.1% → 6.2%).
- Unlike 2B, 9B gave GRPO little to learn from: in most groups all 8
  sampled answers were right or all wrong, and almost half of the last 60
  steps made no update.
- Every answer ends in a verdict that matches the score (67 tokens on
  average). The comparisons read well; some name concrete features, some
  overstate, and at least one is wrong with the right verdict (it called a
  CEDAR signature Cyrillic). A human check against the images is still
  open.

**Next.** The class-collected sheets: Sanzhar is scanning them; the
students' consent covers sending them to the Anthropic and OpenAI APIs.

## 2026-11-27 — GRPO on Qwen3.5-2B: ties plain SFT, but writes its reasons

**Why RL, and why on SigComp.** After SFT our models get almost every CEDAR
training pair right, so GRPO would see groups of answers that all agree and
learn nothing. On SigComp the 2B model was at AUC 0.85, so there was room.
Sanzhar: start with the smallest model, train on SigComp, and give the
comparison at least 128 tokens (64 looked too short for a real comparison).

**Setup.** SigComp's 54 writers split once into 30 train / 8 val / 16 test
(`src/split_sigcomp.py`). From the CEDAR-trained 2B adapter, the model writes
two or three sentences comparing the signatures, then "Answer: genuine" or
"Answer: forged". Per step, 8 fresh pairs × 8 sampled answers; reward 1 for a
correct verdict after at least 8 words of comparison; KL to the start
adapter; 240 steps (8 h 17 min).
To tell RL apart from simply seeing SigComp, a control got the same 240 steps
of ordinary one-word SFT on the same writers.

**Results on the 16 held-out SigComp writers (AUC):** start 0.863 → **GRPO
0.893**, control **0.900**; Inkling + LoRA, never trained on SigComp, 0.898.
GRPO vs control −0.007 [−0.027, +0.018]: a tie. Both beat the start (GRPO
+0.029 [+0.009, +0.049]). Accuracy at 0.5: GRPO 79.7% (FRR 14.6%, FAR 26.0%),
control 79.9% (9.9%, 30.2%), start 71.1% (3.6%, 54.2%).

- **The comparison is readable and consistent.** Every GRPO answer ends in a
  verdict, and the verdict always matches the score (stated accuracy 79.7%,
  vs 72.5% for the start model asked to reason). The format alone does not
  help: the start model in the reasoning format scores 0.857.
- **Less stroke-width shortcut.** Averaged within stroke-width bins, GRPO
  stays at 0.894; the control and every other fine-tuned model fall to
  ≈ 0.87.
- **No forgetting on CEDAR:** test AUC 0.916 vs 0.914.
- **Costs:** about 9× slower to score (6 s per pair), scores are almost
  always 0 or 1, and by the end only 0.5–1.5 of 8 groups still disagreed.
- **Caveat:** the comparisons are fluent but generic (on CEDAR test, "the shapes are
  completely different" for skilled forgeries). Nobody has yet checked
  them against the images.

**Decision.** Sanzhar: worth it, mainly because a human reviewer can read the
reasoning. Next, the same recipe on our two strongest models, Inkling 2 Mini
and Qwen3.5-9B, each re-evaluated on CEDAR test (to make sure the first
dataset does not drop) and SigComp test. Smoke tests first to size the runs
(PIPELINE §12.7).

**Update (afternoon).** Smoke tests: both models keep their comparisons
under 128 tokens. 9B takes ≈ 5 min per GRPO step (240 steps ≈ 21 h);
Inkling ≈ 31 min, because sampling 8 answers at once is slow for its
mixture-of-experts layers, so a full run would take over five days.
Sanzhar: GRPO on 9B only, no SFT control.

## 2026-11-25 (evening) — Cross-dataset: SigComp 2011 Dutch, Inkling + LoRA 0.905

**Why.** CEDAR is one dataset with one scanner and one group of forgers. To see
whether the fine-tuned models learned signature comparison rather than CEDAR,
we scored every system, unchanged, on the ICDAR SigComp 2011 Dutch offline
test set: 54 writers, 1,287 pairs (648 genuine, 639 skilled forgeries), each
questioned signature paired with one random reference of the same writer.
Sanzhar checked a side-by-side of random CEDAR and Dutch pairs first (kept
local: the SigComp terms forbid showing the images) and judged them similar.

**Shortcut check first.** On the raw scans, ink colour gives the label away
(AUC 0.99–1.00). Our binarize + crop removes that, but image statistics still
reach AUC 0.71–0.82, mostly stroke width. Sanzhar: run it anyway, the models
were not trained to pick up this cue.

**Results (AUC, 95% CI):** Inkling 2 Mini + LoRA **0.905** [0.88, 0.93];
Qwen3.5-9B + LoRA 0.871; 4B 0.870; 2B 0.847; GPT-6 Luna 0.763; Claude Haiku
5.5 0.734; Qwen3.5-9B zero-shot 0.686; Inkling zero-shot 0.630. Inkling + LoRA
reaches 78.2% accuracy at 0.5 (FRR 4.5%, FAR 39.4%) and 81.8% at the CEDAR-val
threshold (FRR 8.8%, FAR 27.7%).

- On CEDAR Inkling and Qwen-9B were tied (+0.007); here Inkling is ahead of
  every Qwen model (vs 9B: +0.035 [+0.012, +0.057]).
- Every system drops 0.03–0.10 AUC from CEDAR, but the fine-tuned models
  stay 0.08–0.17 above the API models.
- At 0.5 the fine-tuned models accept too many forgeries (FAR 39–62%); the
  threshold does not transfer across datasets.
- Averaging AUC within stroke-width bins costs the fine-tuned models ≤ 0.01
  and the zero-shot and API models 0.03–0.05, so the fine-tuned scores do not
  look driven by the stroke-width cue (a coarse check).

**Sanzhar's read:** Inkling is really good.

Next: the class-collected sheets (about 27 students), the final evaluation.

## 2026-11-25 — Inkling SFT: two runs, lr 1e-4 picked, test AUC 0.979

**Training.** Two of the three planned runs (lr 1e-4 and lr 2e-4,
about 7.5 h each). Sanzhar cancelled the lr 5e-5 run: the first two were
already indistinguishable. Peak memory stayed fine.

**Validation (all 240 pairs, step 600).**

| | lr 1e-4 | lr 2e-4 |
|---|---|---|
| AUC | 0.955 [0.93, 0.98] | 0.960 [0.93, 0.99] |
| EER | 12.1% | 10.8% |
| Accuracy @0.5 | 87.5% | 87.1% |
| Forgeries accepted @0.5 | 17.5% | 18.3% |
| NLL | 0.403 | 0.428 |
| Answers with p < 0.05 or > 0.95 | 79% | 87% |

Paired AUC difference: +0.004 [−0.016, +0.020]. Same verdict on 94.6% of pairs.

**Choice: lr 1e-4.** Sanzhar: almost identical; lr 1e-4 is a bit less
overconfident and accepts slightly fewer forgeries. Claude agreed, adding
that lr 1e-4 had the smoother val curve (lr 2e-4 dipped to 70% accuracy and
NLL 1.05 at step 150, with gradient norms up to 22) and that it uses the same
lr as every Qwen run, so the test comparison changes only the model.

**Test (360 pairs, touched once):** AUC **0.979** [0.96, 0.99], EER 8.3%,
accuracy 89.4% at 0.5 (FRR 3.9%, FAR 17.2%), 91.9% at the val-EER threshold.
Paired writer bootstrap of AUC:
- vs Qwen3.5-9B + LoRA: +0.007 [−0.013, +0.027], no detectable difference.
- vs Qwen3.5-4B: +0.030 [−0.005, +0.075]; vs 2B: +0.065 [+0.004, +0.139].
- vs Claude Haiku 5.5: +0.173 [+0.106, +0.240]; vs GPT-6 Luna: +0.186 [+0.130, +0.238].
- vs zero-shot Inkling: +0.277 [+0.169, +0.383].

So a US open-weight model does the job as well as the best Chinese one, with
only 17.5 M trainable parameters (attention only).

**Next.** Cross-dataset check on ICDAR SigComp 2011 (Dutch, offline; research
use, images may not be shown in publications), then the class-collected
sheets (27 students, 162 pairs) as the final evaluation.

---

## 2026-11-24 (late night) — Inkling zero-shot; thinking, explanations, batching and RL dropped

**Zero-shot Inkling** (one-word prompt, answer slot prefilled, answer mass
1.000): val AUC 0.753 [0.65, 0.86], test AUC 0.702 [0.60, 0.81]. That is close
to zero-shot Qwen3.5-9B (0.724) and below the API models (~0.80).

**What we dropped, and why** (details in [docs/PIPELINE.md §12.2](docs/PIPELINE.md)):
- **Thinking.** It takes 146 s per pair even at low effort (about 25 h for val
  + test). After thinking, every answer was exactly 0 or 1.
- **Verdict-then-explain prompt** (Sanzhar's idea, to give human reviewers a
  reason). Zero-shot, it made the model call everything genuine (val AUC 0.62),
  and the model never explained anything. Reverted.
- **Batching.** Padding changes Inkling's outputs (up to 0.41 in P(genuine)),
  and it doesn't speed up training anyway.
- **RL.** One run would only cover about 50 training pairs in a reasonable
  time, so we dropped it.

**Phase 2:** three SFT runs (lr 1e-4, 2e-4, 5e-5), about 7 h
each.

---

## 2026-11-24 (night) — Plan: Inkling 2 Mini, a US open-weight model

A tool for checking signatures in US elections is easier to trust if it is
built on a US model, so we repeat the pipeline on **Inkling 2 Mini**
(Thinking Machines Lab, Apache 2.0, a 26.4 B mixture-of-experts model with
3.4 B active parameters per token). Full plan: [docs/PIPELINE.md §12](docs/PIPELINE.md).

**Feasibility check (done).**
- The model loads and works.
- It reasons by default. Prefilling the start of the answer makes it answer
  in one word, with answer mass 1.000.
- It is slow on the Spark: 2.4 s per pair and 54 GB of memory, so about 10 h
  per 600-step training run.
- The zero-shot AUC of 0.70 comes from only 16 val pairs; the real number
  waits for Phase 1.

**Plan (agreed).**
1. Zero-shot Inkling, without and with thinking, on all val and test pairs.
2. SFT with attention-only LoRA (rank 32): three runs, one after another, at
   lr 5e-5 / 1e-4 / 2e-4. Pick by val AUC at the final step, then one test
   evaluation.
3. Stretch: RL (GRPO) with thinking, on a *different* signature dataset. After
   SFT the model gets almost every CEDAR train pair right, which gives GRPO
   no learning signal.

---

## 2026-11-24 (evening) — 4B and 9B, checkpoint choice, and the first test numbers

Same recipe (rank 32, lr 1e-4, 600 steps) on Qwen3.5-4B (about 2 h) and 9B
(about 3.7 h), then every 50-step checkpoint of the 2B, 4B and 9B rescored on
all 240 val pairs (36 checkpoints, about 2.5 h). No failures.

![Loss, AUC and EER per checkpoint](figures/losses.png)

**Checkpoint choice — step 600 for all sizes.** Sanzhar's reading: the lowest
val loss (step 250 for 4B and 9B) is followed by spikes it never returns
below, so it isn't a real optimum; at 600 val loss is back near it and AUC is
higher. Claude agreed, adding that the val-loss spikes line up with
checkpoints that temporarily call most pairs genuine (calibration swings, not
memorization), that steps 500–600 barely differ because the learning rate is
near 0, and that a fixed "end of training" rule keeps val unbiased. Noted:
the 4B ends somewhat overconfident (val loss 0.51 at 600 vs 0.30 at 250).

**Test (one evaluation, 360 pairs, 15 writers):**

| System | Test AUC | EER | Accuracy @0.5 |
|---|---|---|---|
| **Qwen3.5-9B + LoRA** | **0.972** [0.95, 0.99] | **9.4%** | **91.1%** |
| Qwen3.5-4B + LoRA | 0.949 [0.90, 0.98] | 12.2% | 87.5% |
| Qwen3.5-2B + LoRA | 0.914 [0.83, 0.98] | 14.7% | 86.9% |
| Claude Haiku 5.5 | 0.806 [0.73, 0.87] | 26.1% | 70.3% |
| GPT-6 Luna | 0.793 [0.75, 0.84] | 27.5% | 58.6% |
| Qwen3.5-9B zero-shot | 0.724 [0.66, 0.80] | 32.5% | 58.6% |

- Every fine-tuned size beats both API models; paired writer bootstrap:
  9B − Haiku = +0.166 [+0.104, +0.229], 2B − Haiku = +0.108 [+0.041, +0.181].
- The size trend that disappeared on val (all ~0.96) is back on test:
  9B − 2B = +0.058 [+0.008, +0.114].
- The 9B is also the best calibrated: FRR 10%, FAR 8% at its own 0.5 verdict.
  The 2B's val threshold (0.98) transfers poorly to test.
- Caveat for the report: specialist (trained on other CEDAR writers) vs
  zero-shot generalists. Next: the class signature set as an
  out-of-distribution test; optionally temperature scaling.

---

## 2026-11-24 — 2B sweep: rank 32, learning rate 1e-4

Six LoRA runs on Qwen3.5-2B (learning rate {5e-5, 1e-4, 2e-4} ×
rank {8, 32}, 600 steps each, ~70 min per run, one at a time on the
Spark, no failures). Learning curves every 50 steps on a fixed 60 val pairs,
then the full 240-pair val for each final adapter.

![2B sweep learning curves](figures/sweep_2b.png)

| lr | rank | Full-val AUC | EER | Acc @0.5 |
|---|---|---|---|---|
| 5e-5 | 8 | 0.909 | 17.9% | 81.7% |
| 5e-5 | 32 | 0.936 | 12.9% | 82.5% |
| 1e-4 | 8 | 0.937 | 14.6% | 83.3% |
| **1e-4** | **32** | **0.959** | **9.2%** | **87.5%** |
| 2e-4 | 8 | 0.955 | 11.7% | 83.8% |
| 2e-4 | 32 | 0.965 | 12.1% | 84.6% |
| *zero-shot* | | *0.621* | *43.8%* | *50.0%* |

**What we saw.** Fine-tuning helps enormously and fast: every run is above AUC
0.75 by step 50 (zero-shot: 0.62). On val, the fine-tuned 2B (0.96) is far
ahead of Claude Haiku 5.5 (0.82) and GPT-6 Luna (0.78) — with the caveats
that we chose it on val, and that it has trained on CEDAR while the API
models have not.

**Decision: rank 32, learning rate 1e-4.**
Rank 32 wins at every learning rate; 5e-5 is too slow; 1e-4 and 2e-4 tie on
AUC, and 1e-4 has the lower EER, fewer accepted forgeries and lower val loss,
and is the safer learning rate for 4B and 9B. No rank-64 or margin-jitter
check for now.

**Loss never plateaus — is that overfitting?** Training loss keeps falling
(the cosine schedule ends at learning rate 0, and the 30 training writers give
only ~1,440 images, each seen ~6–7 times). What decides stopping is val: val
AUC is still flat-to-rising at step 600, so ranking is not overfitting yet. But
the model is overconfident on unseen writers: val loss on the verdict is 0.50
vs ~0.10 in training, and 18/240 val pairs are confidently wrong. Val loss is
now logged every 50 steps, next to AUC.

**Augmentation used:** pen width (thicker 25%, thinner 15% of images),
rotation ±5°, scale 0.9–1.1 with aspect ±5%. No translation: images are
cropped to the signature, so a shift would only change the margins (a possible
small addition later: random margins, so strokes land differently on the
vision encoder's 32 px patch grid).

**Next.** Same recipe on Qwen3.5-4B and 9B, then the first test-set
evaluation of the fine-tuned models.

---

## 2026-11-23 — On the DGX Spark: environment, zero-shot Qwen, sweep started

**Setup.** Everything lives in one project folder on the DGX Spark:
[`env.sh`](env.sh) points uv, the Python
venv, Hugging Face weights and every cache inside it, so nothing is written
outside it. Stack: torch 2.14 (CUDA 13, ARM64),
transformers 5.24, peft 0.22, flash-linear-attention 0.6. A 20-step LoRA smoke
test on Qwen3.5-2B ran end to end: ~11–12 s per optimizer step (8 pairs). The fla kernel gave identical losses
but no speedup.

**Zero-shot Qwen** (360 test pairs, 15 writers, writer-bootstrap 95% CIs):

| Model | AUC | EER | Acc @0.5 | Acc @val threshold | Says "genuine" |
|---|---|---|---|---|---|
| Qwen3.5-9B | 0.724 [0.66, 0.80] | 32.5% | 58.6% | 67.5% | 24% |
| Qwen3.5-4B | 0.686 [0.61, 0.78] | 35.8% | 50.3% | 63.6% | 99.7% |
| Qwen3.5-2B | 0.623 [0.56, 0.70] | 45.3% | 50.3% | 56.1% | 99.7% |
| Qwen2-VL-2B | 0.545 [0.49, 0.61] | 46.4% | 52.8% | 52.5% | 96% |
| *Haiku 5.5 / GPT-6 Luna* | *0.806 / 0.793* | *26.1% / 27.5%* | | | |

- Clean size trend within Qwen3.5, but even the 9B is below the API models.
- Calibration is the main zero-shot failure: the 2B and 4B call nearly
  everything genuine, the 9B leans forged. AUC (ranking) is much better
  than accuracy (one threshold).
- The 4B and 9B put only ~0.67 and ~0.52 of their probability on the two
  answer words at the answer position; we compare the two words with each
  other, so this doesn't break the score, but zero-shot may be slightly
  understated.

**Decisions.** Train only the latest family, Qwen3.5 at 2B / 4B / 9B
(Qwen3.6/3.8 have no small sizes); Qwen2-VL-2B stays as a zero-shot row.
Sweep on 2B: learning rate {5e-5, 1e-4, 2e-4} × rank {8, 32}, α = 2 × rank,
600 steps, with a learning curve on a fixed 25% of val (60 pairs, all 10 val
writers) every 50 steps. Runs go one at a time
(~12 h total).

---

## 2026-11-22 (evening) — API baselines on clean images: Haiku 5.5 and GPT-6 Luna

Both rerun on binarized images with the new split (360 test pairs, 15
writers; brackets are writer-bootstrap 95% CIs):

| | Accuracy | FRR | FAR | AUC | EER |
|---|---|---|---|---|---|
| Claude Haiku 5.5 (own verdict) | 70.3% [65, 76] | 7.8% | 51.7% | 0.806 [0.73, 0.87] | 26.1% |
| GPT-6 Luna (own verdict) | 58.6% [55, 64] | 1.1% | 81.7% | 0.793 [0.75, 0.84] | 27.5% |
| Haiku at val threshold (0.60) | 71.7% | 15.6% | 41.1% | | |
| Luna at val threshold (0.78) | 71.7% | 32.2% | 24.4% | | |

- The two cheapest frontier models are statistically tied on ranking (AUC
  ~0.80, EER ~26–28%). Both say "genuine" far too often: Luna accepts 82% of
  skilled forgeries at its own verdicts. A threshold tuned on val fixes the
  balance between FAR and FRR, not the ranking.
- Haiku on clean images vs. raw scans: same AUC (0.81), fewer forgeries
  accepted (52% vs 64%) — it wasn't exploiting the background shortcut.
- Costs: ~4–5 s per pair; Haiku ~480 hidden thinking tokens, Luna ~350
  reasoning tokens. Haiku ran on the Claude subscription; Luna on the API.
- **Target for the fine-tuned Qwen models: AUC > 0.81, EER < 26%.**

---

## 2026-11-22 (later) — New split, step-based training, confidence intervals

- **Split 35/5/15 → 30/10/15 writers.** Val doubles to 240 pairs (10 writers),
  so choosing a training step or a threshold no longer hinges on 5 people.
  The 15 test writers are unchanged. Each split has its own random generator.
  Found and fixed: the old pair lists were drawn with replacement and had a
  few repeated pairs (2 in val, 3 in test); pairs are now distinct per writer.
- **Training is measured in optimizer steps, with fresh pairs.** One step =
  8 pairs, each run forward/backward one at a time, then one AdamW update.
  Each step draws 8 *new* random pairs (4 genuine, 4 forged) from the 30 train
  writers, out of ~33,800 possible, instead of cycling a fixed 840-pair list;
  600 steps ≈ 4,400 distinct pairs. With an effectively unlimited pool, an
  "epoch" stops meaning anything, hence steps. Val is scored every 100 steps;
  the best step by val AUC is the one that goes to test.
- **Augmentation is a switch** (`--augment` / `--no-augment`, on by default):
  pen width ±1 px, rotation ±5°, rescale 0.9–1.1, training images only.
- **Writer-bootstrap 95% confidence intervals** on every reported metric
  (resampling writers, since pairs from one writer aren't independent). On
  the archived raw-scan Haiku run, 64.4% accuracy is [59%, 70%]: with 15 test
  writers, differences of a few points are noise.
- Added Qwen3.5-2B (d_model 2048, 24 layers) as the smallest model and the
  one the learning-rate × rank sweep runs on.

---

## 2026-11-22 — Multi-model pipeline, first API baseline, and a dataset shortcut

**Compute.** Prof. Alvarez offered time on an NVIDIA DGX Spark (one GB10
GPU, 128 GB of memory shared by CPU and GPU). Plan: one folder, one
environment, one job at a time, delete model weights when done.

**Code changes.**
- The pipeline now loads any Qwen vision-language model (Qwen2-VL, Qwen3.5,
  Qwen3.8), not just Qwen2-VL. Qwen3.5+ chat templates open a `<think>` block
  by default; we turn thinking off so the first answer token is the verdict.
- Instead of generating text and parsing "genuine"/"forged", we read
  **P(genuine)** directly from the logits of the first answer token. This
  gives a continuous score, so we can report **AUC** and **EER** (standard in
  signature verification) and later set an "uncertain → human review" band.
- Test metrics are also reported at the threshold chosen on val (EER
  threshold), so no decision ever looks at test.
- LoRA now covers every linear layer of the language model. The old recipe
  (attention projections only) would have adapted just 8 of 32 layers on
  Qwen3.5, whose other 24 layers use linear attention.
- New baselines: Claude (through the `claude` CLI on a subscription) and
  GPT-6 (OpenAI Responses API). Both see the same images and task text and
  answer `{verdict, confidence}`.

**Models chosen.** Qwen3.5 at 2B / 4B / 9B as the main axis (one family, three
sizes), Qwen2-VL-2B for continuity with the progress report, Qwen3.8-27B
zero-shot if time allows. MoE models are a possible later
direction.

**First API baseline (raw scans; since archived).** Claude Haiku 5.5 on the
360 test pairs: 64% accuracy at its own verdicts, accepting 64% of skilled
forgeries but rejecting only 7% of genuine signatures (AUC 0.81, EER 29%).
At the val-chosen threshold: 71% accuracy, FAR 47%. Its stated confidences
take only 32 distinct values, so its AUC is coarse.

**The big finding: CEDAR leaks the label through the background.** Genuine
scans have a light-gray background; forgeries are pure white. A logistic
regression on brightness statistics alone separates genuine from forged
images of unseen writers **perfectly (AUC 1.000)**. A fine-tuned model would
very likely have learned "white background = forged" and scored near 100%
on CEDAR while learning nothing about handwriting. Fix: every image, for every
system, is now binarized (black ink on white) and cropped to the signature.
The same trivial classifier then drops to AUC 0.59–0.65, which we will report
as an "image statistics only" floor. We also checked that CEDAR's file
numbering is right (forgeries of writer W really imitate writer W).

Because of this, every earlier number (the progress report's Qwen2-VL 55%
and today's Haiku run) was made on leaky images and has been moved to
`results/archive/`. All baselines will be rerun on binarized images.

**Decisions.**
- Writer split 35/5/15 → 30/10/15 (bigger val; same 15 test writers).
- Mild training augmentation: pen width ±1 px, rotation ±5°, scale 0.9–1.1.
- Train for a fixed number of optimizer steps, scoring val every N steps;
  small learning-rate × rank sweep on the 2B model only.
- Writer-level bootstrap confidence intervals for every reported number.
- SFT (LoRA) first. RL (GRPO, with a short written comparison before the
  verdict) is a stretch goal if SFT is done by about Nov 29.

**Next.** New split, step-based training with fresh pair sampling, rerun
Haiku on binarized images, GPT-6 baselines once we have an API key, then
zero-shot and LoRA runs on the Spark.

---

## 2026-11-10 to 11-16 — Pipeline and progress report (Rayhan)

CEDAR extraction and writer-disjoint pairs; Qwen2-VL-2B zero-shot baseline
(55% accuracy, FRR 20%, FAR 70% on 360 test pairs); resumable LoRA training
on a laptop GPU, with fixes for fp16 divergence (fp32 adapters, gradient
clipping); progress-report deck; script to turn photos of class collection
sheets into evaluation pairs.
