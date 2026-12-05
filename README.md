# Ballot Signature Verification with Vision-Language Models

PS 101 (Caltech, Fall 2026) research project — Rayhan Zirvi & Sanzhar Bissenali.

**Project page: https://sanzharbissenali.github.io/ballot-signature-vlm/** (source in `docs/`).

Election officials verify mail-ballot signatures by eye, which is slow, inconsistent,
and rejects valid ballots at unequal rates across voter groups. We fine-tune an
open-weight vision-language model (Qwen, LoRA) to compare a ballot envelope
signature against a reference signature and output match / no-match with a
calibrated confidence, so human reviewers can focus on genuinely ambiguous cases.

## Highlights (Nov 28, 2026)

**Main result (test set: 360 pairs from 15 held-out writers, never used for any
choice).** LoRA-fine-tuned Qwen3.5 beats both frontier API models at every
size, and the bigger the model, the better. The US open-weight Inkling 2 Mini,
fine-tuned the same way, matches the best Qwen model:

| System | AUC [95% CI] | EER | Accuracy @0.5 | FRR @0.5 (valid rejected) | FAR @0.5 (forgery accepted) | Accuracy @val-EER threshold |
|---|---|---|---|---|---|---|
| **Inkling 2 Mini + LoRA** (attention only) | **0.979 [0.96, 0.99]** | **8.3%** | 89.4% [85, 94] | 3.9% | 17.2% | **91.9%** |
| **Qwen3.5-9B + LoRA** | 0.972 [0.95, 0.99] | 9.4% | **91.1%** [87, 95] | 10.0% | **7.8%** | 89.7% |
| Qwen3.5-4B + LoRA | 0.949 [0.90, 0.98] | 12.2% | 87.5% [82, 93] | 2.8% | 22.2% | 87.2% |
| Qwen3.5-2B + LoRA | 0.914 [0.83, 0.98] | 14.7% | 86.9% [79, 94] | 8.3% | 17.8% | 82.2% |
| Claude Haiku 5.5 (zero-shot) | 0.806 [0.73, 0.87] | 26.1% | 70.3% [65, 76] | 7.8% | 51.7% | 71.7% |
| GPT-6 Luna (zero-shot) | 0.793 [0.75, 0.84] | 27.5% | 58.6% [55, 64] | 1.1% | 81.7% | 71.7% |
| Qwen3.5-9B zero-shot | 0.724 [0.66, 0.80] | 32.5% | 58.6% | 67.2% | 15.6% | 67.5% |
| Inkling 2 Mini zero-shot | 0.702 [0.60, 0.81] | 33.9% | 65.0% | 22.2% | 47.8% | 65.6% |
| Qwen3.5-4B zero-shot | 0.686 [0.61, 0.78] | 35.8% | 50.3% | 0.0% | 99.4% | 63.6% |
| Qwen3.5-2B zero-shot | 0.623 [0.56, 0.70] | 45.3% | 50.3% | 0.0% | 99.4% | 56.1% |
| Qwen2-VL-2B zero-shot | 0.545 [0.49, 0.61] | 46.4% | 52.8% | 1.7% | 92.8% | 52.5% |
| *Image statistics only* | *0.59–0.65* | | | | | |

Brackets: 95% CIs from resampling writers. Recipe: LoRA rank 32 on every
language-model linear layer, lr 1e-4, 600 steps × 8 fresh pairs, binarized and
cropped images, step-600 checkpoint (Inkling: rank 32 on the attention layers
only, lr picked on val from {1e-4, 2e-4}). Paired writer bootstrap: every LoRA model
beats Claude Haiku 5.5 on AUC (9B: +0.17 [+0.10, +0.23]; Inkling: +0.17
[+0.11, +0.24]), 9B beats 2B (+0.06 [+0.01, +0.11]), and Inkling vs 9B is
+0.007 [−0.013, +0.027], i.e. no detectable difference. Caveat: our models are trained on CEDAR (other
writers), the API models have never seen it.

**Cross-dataset check: ICDAR SigComp 2011, Dutch offline test set** (1,287
pairs, 54 writers, a different country, scanner and set of forgers; no model
was trained or tuned on it). Fine-tuning on CEDAR carries over, and Inkling 2
Mini + LoRA is now clearly ahead of the Qwen models:

| System | CEDAR test AUC | SigComp AUC [95% CI] | EER | Accuracy @0.5 | FRR @0.5 | FAR @0.5 | Accuracy @CEDAR-val threshold |
|---|---|---|---|---|---|---|---|
| **Inkling 2 Mini + LoRA** | 0.979 | **0.905 [0.88, 0.93]** | **17.4%** | **78.2%** | 4.5% | 39.4% | **81.8%** |
| Qwen3.5-9B + LoRA | 0.972 | 0.871 [0.84, 0.90] | 21.9% | 71.1% | 4.5% | 53.7% | 73.2% |
| Qwen3.5-4B + LoRA | 0.949 | 0.870 [0.84, 0.90] | 21.9% | 68.1% | 1.7% | 62.4% | 76.5% |
| Qwen3.5-2B + LoRA | 0.914 | 0.847 [0.81, 0.88] | 24.7% | 69.2% | 6.3% | 55.6% | 74.0% |
| GPT-6 Luna (zero-shot) | 0.793 | 0.763 [0.73, 0.80] | 31.1% | 58.6% | 1.5% | 81.9% | 65.7% |
| Claude Haiku 5.5 (zero-shot) | 0.806 | 0.734 [0.70, 0.77] | 32.9% | 68.5% | 20.8% | 42.3% | 67.0% |
| Qwen3.5-9B zero-shot | 0.724 | 0.686 [0.65, 0.72] | 36.3% | 51.9% | 93.5% | 2.0% | 57.1% |
| Inkling 2 Mini zero-shot | 0.702 | 0.630 [0.59, 0.67] | 41.2% | 60.7% | 57.9% | 20.5% | 61.2% |
| *Image statistics only* | *0.59–0.65* | *0.71–0.82* | | | | | |

Paired writer bootstrap, Inkling + LoRA minus: Qwen-9B + LoRA +0.035 [+0.012,
+0.057], Qwen-4B +0.036 [+0.013, +0.058], Qwen-2B +0.059 [+0.035, +0.082],
Luna +0.142 [+0.111, +0.174], Haiku +0.172 [+0.133, +0.208]. Every model loses
0.03–0.10 AUC against CEDAR, and at 0.5 the fine-tuned models accept many
forgeries (FAR 39–62%); the CEDAR-val threshold helps them. Caveat: SigComp
has its own shortcut: even after binarizing and cropping, image statistics
(mostly stroke width) reach AUC 0.71–0.82 ([`src/check_shortcut_sigcomp.py`](src/check_shortcut_sigcomp.py)).
Averaging AUC within stroke-width bins costs the fine-tuned models ≤ 0.01 and
the zero-shot and API models 0.03–0.05 ([`src/sigcomp_report.py`](src/sigcomp_report.py)).
Data: Liwicki et al., ICDAR 2011; research use only, and its terms forbid
showing the images, so none appear here.

**RL check: GRPO with a short written comparison, Qwen3.5-2B and 9B** (Nov 26–28).
SigComp's 54 writers were split 30 train / 8 val / 16 test. Starting from the
CEDAR-trained adapter, the model writes two or three sentences comparing
the signatures and then "Answer: genuine|forged"; GRPO rewards a correct
verdict that follows a comparison (240 steps × 8 pairs × 8 samples, ≤ 128
tokens). Control (2B only): the same 240 steps of ordinary one-word SFT on the same
writers. Test on the 16 held-out SigComp writers (384 pairs):

| System | SigComp-test AUC [95% CI] | Acc @0.5 | FRR | FAR | Stroke-width-adjusted AUC | CEDAR test AUC |
|---|---|---|---|---|---|---|
| 2B SFT start (one word) | 0.863 [0.82, 0.90] | 71.1% | 3.6% | 54.2% | 0.874 | 0.914 |
| 2B SFT start, asked to reason | 0.857 | 72.7% | 8.3% | 46.4% | 0.87 | — |
| **2B continued SFT (control)** | **0.900** [0.86, 0.93] | **79.9%** | 9.9% | 30.2% | 0.874 | — |
| **2B GRPO** | 0.893 [0.87, 0.92] | 79.7% | 14.6% | **26.0%** | **0.894** | 0.916 |
| 9B SFT start (one word) | 0.888 [0.83, 0.94] | 72.7% | 3.1% | 51.6% | 0.873 | 0.972 |
| 9B GRPO | 0.878 [0.82, 0.93] | **80.7%** | 6.2% | 32.3% | 0.867 | 0.965 |
| Inkling 2 Mini + LoRA (no SigComp training) | 0.898 | 77.9% | 6.2% | 38.0% | 0.874 | 0.979 |

On 2B, GRPO and the control both beat the starting point (GRPO +0.029
[+0.009, +0.049]) and tie each other (−0.007 [−0.027, +0.018]); GRPO kept
CEDAR (+0.002 [−0.012, +0.018]) and leans least on the stroke-width shortcut.
On 9B, GRPO did not raise AUC on SigComp test (−0.010 [−0.028, +0.009]) and
CEDAR test moved by −0.007 [−0.019, +0.004]; accuracy at 0.5 rose (72.7% →
80.7% on SigComp, 91.1% → 91.4% on CEDAR) because it accepts fewer forgeries.
Both GRPO models always end their comparison in a verdict that agrees with
the score. Inkling 2 Mini was too slow to sample from for GRPO (≈ 31 min per
step) ([details](docs/PIPELINE.md#127-grpo-on-qwen35-9b-inkling-2-mini-too-slow-done-2026-11-28)).

**Final out-of-distribution test: signatures collected in class** (Nov 28).
26 classmates each signed twice (A, B) and had two other students imitate
their signature (C, D); one scan per sheet, 6 pairs per sheet = 156 pairs
(52 genuine, 104 forged), amateur forgers, everyday pens. No system was
trained or tuned on these, and the system list and thresholds were fixed
before scoring:

| System | AUC [95% CI] | EER | Acc @own rule | Acc @val threshold (FRR / FAR) | Pen-adjusted AUC |
|---|---|---|---|---|---|
| **Inkling 2 Mini + LoRA (CEDAR)** | **0.898 [0.84, 0.95]** | **17.8%** | **76.3%** | **80.8%** (11.5% / 23.1%) | **0.850** |
| Qwen3.5-9B + LoRA (CEDAR) | 0.815 [0.73, 0.88] | 26.4% | 71.8% | 74.4% (19.2% / 28.8%) | 0.791 |
| 9B GRPO | 0.808 [0.75, 0.86] | 26.9% | 73.7% | 73.7% (30.8% / 24.0%) | 0.800 |
| 2B continued SFT (control) | 0.777 [0.70, 0.85] | 27.9% | 64.1% | 66.7% (26.9% / 36.5%) | 0.739 |
| Qwen3.5-2B + LoRA (CEDAR) | 0.762 [0.67, 0.85] | 26.9% | 59.0% | 68.6% (28.8% / 32.7%) | 0.758 |
| 2B GRPO | 0.760 [0.67, 0.85] | 32.2% | 69.2% | 66.0% (28.8% / 36.5%) | 0.736 |
| GPT-6 Luna (zero-shot) | 0.735 [0.66, 0.81] | 33.2% | 45.5% | 71.2% (50.0% / 18.3%) | 0.680 |
| Inkling 2 Mini zero-shot | 0.664 [0.59, 0.75] | 39.4% | 58.3% | 58.3% (40.4% / 42.3%) | 0.530 |
| Claude Haiku 5.5 (zero-shot) | 0.661 [0.58, 0.74] | 34.6% | 64.7% | 64.1% (48.1% / 29.8%) | 0.660 |
| Qwen3.5-9B zero-shot | 0.613 [0.54, 0.69] | 40.4% | 61.5% | 62.8% (61.5% / 25.0%) | 0.584 |
| Qwen3.5-2B zero-shot | 0.545 [0.48, 0.61] | 45.7% | 33.3% | 54.5% (51.9% / 42.3%) | 0.492 |

Own rule = 0.5 (API models: their stated verdict). Val threshold = the val
EER threshold of the data each system was last tuned on (CEDAR val; SigComp
val for the control and GRPO models). Paired writer bootstrap: Inkling + LoRA
beats Qwen-9B + LoRA (+0.083 [+0.017, +0.165]), GPT-6 Luna (+0.163 [+0.089,
+0.238]) and Claude Haiku 5.5 (+0.237 [+0.151, +0.324]); fine-tuning on CEDAR
adds +0.20 to +0.23 AUC to each open model; GRPO changes nothing measurable
(9B GRPO − 9B LoRA −0.007 [−0.040, +0.030]; 2B GRPO − control −0.017
[−0.054, +0.010]). **Caveat, the pen:** each student wrote A and B with
their own pen and the imitations came from other pens, so the difference in
stroke width alone separates genuine from forged pairs (AUC 0.83). Real
ballots do not have this cue. "Pen-adjusted" averages AUC within bins of
that difference: Inkling + LoRA stays first and every fine-tuned model stays
above every zero-shot and API model, while close systems swap places
([`src/class_report.py`](src/class_report.py), [details](docs/PIPELINE.md#128-class-collected-sheets-final-evaluation-done-2026-11-28)).

**1. CEDAR leaks the label through the scan background — fixed.** Every genuine
scan has a light-gray background and every forgery a pure-white one. A
logistic regression on brightness statistics alone separates genuine from
forged images of *unseen* writers perfectly (**AUC 1.000**), so a fine-tuned
model could score near 100% without reading any handwriting. All images, for
every system, are now binarized (black ink on white) and cropped to the
signature, which drops that trivial classifier to AUC 0.59–0.65
([`src/check_shortcut.py`](src/check_shortcut.py)). Earlier numbers made on raw
scans are archived in `results/archive/`.

**2. Zero-shot baselines** (binarized images; 360 test pairs from 15
held-out writers; brackets = 95% CIs from resampling writers; accuracy/FRR/FAR
at each model's own 0.5 verdict):

| System | Accuracy | FRR (valid ballot rejected) | FAR (forgery accepted) | AUC | EER |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | 70.3% [65, 76] | 7.8% | 51.7% | 0.806 [0.73, 0.87] | 26.1% |
| GPT-6 Luna | 58.6% [55, 64] | 1.1% | 81.7% | 0.793 [0.75, 0.84] | 27.5% |
| Qwen3.5-9B | 58.6% [54, 62] | 67.2% | 15.6% | 0.724 [0.66, 0.80] | 32.5% |
| Qwen3.5-4B | 50.3% [50, 51] | 0.0% | 99.4% | 0.686 [0.61, 0.78] | 35.8% |
| Qwen3.5-2B | 50.3% [50, 51] | 0.0% | 99.4% | 0.623 [0.56, 0.70] | 45.3% |
| Qwen2-VL-2B | 52.8% [51, 56] | 1.7% | 92.8% | 0.545 [0.49, 0.61] | 46.4% |
| *Image statistics only (floor)* | | | | *0.59–0.65* | |

Both API models rank pairs about equally well and both are far too trusting at
their own verdicts — GPT-6 Luna accepts 82% of skilled forgeries. Zero-shot
Qwen improves steadily with size (AUC 0.55 → 0.62 → 0.69 → 0.72) but stays below
the API models and is badly calibrated: the 2B and 4B call almost every pair
genuine, the 9B calls most pairs forged. **Target for our fine-tuned Qwen
models: AUC > 0.81, EER < 26%.**

**3. Choosing the recipe (val only).** A learning-rate × rank sweep on Qwen3.5-2B (6 runs × 600 steps of 8 pairs)
takes val AUC from 0.62 zero-shot to **0.96** (rank 32, lr 1e-4; EER 9%, 87.5%
accuracy), vs 0.82 for Claude Haiku 5.5 and 0.78 for GPT-6 Luna on the same val
pairs. Rank 32 beats rank 8 at every learning rate; 5e-5 is too slow; 1e-4 and
2e-4 tie on AUC and 1e-4 wins on EER, val loss and safety for the bigger
models. Caveats: picked on val (test still untouched), and the model is a
CEDAR specialist while the API models are zero-shot.

![2B sweep learning curves](figures/sweep_2b.png)

Full method: [docs/PIPELINE.md](docs/PIPELINE.md) · progress log: [blog.md](blog.md).

## Pipeline

Full details (models, LoRA setup, prompt/loss masking, metrics, baselines):
**[docs/PIPELINE.md](docs/PIPELINE.md)**.

```
data/raw/               CEDAR signature dataset (55 writers x 24 genuine + 24 forged)
src/prepare_cedar.py    extract + validate raw images, write per-writer manifest
src/make_pairs.py       build (reference, query, label) pairs + writer-disjoint splits
src/prepare_class.py    crop photos of class collection sheets into eval pairs
src/task.py             the task every system sees: pairs, prompt, image preprocessing
src/vlm_common.py       load any Qwen VLM; P(genuine) from answer-token logits
src/evaluate.py         Qwen zero-shot (or --adapter for LoRA) on val/test
src/train_lora.py       LoRA fine-tuning in steps, fresh pairs each step, val every 50 steps
src/plot_sweep.py       learning curves of the 2B hyperparameter sweep
src/plot_losses.py      train vs val loss, AUC, EER per checkpoint (2B/4B/9B)
src/paired_bootstrap.py paired writer-bootstrap test of AUC differences
src/baseline_claude.py  Claude baseline via the `claude` CLI (subscription)
src/baseline_openai.py  GPT-6 baseline via the OpenAI Responses API
src/metrics.py          accuracy, FRR, FAR, AUC, EER, writer-bootstrap CIs
src/results.py          resumable prediction files + summaries in results/
src/results_table.py    all test results as one markdown table
src/check_shortcut.py   the background-shortcut check (raw vs binarized images)
```

Splits are **writer-disjoint** (no writer appears in both train and test), so the
model must learn signature comparison, not memorize writers — this mirrors the real
deployment setting, where every voter is a new "writer."

## Data

- **CEDAR** (Buffalo): 55 writers, 24 genuine + 24 skilled forgeries each
  (2,640 images). Public: https://cedar.buffalo.edu/NIJ/data/signatures.rar
- **ICDAR SigComp 2011**, Dutch offline test set (cross-dataset evaluation only):
  54 writers, 646 references, 1,287 questioned (648 genuine, 639 skilled
  forgeries). Liwicki et al., ICDAR 2011; research use only, images may not be
  shown. See `src/prepare_sigcomp.py` for download and pairing.
- **Class-collected sheets** (final evaluation only): 26 classmates, 2 genuine
  signatures + 2 imitations by other students each. Collected with consent
  for this project; the images are not committed and are not shown.
  See `src/prepare_class.py`.

Raw data is not committed; run `python src/prepare_cedar.py` (and
`python src/prepare_sigcomp.py`) after downloading.

## Setup

```
pip install -r requirements.txt
```

The GPT-6 baseline reads `OPENAI_API_KEY` from a `.env` file in the repo root
(gitignored). The Claude baseline uses a logged-in `claude` CLI.

## Status (Nov 28, 2026)

- [x] Repo, data pipeline, writer-disjoint splits (30 train / 10 val / 15 test writers)
- [x] Found and removed the CEDAR background shortcut (binarize + crop)
- [x] Multi-model support (Qwen2-VL, Qwen3.5, Qwen3.8), probability scoring, AUC/EER, bootstrap CIs
- [x] Zero-shot baselines: Claude Haiku 5.5, GPT-6 Luna, Qwen3.5-2B/4B/9B, Qwen2-VL-2B
- [x] LoRA sweep on Qwen3.5-2B; LoRA on 4B and 9B; one test evaluation
- [x] Inkling 2 Mini (US open-weight MoE): feasibility check
- [x] Inkling 2 Mini zero-shot: val AUC 0.753, test 0.702 (thinking, explain prompt, batching and RL tried or costed and dropped)
- [x] Inkling 2 Mini SFT: lr 1e-4 and 2e-4 (5e-5 cancelled), lr 1e-4 picked on val, test AUC 0.979 ([details](docs/PIPELINE.md#12-next-inkling-2-mini-a-us-open-weight-model-plan-2026-11-24))
- [x] Cross-dataset evaluation on ICDAR SigComp 2011 (Dutch, offline): Inkling + LoRA AUC 0.905, best of 8 systems
- [x] GRPO on Qwen3.5-2B with a short written comparison, trained on 30 SigComp writers: SigComp-test AUC 0.893 vs 0.863 at the start; ties the continued-SFT control (0.900) ([details](docs/PIPELINE.md#126-grpo-on-qwen35-2b-trained-on-sigcomp-done-2026-11-27))
- [x] GRPO on Qwen3.5-9B: SigComp test AUC 0.878 vs 0.888 at the start, CEDAR test 0.965 vs 0.972; accuracy @0.5 up (Inkling 2 Mini: ≈ 31 min per step, too slow; [details](docs/PIPELINE.md#127-grpo-on-qwen35-9b-inkling-2-mini-too-slow-done-2026-11-28))
- [x] Evaluation on class-collected signatures (26 writers, 156 pairs): Inkling + LoRA AUC 0.898, best of 11 systems; pen caveat ([details](docs/PIPELINE.md#128-class-collected-sheets-final-evaluation-done-2026-11-28))
- [ ] Calibration, error analysis (by final report)

---

*Per the course AI policy: development aided by Claude (Claude Code); prompts and
session logs are retained for end-of-quarter disclosure.*

The project page is set in Computer Modern (CMU fonts, SIL Open Font License; see `docs/static/fonts/cmu/OFL.txt`).
