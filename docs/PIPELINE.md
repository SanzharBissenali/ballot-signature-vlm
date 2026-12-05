# Pipeline: what we train, how, and how we measure it

Status as of 2026-11-22. All numbers in this document come from the code or from
the models' own configs and processors (inspected without weights), unless
marked *estimate*.

## 1. The task

A ballot reviewer sees a voter's **reference signature** (on file) and the
**questioned signature** (on the envelope) and decides *genuine* or *forged*.
Every system we evaluate gets exactly that: two images plus the same task text,
and it must produce a verdict and a score P(genuine).

Two error types, in election terms:

| Error | Definition | Consequence |
|---|---|---|
| **FRR** (false rejection) | genuine called forged | a valid ballot is challenged |
| **FAR** (false acceptance) | forgery called genuine | a fraudulent ballot counts |

## 2. Data

**CEDAR** (U. Buffalo): 55 writers × 24 genuine + 24 *skilled* forgeries
(forgers had seen the genuine signature) = 2,640 grayscale scans. All 2,640 now
extract cleanly; the "17 corrupted files" in the progress report were a
limitation of an older macOS `tar` RAR reader, not of the archive.

**Pairs.** A *positive* pair is two different genuine samples of one writer
(reference, query); a *negative* pair is a genuine reference plus a skilled
forgery *of the same writer*. Negatives are therefore the hard, realistic
case: same name, same style, different hand. Each writer allows 24 × 23 = 552
ordered positive and 24 × 24 = 576 negative pairs (1,128 in total).

**Writer-disjoint splits** (`src/make_pairs.py`, writer shuffle seed 13) — no
writer appears in two splits, so the model cannot pass by memorizing writers
(every real voter is a new writer):

| Split | Writers | Pairs | Genuine / forged | Used for |
|---|---|---|---|---|
| train | 30 | fresh each step from ~33,800 possible (fixed list of 720 only for `--pairs fixed`) | balanced | LoRA training |
| val | 10 | 240 fixed | 120 / 120 | step selection, decision threshold |
| test | 15 | 360 fixed | 180 / 180 | the reported numbers, touched once per system |

Val and test pairs are a fixed list: 24 distinct pairs per writer (12 + 12),
each split drawn with its own random generator so resizing one split never
changes another. The 15 test writers are the same as in the progress report
(the split moved from 35/5/15 to 30/10/15 by shifting 5 writers from train to
val). **All systems are evaluated on these pairs**; earlier numbers are
archived.

**ICDAR SigComp 2011, Dutch offline test set** (`src/prepare_sigcomp.py`),
evaluation only. 54 writers; 646 genuine references and 1,287 questioned
signatures (648 genuine, 639 skilled forgeries). File names: `NN_III` is
genuine for writer III, `NN_FFFFIII` a forgery of III by forger FFFF. Each
questioned signature is paired with one reference of the same writer, drawn
with seed 2011: 1,287 pairs. No questioned image is byte-identical to a
reference. Terms (TC11 disclaimer): research use only, cite Liwicki et al.,
ICDAR 2011, and never show the images in publications or hand-outs.
Shortcut check (`src/check_shortcut_sigcomp.py`): on the raw scans the ink
colour alone gives AUC 0.99–1.00; after binarize + crop, image statistics
still reach 0.71–0.82 (CEDAR: 0.59–0.65), mostly through stroke width
(query/reference stroke-width ratio alone: AUC 0.68).

**Class-collected sheets** (`src/prepare_class.py`): each sheet gives boxes
A, B (writer's genuine signatures) and C, D (two classmates' imitations) →
6 pairs per sheet (2 genuine, 4 forged). Evaluation-only, out-of-distribution
(phone scans, different pens, amateur forgers). Collected 2026-11-28: 26
writers, 156 pairs (§12.8).

**Dataset shortcut (found 2026-11-22).** In CEDAR, every genuine scan has a
light-gray background and every forgery a pure-white one (80% of forgery
pixels are near-white vs 0% of genuine pixels). A logistic regression on
global brightness statistics alone, trained on train writers, separates
genuine from forged images of the *test* writers with AUC 1.000
(`src/check_shortcut.py`). A fine-tuned model would learn "white background
→ forged" instead of comparing handwriting.

**Identical, shortcut-free inputs for every system** (`src/task.py`): each
image is binarized with an Otsu threshold (black ink on pure white), cropped
to the ink's bounding box plus a 10 px margin (removing the scan crop's size
and aspect), and downscaled (Lanczos, aspect preserved) to at most 448 × 448 =
200,704 pixels. After this, the same statistics classifier drops to AUC
0.59–0.65, which we report as a trivial "image statistics" floor. Qwen
models and the API models receive the same pixels.

**Augmentation (training only):** with 25% probability strokes are thickened
by one pixel, with 15% thinned; then a rotation of ±5° and a rescale of
0.9–1.1 with ±5% aspect jitter. Val and test images are never augmented.

## 3. Models

All Qwen models are vision-language models of the same shape: a ViT encodes
each image into patch embeddings, a small merger MLP maps each 2 × 2 group of
patches to one vector in the language model's residual stream, and those
"visual tokens" sit in the sequence next to the text tokens.

| Model | Params (ViT) | Residual stream d_model | Decoder layers | Layer types | Attn heads Q / KV (head dim) | MLP width | ViT depth × width | Pixels per visual token |
|---|---|---|---|---|---|---|---|---|
| Qwen2-VL-2B-Instruct | 2.21 B (0.67 B) | **1536** | 28 | 28 softmax attention | 12 / 2 (128) | 8,960 | 32 × 1280 | 28 × 28 |
| Qwen3.5-2B | 2.21 B (0.33 B) | **2048** | 24 | 18 linear-attention (DeltaNet) + 6 softmax | 8 / 2 (256) | 6,144 | 24 × 1024 | 32 × 32 |
| Qwen3.5-4B | 4.54 B (0.33 B) | **2560** | 32 | 24 linear-attention (DeltaNet) + 8 softmax | 16 / 4 (256) | 9,216 | 24 × 1024 | 32 × 32 |
| Qwen3.5-9B | 9.41 B (0.46 B) | **4096** | 32 | 24 linear-attention + 8 softmax | 16 / 4 (256) | 12,288 | 27 × 1152 | 32 × 32 |
| Qwen3.8-27B *(stretch)* | 27.36 B (0.46 B) | **5120** | 64 | 48 linear-attention + 16 softmax | 24 / 4 (256) | 17,408 | 27 × 1152 | 32 × 32 |

Why these: **Qwen2-VL-2B** connects to the progress report; **Qwen3.5-2B / 4B /
9B** are the newest small dense Qwen VLMs (Feb 2026) — one family at three
sizes, the main axis of the study — and fit easily in the DGX Spark's 128 GB
(the 2B is also where the hyperparameter sweep runs); **Qwen3.8-27B** (Aug 2026, same architecture family) is the
strongest dense Qwen that fits — zero-shot for sure, LoRA if time allows.
Qwen3.6 and Qwen3.8 only come at 27B and above (or as MoE), so Qwen3.5 is the
newest family with three small sizes. *Update 2026-11-23:* Qwen2-VL-2B is kept
as a zero-shot reference only; LoRA runs on the three Qwen3.5 sizes.

Qwen3.5+ is a *hybrid* architecture: 3 of every 4 layers use linear attention
(`linear_attn.*`), every 4th uses ordinary softmax attention (`self_attn.*`).
This matters for where LoRA goes (§4).

After binarizing and cropping, a typical CEDAR pair becomes ~150–300 visual
tokens (e.g. 102 + 72 on Qwen3.5 for the example in §5) plus ~95 text and
template tokens, i.e. roughly 250–400 tokens per example.

## 4. Fine-tuning recipe (LoRA)

**LoRA in one line.** For a frozen weight matrix W ∈ ℝ^(d_out × d_in), LoRA
learns W' = W + (α / r) · B A with A ∈ ℝ^(r × d_in), B ∈ ℝ^(d_out × r).
B starts at zero, so training starts exactly at the base model. Each adapted
matrix costs r · (d_in + d_out) trainable parameters.

| Hyperparameter | Value |
|---|---|
| Rank r | **32** (chosen by the 2B sweep, §8.1; was 16 before) |
| α | 64 (α = 2r, so the scale α / r = 2 at every rank) |
| LoRA dropout | 0.05 |
| Optimizer | AdamW, weight decay 0 |
| Learning rate | **1e-4** (chosen by the 2B sweep, §8.1), linear warmup 20 steps, cosine decay to 0 |
| Optimizer step | 8 pairs, each forward + backward one at a time (gradient accumulation), then one AdamW update = effective batch 8 |
| Length | 600 steps = 4,800 pairs (measured in steps, not epochs) |
| Pairs (`--pairs`) | `fresh` (default): 8 new random pairs per step from the 30 train writers, 4 genuine + 4 forged; 600 steps → ~4,400 distinct pairs. `fixed`: cycle through a 720-pair list |
| Augmentation (`--augment` / `--no-augment`) | on by default; training images only (§2) |
| Gradient clipping | global norm 1.0 |
| Precision | frozen base in bf16; LoRA A, B kept in fp32 (fp16 adapters diverged on the 2B run) |
| Step selection | every 50 steps the adapter is saved (`runs/<run>/step<N>/`) and scored on a fixed 25% of val (the first 60 pairs, all 10 val writers): AUC, EER, accuracy, val loss, answer mass. The best val AUC (`best.json`) is confirmed on the full val, then run once on test |
| Crash resume | adapter + optimizer state + step counter saved every 20 steps; pairs are a deterministic function of (seed, step) |
| Seed | 0 (LoRA init, pair sampling, augmentation) |
| Sweep (2B only) | learning rate {5e-5, 1e-4, 2e-4} × rank {8, 32}, done 2026-11-24 (§8.1); the winner (r 32, lr 1e-4) is reused for 4B and 9B |

**Which matrices are updated** (`--targets`, default `llm`):

- **Updated (via LoRA):** every linear layer of the *language model* — in each
  decoder layer, the attention projections (`q/k/v/o_proj` in softmax layers;
  `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` in
  linear-attention layers) and all three MLP matrices (`gate/up/down_proj`).
- **Frozen:** the vision encoder, the vision→language merger, token
  embeddings, the LM head, and all norms. The base weights W are never changed
  anywhere — only the low-rank A, B are trained.

The original 2B recipe adapted only `q/k/v/o_proj`. On Qwen3.5 that would touch
only the 8 softmax layers and leave 24 of 32 layers unadapted, so the default
is now all language-model linear layers. `attn` and `llm+vision` (adds LoRA to
the ViT's attention and MLP) remain as ablations.

Trainable parameters at r = 16 (counted on the instantiated models; at the
chosen r = 32 every count doubles, e.g. 33.6 M for Qwen3.5-2B, 64.9 M for 4B,
86.6 M for 9B):

| Model | `attn` (old recipe) | **`llm` (default)** | `llm+vision` |
|---|---|---|---|
| Qwen2-VL-2B | 4.36 M (112 matrices) | **18.46 M (196) — 0.84%** | 28.95 M (324) |
| Qwen3.5-2B | 1.47 M (24) | **16.82 M (186) — 0.76%** | 23.11 M (282) |
| Qwen3.5-4B | 3.15 M (32) | **32.46 M (248) — 0.72%** | 38.76 M (344) |
| Qwen3.5-9B | 3.93 M (32) | **43.28 M (248) — 0.46%** | 50.98 M (356) |
| Qwen3.8-27B | 10.49 M (64) | **116.73 M (496) — 0.43%** | 124.43 M (604) |

## 5. Prompt template and where the loss goes

Training uses *exactly* the evaluation prompt, rendered with each model's own
chat template, followed by the label word. Rendered for Qwen3.5 (Qwen2-VL is
the same except it adds a default `system` turn "You are a helpful assistant."
and has no `<think>` block):

```
<|im_start|>user
<|vision_start|><|image_pad|>×102<|vision_end|><|vision_start|><|image_pad|>×72<|vision_end|>You are assisting with mail-ballot signature verification. The first image is a known genuine reference signature from a voter. The second image is a questioned signature. Compare overall shape, letter forms, slant, proportions, and pen rhythm. Answer with exactly one word: 'genuine' if the questioned signature was written by the same person, or 'forged' if it was not.<|im_end|>
<|im_start|>assistant
<think>

</think>

forged
```

- Each `<|image_pad|>` is replaced inside the model by one visual token from
  the ViT. The empty `<think></think>` block is what Qwen3.5+ emits with
  thinking disabled (`enable_thinking=False`); without it the model would
  start reasoning instead of answering.
- **Loss mask:** every token up to and including `…</think>\n\n` — system/user
  text, all image tokens, the template markup — gets label −100 (ignored). The
  loss is the cross-entropy on the **answer tokens only**: `forg` + `ed` for
  "forged", `g` + `enuine` for "genuine" (that is how the Qwen tokenizer splits
  them). For the example above: 270 tokens, 268 masked, 2 supervised.
- **Exactly where:** `transformers` shifts labels by one inside the loss, so
  the two terms are the output at the last prompt token (`\n\n` after
  `</think>`, position 267) predicting `forg`, and the output at `forg`
  predicting `ed`. The second is nearly free, so the learning signal sits at
  the last prompt position -- the same position read at evaluation time.
- **Backpropagation:** the loss sits at 2 positions, but those positions
  attend (causally) to every earlier token, including all visual tokens. So the
  gradient flows back through every decoder layer and every position, and
  reaches the LoRA matrices in all layers — including how the language model
  processes the image tokens. It stops at the frozen merger/ViT (with the
  default `llm` targets), so the image *features* are fixed and what is learned
  is how to compare them.

## 6. Scoring and metrics

**Qwen scoring** (`vlm_common.score_pair`): one forward pass over the prompt,
then at the first answer position

  P(genuine) = σ( logsumexp(log p[`g`, `G`]) − logsumexp(log p[`forg`, `Forg`]) )

i.e. the model's own probability of starting "genuine"/"Genuine" vs
"forged"/"Forged", renormalized over the two. No text is generated or parsed.
We also log the *answer mass* (total probability on those four tokens); near 1
means the model is actually answering the question.

**Metrics** (`src/metrics.py`), on the 360 test pairs:

- accuracy, FRR, FAR at threshold 0.5;
- **AUC** (threshold-free ranking quality) and **EER** (the operating point
  where FAR = FRR — the standard number in signature verification);
- test metrics at the **val EER threshold**, i.e. a threshold picked without
  looking at test;
- planned: an *uncertain* band [t_lo, t_hi] chosen on val (e.g. to hold FAR
  and FRR under a target), reporting how many ballots are auto-decided vs.
  sent to a human.

## 7. Baselines

Every baseline is zero-shot, sees the same pairs and pixels, and is scored by
the same metric code.

| Baseline | How it runs | Score |
|---|---|---|
| Qwen2-VL-2B, Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B (no LoRA) | `src/evaluate.py` | token probability (§6) |
| **Claude Haiku 5.5** (`claude-haiku-5-5`) | `src/baseline_claude.py`: one headless `claude -p` call per pair on our Claude subscription; system prompt "You are a helpful assistant.", no tools, no settings/MCP, empty working directory; default effort (adaptive thinking) | verbal confidence |
| **GPT-6 family** — planned `gpt-6-luna` (cheapest tier, Haiku's peer) and `gpt-6.2-sol` (current mainstream); optionally `gpt-6.2-astra` (flagship) | `src/baseline_openai.py`: Responses API, strict JSON schema, `detail: high`, default reasoning effort | verbal confidence |

API models don't expose usable token probabilities (Claude never; GPT-6
reasoning models not for the answer), so they answer
`{"verdict": "genuine"|"forged", "confidence": 50–100}` and we set
P(genuine) = confidence/100 if the verdict is genuine, else 1 − confidence/100.
**Caveat for the write-up:** verbalized confidences are coarse (Haiku's cluster
at 55–72), so AUC/EER for API models rest on a few distinct score levels;
accuracy/FAR/FRR at their own verdict are the fairest head-to-head numbers.

Claude Code adds ~650 tokens of fixed context to each Claude call; Haiku used
~510 thinking tokens and ~4.3 s per pair on val.

## 8. Results so far

Binarized images, 30/10/15 split, 360 test pairs from 15 writers. Brackets are
writer-bootstrap 95% CIs. "0.5" is each model's own verdict; "val EER" is the
threshold chosen on val and applied unchanged to test. Regenerate with
`python src/results_table.py`.

| System | Threshold | Accuracy | FRR | FAR | AUC | EER |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0.5 | 0.703 [0.65, 0.76] | 0.078 [0.02, 0.15] | 0.517 [0.39, 0.64] | 0.806 [0.73, 0.87] | 0.261 [0.20, 0.34] |
| Claude Haiku 5.5 | val EER (0.60) | 0.717 [0.64, 0.79] | 0.156 [0.05, 0.29] | 0.411 [0.29, 0.53] | 0.806 [0.73, 0.87] | 0.261 [0.20, 0.34] |
| GPT-6 Luna | 0.5 | 0.586 [0.55, 0.64] | 0.011 [0.00, 0.03] | 0.817 [0.72, 0.89] | 0.793 [0.75, 0.84] | 0.275 [0.22, 0.32] |
| GPT-6 Luna | val EER (0.78) | 0.717 [0.68, 0.77] | 0.322 [0.22, 0.43] | 0.244 [0.15, 0.34] | 0.793 [0.75, 0.84] | 0.275 [0.22, 0.32] |
| Qwen3.5-9B zero-shot | 0.5 | 0.586 [0.54, 0.62] | 0.672 [0.52, 0.79] | 0.156 [0.04, 0.29] | 0.724 [0.66, 0.80] | 0.325 [0.26, 0.39] |
| Qwen3.5-9B zero-shot | val EER (0.38) | 0.675 [0.62, 0.73] | 0.361 [0.22, 0.52] | 0.289 [0.13, 0.45] | 0.724 [0.66, 0.80] | 0.325 [0.26, 0.39] |
| Qwen3.5-4B zero-shot | 0.5 | 0.503 [0.50, 0.51] | 0.000 [0.00, 0.00] | 0.994 [0.98, 1.00] | 0.686 [0.61, 0.78] | 0.358 [0.28, 0.43] |
| Qwen3.5-4B zero-shot | val EER (0.99) | 0.636 [0.56, 0.71] | 0.300 [0.16, 0.46] | 0.428 [0.26, 0.60] | 0.686 [0.61, 0.78] | 0.358 [0.28, 0.43] |
| Qwen3.5-2B zero-shot | 0.5 | 0.503 [0.50, 0.51] | 0.000 [0.00, 0.00] | 0.994 [0.98, 1.00] | 0.623 [0.56, 0.70] | 0.453 [0.36, 0.49] |
| Qwen3.5-2B zero-shot | val EER (0.85) | 0.561 [0.51, 0.61] | 0.411 [0.28, 0.54] | 0.467 [0.30, 0.64] | 0.623 [0.56, 0.70] | 0.453 [0.36, 0.49] |
| Qwen2-VL-2B zero-shot | 0.5 | 0.528 [0.51, 0.56] | 0.017 [0.00, 0.03] | 0.928 [0.87, 0.98] | 0.545 [0.49, 0.61] | 0.464 [0.42, 0.53] |
| Qwen2-VL-2B zero-shot | val EER (0.62) | 0.525 [0.47, 0.57] | 0.394 [0.25, 0.54] | 0.556 [0.38, 0.73] | 0.545 [0.49, 0.61] | 0.464 [0.42, 0.53] |
| Image statistics only (`check_shortcut.py`) | — | — | — | — | 0.59–0.65 | — |

- Both API models rank pairs about equally well (AUC ~0.80, EER ~26–28%,
  overlapping CIs) and both lean hard toward "genuine" at their own verdicts:
  Haiku calls 72% of test pairs genuine, Luna 90% (accepting 82% of skilled
  forgeries). Moving to the val threshold trades FAR for FRR; it does not
  improve ranking.
- Per pair: Haiku ~478 hidden thinking tokens, ~4.1 s; Luna ~354 reasoning
  tokens, ~461 input / ~376 output tokens, ~4.9 s. Stated confidences are
  coarse (29 and 50 distinct values over 360 pairs).
- **Zero-shot Qwen** (thinking off, one forward pass, P(genuine) from the two
  answer words): AUC rises with size, 0.55 (Qwen2-VL-2B) → 0.62 → 0.69 → 0.72
  (Qwen3.5-2B/4B/9B), all below the API models. Val and test AUCs agree within
  0.01. Calibration is poor: the 3.5-2B and 4B say "genuine" for 99.7% of test
  pairs (val-EER thresholds 0.85 and 0.99); the 9B says "genuine" for only 24%.
- Mean probability mass on the two answer words at the answer position:
  0.93 (Qwen2-VL-2B), 0.96 (3.5-2B), 0.67 (4B), 0.52 (9B) — the larger models
  often want to start with some other token. The two-word ratio still ranks
  pairs; SFT on the answer tokens should push this mass to ~1.
- Scoring cost on the Spark GPU: 0.4–0.8 s per pair (2B → 9B).
- **The bar for fine-tuned Qwen:** AUC above ~0.81 and EER below ~26%, ideally
  with clearly non-overlapping CIs.

Archived (raw scans, before the shortcut fix; `results/archive/`): Qwen2-VL-2B
zero-shot 55% accuracy (progress report, old pairs); Haiku 5.5 64.4% accuracy,
AUC 0.805.

### 8.1 LoRA sweep on Qwen3.5-2B (2026-11-24)

Six runs: learning rate {5e-5, 1e-4, 2e-4} × rank {8, 32}, α = 2r, 600 steps
of 8 fresh pairs, augmentation on, all language-model linear layers. Every 50
steps each run was scored on the same 60 val pairs (all 10 val writers); the
step-600 adapter of every run was then scored on the full 240-pair val. Test
was not touched. Logs: `results/sweep/`; figure: `python src/plot_sweep.py`.

![Learning curves of the 2B sweep](../figures/sweep_2b.png)

Full val (240 pairs, 10 writers), step-600 adapters; brackets are
writer-bootstrap 95% CIs; "val loss" is −log P(correct word):

| lr | rank | AUC | EER | Acc @0.5 | FRR | FAR | Val loss | Peak AUC on the 60-pair curve (step) |
|---|---|---|---|---|---|---|---|---|
| 5e-5 | 8 | 0.909 [0.88, 0.94] | 0.179 | 0.817 | 0.092 | 0.275 | — | 0.885 (400) |
| 5e-5 | 32 | 0.936 [0.90, 0.97] | 0.129 | 0.825 | 0.067 | 0.283 | — | 0.933 (400) |
| 1e-4 | 8 | 0.937 [0.89, 0.97] | 0.146 | 0.833 | 0.042 | 0.292 | 0.565 | 0.931 (600) |
| **1e-4** | **32** | **0.959 [0.92, 0.99]** | **0.092** | **0.875** | 0.042 | **0.208** | **0.496** | 0.961 (550) |
| 2e-4 | 8 | 0.955 [0.91, 0.98] | 0.117 | 0.838 | 0.058 | 0.267 | — | 0.944 (450) |
| 2e-4 | 32 | 0.965 [0.94, 0.98] | 0.121 | 0.846 | 0.008 | 0.300 | 0.604 | 0.957 (550) |
| *zero-shot* | — | 0.621 | 0.438 | 0.500 | 0.000 | 1.000 | — | 0.615 |

**Decision: rank 32, learning rate 1e-4.**

- **Rank 32 beats rank 8 at every learning rate**, on both the curves and the
  full val (AUC +0.027, +0.022, +0.010). A consistent direction across three
  learning rates is stronger evidence than any single gap.
- **5e-5 is too slow**: both of its runs end lowest and its curves flatten
  earliest.
- **1e-4 vs 2e-4 at rank 32 is a tie on ranking** (AUC 0.959 vs 0.965, heavily
  overlapping CIs). 1e-4 wins the tie-breakers: lower EER (0.092 vs 0.121),
  fewer forgeries accepted at 0.5 (21% vs 30%), lower val loss (0.50 vs 0.60)
  despite a *higher* training loss (2e-4 fits the train writers harder without
  generalizing better), and a smaller learning rate is the safer one to carry
  to the 4B and 9B models.
- All fine-tuned runs put 99.9% of the first answer token's probability on the
  two answer words (zero-shot 2B: 96%).

**Training loss vs. val loss.** Training loss keeps falling to the end (the
cosine schedule takes the learning rate to 0 at step 600, and the 30 training
writers give only ~1,440 images, each seen ~6–7 times), so it never plateaus.
Val AUC is flat to slightly rising over the last 100 steps, i.e. ranking has not
started to overfit. Confidence has: on the verdict token, val loss is 0.50 vs a
training loss of ~0.10 (2 × the logged two-token average), and 18 of 240 val
pairs are confidently wrong (P(correct) < 0.1). Val loss is therefore now logged
every 50 steps alongside AUC (`train_lora.validate`).

**Caveats.** The 60-pair curve points have roughly ±0.05 AUC of noise; the
full val includes those 60 pairs, and the winner was picked among six configs
on val, so its val numbers are slightly optimistic. Test is the honest number.

### 8.2 Scaling the recipe: 4B and 9B, and the checkpoint choice

Rank 32, lr 1e-4, 600 steps on Qwen3.5-4B (~2 h, ~11 s/step) and 9B (~3.7 h,
~21 s/step) on the Spark. Afterwards every saved 50-step checkpoint of
the 2B, 4B and 9B runs was scored on the full 240-pair val (36 checkpoints;
`results/<run>-step<N>_val*`).

![Loss, AUC and EER per checkpoint](../figures/losses.png)

- Training loss (verdict token) falls steadily to ~0.1 for all sizes.
- Full-val AUC rises and plateaus at ~0.96 for all three sizes by step 400–600;
  EER settles at 9–12%.
- Full-val loss is noisy (0.3–1.2). Its spikes (2B at steps 250 and 450, 4B at
  450) coincide with checkpoints that call 68–83% of val pairs genuine: a
  temporary tilt toward "genuine" that accepts a group of forgeries with high
  confidence, while AUC barely moves. There is no steady upward trend in val
  loss that would indicate memorization. The 4B ends somewhat overconfident
  (val loss 0.51 at 600 vs 0.30 at its best, step 250); the 9B less so
  (0.41 vs 0.35).

**Checkpoint choice: step 600 for every size** (decided before looking at
test). The lowest-val-loss checkpoints (step 250 for 4B and 9B) are single low
points in a noisy curve and sit in the high-learning-rate part of training;
AUC is on its plateau at 600; the cosine schedule makes steps 500–600 nearly
identical (4B AUC 0.964 / 0.963 / 0.963), so 600 is not a lucky draw; and a
fixed rule ("end of training") keeps the val numbers from being inflated by
the choice.

### 8.3 Test results (one evaluation, 2026-11-24)

360 test pairs from 15 held-out writers; identical pairs and binarized images
for every system. Brackets: writer-bootstrap 95% CIs. "@val-EER threshold"
applies the threshold that equalizes FRR and FAR on val.

| System | AUC [95% CI] | EER | Accuracy @0.5 | FRR @0.5 (valid rejected) | FAR @0.5 (forgery accepted) | Accuracy @val-EER threshold |
|---|---|---|---|---|---|---|
| **Qwen3.5-9B + LoRA** | **0.972 [0.95, 0.99]** | **9.4%** | **91.1%** [87, 95] | 10.0% | **7.8%** | **89.7%** |
| Qwen3.5-4B + LoRA | 0.949 [0.90, 0.98] | 12.2% | 87.5% [82, 93] | 2.8% | 22.2% | 87.2% |
| Qwen3.5-2B + LoRA | 0.914 [0.83, 0.98] | 14.7% | 86.9% [79, 94] | 8.3% | 17.8% | 82.2% |
| Claude Haiku 5.5 (zero-shot) | 0.806 [0.73, 0.87] | 26.1% | 70.3% [65, 76] | 7.8% | 51.7% | 71.7% |
| GPT-6 Luna (zero-shot) | 0.793 [0.75, 0.84] | 27.5% | 58.6% [55, 64] | 1.1% | 81.7% | 71.7% |
| Qwen3.5-9B zero-shot | 0.724 [0.66, 0.80] | 32.5% | 58.6% | 67.2% | 15.6% | 67.5% |
| Qwen3.5-4B zero-shot | 0.686 [0.61, 0.78] | 35.8% | 50.3% | 0.0% | 99.4% | 63.6% |
| Qwen3.5-2B zero-shot | 0.623 [0.56, 0.70] | 45.3% | 50.3% | 0.0% | 99.4% | 56.1% |
| Qwen2-VL-2B zero-shot | 0.545 [0.49, 0.61] | 46.4% | 52.8% | 1.7% | 92.8% | 52.5% |
| *Image statistics only* | *0.59–0.65* | | | | | |

Paired writer bootstrap on AUC (each replicate resamples writers once and
scores both systems on the same pairs; `src/paired_bootstrap.py`):

| Comparison (test AUC) | Difference [95% CI] |
|---|---|
| 9B LoRA − Claude Haiku 5.5 | +0.166 [+0.104, +0.229] |
| 4B LoRA − Claude Haiku 5.5 | +0.143 [+0.081, +0.202] |
| 2B LoRA − Claude Haiku 5.5 | +0.108 [+0.041, +0.181] |
| 9B LoRA − GPT-6 Luna | +0.179 [+0.134, +0.226] |
| 9B LoRA − 2B LoRA | +0.058 [+0.008, +0.114] |
| 4B LoRA − 2B LoRA | +0.034 [+0.006, +0.071] |
| 9B LoRA − 4B LoRA | +0.023 [−0.000, +0.054] |

- **Every fine-tuned Qwen beats both API models**, by 0.11–0.18 AUC and about
  half the EER, with 2–10× less compute per pair (0.4–0.9 s on a GB10
  vs ~4–5 s per API call).
- **Size matters again on test.** On val all three sizes looked the same
  (~0.96); on the 15 test writers the order is 2B 0.914 < 4B 0.949 < 9B 0.972,
  and 9B − 2B is significant. Val (10 writers) was too small or too easy to
  separate them.
- **Calibration.** The 9B is the only model whose 0.5 verdict is balanced
  (FRR 10%, FAR 8%). The 2B's val-EER threshold is 0.98 and transfers poorly
  (accuracy 86.9% at 0.5 but 82.2% at the val threshold) — the
  overconfidence seen in val loss.
- **Generalist vs specialist.** Our models trained on 30 other CEDAR writers;
  the API models are zero-shot. The comparison says a small specialist
  beats frontier generalists on in-distribution data, not that it reads
  handwriting better in general. The class signature set is the planned
  out-of-distribution check.

## 9. Run order on the DGX Spark

```
# zero-shot (val first, so test can use the val threshold)
for m in Qwen/Qwen2-VL-2B-Instruct Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B; do
  python src/evaluate.py --model $m --split val
  python src/evaluate.py --model $m --split test
done
# smoke test of training (minutes)
python src/train_lora.py --model Qwen/Qwen3.5-2B --steps 20 --eval-every 10 --val-limit 16 --out runs/smoke
# sweep on 2B (done 2026-11-24): lr {5e-5, 1e-4, 2e-4} x rank {8, 32}, alpha = 2 x rank, 600 steps;
# learning curve on a fixed 25% of val (first 60 pairs: all 10 val writers) every 50 steps
python src/train_lora.py --model Qwen/Qwen3.5-2B --lr 1e-4 --rank 8   # -> runs/qwen3.5-2b-lora-r8-lr0.0001/
python src/plot_sweep.py                                            # -> figures/sweep_2b.png
# chosen recipe = the defaults (r 32, lr 1e-4, 600 steps, val every 50 on 60 pairs)
python src/train_lora.py --model Qwen/Qwen3.5-4B                     # -> runs/qwen3.5-4b-lora-r32-lr0.0001/
# best step by val AUC is in runs/<run>/best.json; evaluate that adapter
python src/evaluate.py --model Qwen/Qwen3.5-2B --adapter runs/qwen3.5-2b-lora-r16-lr0.0001/step400 --split val
python src/evaluate.py --model Qwen/Qwen3.5-2B --adapter runs/qwen3.5-2b-lora-r16-lr0.0001/step400 --split test
# then the winning settings on Qwen3.5-4B and Qwen3.5-9B (Qwen2-VL-2B stays zero-shot only);
# Qwen3.8-27B zero-shot if time allows
```

## 10. Decided changes (2026-11-22)

- Binarize + crop for every system — **done** (`task.load_image`).
- Mild training augmentation, switchable with `--augment` / `--no-augment` — **done**.
- Writer split 35/5/15 → **30/10/15**, per-split random generators, distinct
  pairs within each writer — **done**.
- Training in **optimizer steps** with **fresh pairs each step**, val every
  50 steps, best step by val AUC — **done**.
- Learning-rate × rank sweep on the 2B model — **done** (2026-11-24): rank 32, lr 1e-4 (§8.1).
- Writer-level bootstrap confidence intervals for every reported number — **done**.
- Zero-shot Qwen3.5 **with thinking on** as an extra baseline (Claude reasons
  before answering; our Qwen scoring does not) — to do.
- GRPO with a short written comparison before the verdict: stretch goal after
  SFT results are in.

## 11. Open choices

- **MoE models:** now Inkling 2 Mini, a US model (§12).
- **Vision LoRA** (`--targets llm+vision`): whether adapting the ViT helps on
  fine stroke detail.
- **Dataset caveat.** Specialized CNN verifiers are reported to reach
  near-perfect accuracy on CEDAR, so high CEDAR numbers alone are weak
  evidence; the class-collected sheets (and ICDAR SigComp, if added) are the
  real generalization test.

## 12. Next: Inkling 2 Mini, a US open-weight model (plan, 2026-11-24)

**Why.** A tool for checking signatures in US elections is easier to trust if
it is built on a US model. **Inkling 2 Mini** (Thinking Machines Lab,
Apache 2.0) is an open-weight vision-language model that reasons before it
answers, so we can also study whether reasoning helps on this task.

| | Inkling 2 Mini |
|---|---|
| Parameters | 26.4 B total, 3.4 B active per token (mixture of experts) |
| Decoder | 24 layers; layers 6–17 run 3 times (a "loop"), so 48 layer passes per token |
| Experts | 128 per layer, top-8 chosen by a frozen router, no shared expert |
| Residual stream / attention | 2304; 24 query / 8 KV heads of dim 128; sliding-window + full attention |
| Vision | ViT 23 × 1024, 20 px patches, 2 × 2 merge (40 × 40 pixels per visual token) |
| Checkpoint | 19 GB (experts in NVFP4); transformers decodes it to bf16, **54 GB** in memory |

### 12.1 Step 0: feasibility (done, 2026-11-24)

- The weights load correctly (no missing or mismatched tensors; the experts
  decode from NVFP4 to bf16; the "unknown quantization" warning is harmless).
- **Reasoning cannot be turned off by the template alone.** Even with
  `reasoning_effort="none"`, the model opens a thinking block when left to
  itself. If we prefill the start of the answer, `<|message_model|><|content_text|>`,
  it answers in one word (the analogue of the empty `<think></think>` we
  give Qwen3.5).
- With that prefill, **answer mass is 1.000** on 16 val pairs. "genuine" is
  one token; "forged" is "for" + "ged", and P("ged" | "for") = 1.000, so the
  first token decides the verdict.
- 16-pair zero-shot AUC ≈ 0.70 (too few pairs to compare).
- **Cost:** 2.4 s per pair for one forward pass (Qwen3.5-9B: 0.8 s), peak
  54 GB. Training estimate ≈ 1 min per step, about 10 h per 600-step run. The
  slowness is mostly software overhead (the expert loop in transformers and a
  missing compiled `causal_conv1d` kernel), not the GPU itself.

### 12.2 Phase 1: zero-shot (done, 2026-11-24)

Scored one pair at a time with the one-word prompt and the answer slot
prefilled (answer mass 1.000 on every pair), 2.2 s per pair:

| Split | AUC [95% CI] | EER | Accuracy @0.5 | FRR | FAR |
|---|---|---|---|---|---|
| val (240) | 0.753 [0.65, 0.86] | 30.4% | 69.2% | 28.3% | 33.3% |
| test (360) | 0.702 [0.60, 0.81] | 33.9% | 65.0% | 22.2% | 47.8% |

For comparison on test: Qwen3.5-9B zero-shot 0.724, Claude Haiku 5.5 0.806,
GPT-6 Luna 0.793.

**Tried and dropped** (all decided on cost or val, never on test):

- **Thinking first.** Generation runs at 0.42 s per token. At reasoning
  effort "high" (the default) the first pair hit the 1,024-token cap without
  answering (7 min per pair). At "low", 8 val pairs: 340 thinking tokens on
  average, 146 s per pair, and every answer was exactly 0 or 1 (it called 7
  of 8 pairs forged). A full val + test run would take about 25 h, so there
  is no thinking evaluation.
- **Verdict, then an explanation** (`task.EXPLAIN_PROMPT`). Zero-shot, the
  model called every pair genuine (val AUC 0.62, test 0.54) and stopped right
  after the verdict word instead of explaining (8 val pairs,
  `src/explain.py`). Back to the one-word prompt. The files are kept under the tag
  `inkling-2-mini-explainprompt-zeroshot`.
- **Batching.** Left-padding changes Inkling's outputs: on 8 val pairs,
  batched and one-at-a-time scores differ by up to 0.41 (probably the short
  convolutions and other layers do not mask padding). It also barely helps:
  thinking at batch 8 is 1.7× faster per pair, and a training step takes
  37.7 s one pair at a time, 33.2 s two at a time (78 GB), and 37.5 s with 8
  at a time plus gradient checkpointing. Everything stays one pair at a time.
- **RL (GRPO).** Generating 8 thinking traces for one pair takes about 10–14
  min, so a 12-hour run covers about 50 training
  pairs in total. That is too little to expect an effect, so there is no RL.

### 12.3 Phase 2: SFT (supervised fine-tuning)

- **Adapters:** attention-only LoRA, rank 32, α 64, on q, k, v, o and the
  attention output gate in all 24 decoder layers (`--targets inkling-attn`):
  120 linear layers, 17.5 M trainable parameters (0.07%). Router, experts,
  vision encoder and embeddings stay frozen. With the router frozen, no
  load-balancing loss is needed.
- **Recipe:** the Qwen recipe (§4), unchanged apart from the targets: 600
  steps × 8 fresh pairs, one pair at a time, 20-step warmup then cosine,
  augmentation on, loss on the answer tokens only, one-word prompt with the
  answer slot prefilled.
- **Three runs, one after another:** lr 1e-4, then 2e-4, then 5e-5. Learning
  curves on the first 60 val pairs every 50 steps. Smoke test: about 38 s per
  step and 66 GB peak, so about 7 h per run.
- **Selection:** the final checkpoint of each run (same rule as for Qwen,
  fixed in advance) scored on all 240 val pairs; pick the learning rate by
  val AUC, EER as a tie-break. Sanzhar gives his verdict first, then Claude.
- **Test:** one evaluation of the chosen model.
- **Checkpoints:** saved every 20 steps, so a stopped run resumes from
  the last one.

**Result (2026-11-25).** Two runs finished (lr 1e-4, 2e-4); the lr 5e-5 run
was cancelled by Sanzhar because the first two were indistinguishable. Full
val at step 600: AUC 0.955 vs 0.960 (paired difference +0.004 [−0.016,
+0.020]), EER 12.1% vs 10.8%, NLL 0.403 vs 0.428, near-certain answers 79% vs
87%. Picked **lr 1e-4** (less overconfident, steadier val curve, same lr as
the Qwen runs). Test, once: AUC 0.979 [0.96, 0.99], EER 8.3%, accuracy 89.4%
at 0.5 (FRR 3.9%, FAR 17.2%), 91.9% at the val-EER threshold (0.895).
Paired AUC vs Qwen3.5-9B + LoRA: +0.007 [−0.013, +0.027]; vs Haiku: +0.173
[+0.106, +0.240]; vs Luna: +0.186 [+0.130, +0.238]. Adapters are not
included in this repository (67 MB each).

### 12.5 Cross-dataset: SigComp 2011 Dutch (done, 2026-11-25)

All eight systems, unchanged (CEDAR-trained adapters at step 600, the same
prompt and image preprocessing), on the 1,287 SigComp pairs (§2). Run one
model at a time.
Report: `src/sigcomp_report.py`.

| System | CEDAR test AUC | SigComp AUC [95% CI] | EER | Acc @0.5 | FRR | FAR | Acc @CEDAR-val thr |
|---|---|---|---|---|---|---|---|
| Inkling 2 Mini + LoRA | 0.979 | 0.905 [0.88, 0.93] | 17.4% | 78.2% | 4.5% | 39.4% | 81.8% (0.89) |
| Qwen3.5-9B + LoRA | 0.972 | 0.871 [0.84, 0.90] | 21.9% | 71.1% | 4.5% | 53.7% | 73.2% (0.82) |
| Qwen3.5-4B + LoRA | 0.949 | 0.870 [0.84, 0.90] | 21.9% | 68.1% | 1.7% | 62.4% | 76.5% (0.99) |
| Qwen3.5-2B + LoRA | 0.914 | 0.847 [0.81, 0.88] | 24.7% | 69.2% | 6.3% | 55.6% | 74.0% (0.98) |
| GPT-6 Luna | 0.793 | 0.763 [0.73, 0.80] | 31.1% | 58.6% | 1.5% | 81.9% | 65.7% (0.78) |
| Claude Haiku 5.5 | 0.806 | 0.734 [0.70, 0.77] | 32.9% | 68.5% | 20.8% | 42.3% | 67.0% (0.60) |
| Qwen3.5-9B zero-shot | 0.724 | 0.686 [0.65, 0.72] | 36.3% | 51.9% | 93.5% | 2.0% | 57.1% (0.38) |
| Inkling 2 Mini zero-shot | 0.702 | 0.630 [0.59, 0.67] | 41.2% | 60.7% | 57.9% | 20.5% | 61.2% (0.54) |

Paired writer bootstrap (2,000 replicates), AUC of Inkling + LoRA minus:
Qwen-9B + LoRA +0.035 [+0.012, +0.057]; 4B +0.036 [+0.013, +0.058]; 2B +0.059
[+0.035, +0.082]; Luna +0.142 [+0.111, +0.174]; Haiku +0.172 [+0.133,
+0.208]; Qwen-9B zero-shot +0.220 [+0.178, +0.258]; Inkling zero-shot +0.275
[+0.236, +0.312]. Qwen-9B + LoRA minus Qwen-9B zero-shot: +0.185 [+0.141,
+0.230]. Inkling zero-shot is behind both API models (−0.10 vs Haiku, −0.13
vs Luna).

Observations: every system loses 0.03–0.10 AUC against CEDAR; at 0.5 the
fine-tuned models accept 39–62% of forgeries while rejecting 2–6% of valid
signatures, and the CEDAR-val threshold raises their accuracy by 2–8
points; Qwen-9B zero-shot puts only 48% of its probability on the two answer
words. Stroke-width check: averaging AUC within five quantile bins of the
query/reference stroke-width ratio changes the fine-tuned models by 0.00 to
−0.01 and the zero-shot and API models by −0.03 to −0.05. The binning is
coarse (the outer bins still separate at AUC 0.67–0.69 on the cue), so this
bounds the reliance only loosely.

### 12.6 GRPO on Qwen3.5-2B, trained on SigComp (done, 2026-11-27)

**Why SigComp, why 2B.** After SFT the models get almost every CEDAR train
pair right, so GRPO groups would rarely disagree (no signal). On SigComp the
2B SFT model reaches AUC 0.85, so there is room. 2B is the cheapest model and
the weakest fine-tuned one.

**Split** (`src/split_sigcomp.py`, seed 26): the 54 SigComp writers become
30 train / 8 val / 16 test (test: 384 pairs, 192/192). Val and test are the
existing SigComp pairs of those writers, so every earlier system is re-scored
on them without rerunning. On the 16 test writers: Inkling + LoRA 0.898,
Qwen-4B 0.894, 9B 0.888, **2B (the starting point) 0.863**, Luna 0.761,
Haiku 0.759; image statistics 0.69–0.74. SigComp is no longer unseen for the
RL model; the class sheets remain the out-of-distribution test.

**Recipe** (`src/train_grpo.py`). From the 2B SFT adapter. Prompt
`REASON_PROMPT`: two or three sentences of comparison, then
"Answer: genuine|forged". Per step 8 fresh pairs from the 30 train writers
(augmented) × 8 sampled answers (temperature 1.0, no top-k/top-p, at most 128
tokens). Reward 1 if the verdict is correct and at least 8 words of comparison
precede it, else 0. Advantage = (reward − group mean)/(group std); groups
with equal rewards are skipped. Loss: −A · log p summed over answer tokens /
128 (Dr. GRPO normalizer) + 0.02 · KL (k3) to the frozen SFT adapter. One
update per batch (on-policy, so no clipping). LoRA lr 2e-5, 10-step warmup,
then constant; 240 steps. Scoring for AUC (`evaluate.py --reasoning`):
greedy comparison, then P(genuine) from the token after "Answer:".

**Smoke test (3 steps).** The SFT model writes real comparisons that end
in a verdict:
91–97% of answers end in a verdict, 44–55 tokens on average, 0–5% hit the
128 cap. Reward 0.50 → 0.78; 5–6 of 8 groups carry signal. 165 s per step
(92 s generating; `causal_conv1d` is not installed, so Qwen3.5's linear
attention uses the slow reference kernel), 30 GB peak.

**Chain** (one job at a time): GRPO 240 steps (val on 48 sigcomp_val
pairs every 30); continued-SFT control on the same 30 writers (240 steps × 8
pairs, lr 2e-5, cosine; `train_lora.py --pairs sigcomp --init-adapter`);
then final checkpoints (fixed in advance) on sigcomp_val and sigcomp_test:
GRPO (reasoning), SFT control (one word), and the 2B SFT start point in
reasoning mode (separates the effect of the format from the effect of RL);
last, GRPO on CEDAR test (forgetting check). The stroke-width check
(`src/sigcomp_report.py`) is repeated for the new models, since training on
SigComp can teach the stroke-width cue.

**Run.** Nov 26, no errors. GRPO 8 h 17 min
(≈ 124 s per step, ≈ 80 s of it generating, 31 GB peak); control 47 min;
reasoning-mode scoring ≈ 6.2 s per pair (one word: ≈ 0.8 s). Training
reward rose from ≈ 0.69 to 0.75–0.82; after step 30 no answer hit the 128
cap (early on up to 44% did, repeating after a stray `</think>`). The
number of groups with signal fell from ≈ 3.6 of 8 to 0.5–1.5 of 8 by the
end, and KL to the start adapter reached 0.1–0.4, so the run was close to
running out of signal. Val (188 pairs): GRPO 0.865, control 0.881, SFT
start 0.826 (reasoning format 0.816).

**Results, SigComp test (16 writers, 384 pairs).** Report:
`src/grpo_report.py`.

| System | AUC [95% CI] | EER | Acc @0.5 | FRR | FAR | Acc @SigComp-val thr (FRR / FAR) |
|---|---|---|---|---|---|---|
| 2B SFT start, one word | 0.863 [0.82, 0.90] | 22.9% | 71.1% | 3.6% | 54.2% | 74.7% (10.9% / 39.6%) |
| 2B SFT start, reasoning format | 0.857 [0.82, 0.90] | 22.1% | 72.7% | 8.3% | 46.4% | 75.0% (11.5% / 38.5%) |
| 2B continued SFT (control) | 0.900 [0.86, 0.93] | 19.3% | 79.9% | 9.9% | 30.2% | 80.2% (9.9% / 29.7%) |
| 2B GRPO | 0.893 [0.87, 0.92] | 19.3% | 79.7% | 14.6% | 26.0% | 78.6% (10.9% / 31.8%) |
| Inkling 2 Mini + LoRA (CEDAR only) | 0.898 [0.85, 0.94] | 17.7% | 77.9% | 6.2% | 38.0% | 82.6% (11.5% / 23.4%) |
| Qwen3.5-9B + LoRA (CEDAR only) | 0.888 [0.83, 0.94] | 19.8% | 72.7% | 3.1% | 51.6% | 79.2% |
| GPT-6 Luna | 0.761 | 32.8% | 59.9% | 0.5% | 79.7% | 69.3% |
| Claude Haiku 5.5 | 0.759 | 32.3% | 69.5% | 17.7% | 43.2% | 67.7% |

Paired writer bootstrap of AUC: GRPO − control −0.007 [−0.027, +0.018];
GRPO − SFT start (reasoning format) +0.036 [+0.017, +0.056]; GRPO − SFT start
(one word) +0.029 [+0.009, +0.049]; control − SFT start +0.036 [+0.001,
+0.067]; reasoning format − one word, at the start, −0.006 [−0.018, +0.004];
Inkling + LoRA − GRPO +0.005 [−0.030, +0.034]; Inkling + LoRA − control
−0.002 [−0.034, +0.027].

- **Stroke-width check** (cue alone: AUC 0.72 on the test writers). Averaged
  within five stroke-width bins, GRPO stays at 0.894 (correlation of its
  score with the cue +0.18); the control drops to 0.874 (+0.25); the SFT
  start, Inkling + LoRA and Qwen-9B + LoRA land at ≈ 0.87.
- **Written answers.** GRPO states a verdict in 384/384 answers, always the
  same as its score; stated accuracy 79.7%, 52 tokens on average. The SFT
  start in the reasoning format: 382/384, 72.5%, 48 tokens.
- **Scores are near 0 or 1.** GRPO's SigComp-val EER threshold is 0.01, and
  applying it lowers test accuracy slightly (79.7% → 78.6%).
- **CEDAR test (forgetting check).** AUC 0.916 [0.84, 0.97] vs 0.914 at the
  start (+0.002 [−0.012, +0.018]). At 0.5 GRPO rejects more and accepts less:
  FRR 21.7% vs 8.3%, FAR 10.6% vs 17.8%; accuracy 83.9% vs 86.9%.
- **Faithfulness is not checked yet.** On CEDAR test the comparisons read
  well but are generic, e.g. for skilled forgeries "the shapes are
  completely different", which is unlikely to be literally true. Whether
  the text describes what is in the images needs a human read.

**Decision (Sanzhar, 2026-11-27).** GRPO is worth it mainly for the
readable comparison a human reviewer can check. Run the same recipe on the
two strongest models, Inkling 2 Mini and Qwen3.5-9B (§12.7).

### 12.7 GRPO on Qwen3.5-9B; Inkling 2 Mini too slow (done, 2026-11-28)

**What.** The §12.6 recipe, unchanged where possible, starting from each
model's CEDAR SFT adapter (`runs/qwen3.5-9b-lora-r32-lr0.0001/step600`,
`runs/inkling-2-mini-lora-r32-lr0.0001-inkling-attn/step600`), trained on
the 30 SigComp train writers, KL to that adapter.

**Evaluation** (final checkpoint, fixed in advance, reasoning-mode scoring):
SigComp val (threshold), **SigComp test** (gain) and **CEDAR test** (must
not drop: the CEDAR-only models score 0.972 and 0.979 there). Compared with
the same model's SFT adapter by paired writer bootstrap on both test sets,
plus the stroke-width check.

**Changes needed.** Qwen3.5-9B runs as is. Inkling needs (1) a reasoning
prompt that prefills the model's text turn (thinking off, as in §12.1),
(2) the backward pass in micro-batches of one answer (66 GB peak in SFT;
batches of two already reached 78 GB), and (3) a check that the 8 samples
of one prompt can be generated as a batch: the prompts are identical, so
there is no left padding (the cause of the batching mismatch in §12.2).

**Cost, rough, to be measured by a 3-step smoke test of each model first.**
Qwen3.5-9B: ≈ 4–5 min per step, so 240 steps ≈ 18–20 h, plus ≈ 4 h of
scoring (932 pairs). Inkling: generation runs at ≈ 0.42 s per token, so
≈ 8–10 min per step; 240 steps would take ≈ 40 h, so the step count (or
pairs per step) is cut to fit about 20 h, plus ≈ 7 h of scoring. One job at a
time, as before.

**Optional, if time allows:** the continued-SFT control and the
reasoning-format SFT start for each model (for 2B they separated the effect
of the format and of the extra SigComp data from the effect of RL). A
human read of ≈ 30 CEDAR comparisons per model against the images (CEDAR
images can be shown; SigComp images cannot).

**Smoke tests (2026-11-27, 3 steps each, 8 val pairs at steps 0 and 3).**
Both models write a comparison that fits the 128-token cap, as 2B did.

| | Qwen3.5-9B (micro-batch 4) | Inkling 2 Mini (micro-batch 1) |
|---|---|---|
| Seconds per step (generating) | 293–335 (260–272) | 1,831–2,018 (1,617–1,698) |
| 240 steps would take | ≈ 21 h | ≈ 128 h |
| Peak memory | 48.6 GB | 70.1 GB |
| Mean answer length (sampled / greedy) | 58–64 / 62–64 tokens | 95–98 / 83–85 tokens |
| Answers cut off at 128 tokens | 0–1.6% | 1.6–3.1% |
| Answers ending in a verdict | 98–100% | 97–100% |
| Groups with signal (of 8) | 1–2 | 2–4 |
| Greedy scoring, s per pair | ≈ 21 | ≈ 40 |

Inkling's prefilled text turn works (it writes the comparison instead of
thinking), but sampling 8 answers at once runs at ≈ 1.6 s per token versus
0.42 s for one (the mixture-of-experts layers loop over experts in
transformers), so about 40 steps would fit in 20 h. Inkling's comparisons
sometimes spell out the name in the signature, so SigComp comparisons are
not quoted anywhere (the terms forbid showing the images).

**Decision (Sanzhar, 2026-11-27).** GRPO on Qwen3.5-9B only, full recipe
(240 steps, micro-batch 4, val every 60 steps to save ≈ 1 h); no
continued-SFT control, nothing more on Inkling. Then the final checkpoint on
SigComp val, SigComp test and CEDAR test.

**Run.** GRPO Nov 27–28 (19 h 18 min, ≈ 4.4 min per step,
48.6 GB peak, no errors); scoring about 6 h
(≈ 21 s per pair on SigComp, ≈ 23 s on CEDAR). Answers stayed at 51–69
tokens with essentially none cut off. The learning signal was thin from the
start: groups with signal fell from 1.6 of 8 (steps 1–20) to 0.5–0.9 of 8
after step 60, and 28 of the last 60 steps made no update. KL to the start
adapter 0.15–0.40.

Val on 48 sigcomp_val pairs (AUC / accuracy / FRR / FAR): step 0 0.829 /
70.8% / 22.7% / 34.6%; step 60 0.741 / 62.5% / 68.2% / 11.5%; step 120
0.840 / 79.2% / 18.2% / 23.1%; step 180 0.827 / 83.3% / 18.2% / 15.4%; step
240 0.795 / 79.2% / 27.3% / 15.4%. Full sigcomp_val (188 pairs), final
checkpoint: AUC 0.842 vs 0.871 for the 9B SFT start; accuracy 77.7% vs 73.4%.

**Results** (`python src/grpo_report.py --size 9b`), final checkpoint as
fixed in advance:

| | 9B SFT start (one word) | 9B GRPO | Paired AUC difference |
|---|---|---|---|
| SigComp test AUC [95% CI] | 0.888 [0.83, 0.94] | 0.878 [0.82, 0.93] | −0.010 [−0.028, +0.009] |
| SigComp test EER | 19.8% | 19.5% | |
| SigComp test acc @0.5 (FRR / FAR) | 72.7% (3.1% / 51.6%) | 80.7% (6.2% / 32.3%) | |
| SigComp test acc @SigComp-val thr | 79.2% | 80.7% | |
| Stroke-width-adjusted AUC (corr. with cue) | 0.873 (+0.15) | 0.867 (+0.22) | |
| CEDAR test AUC [95% CI] | 0.972 [0.95, 0.99] | 0.965 [0.94, 0.99] | −0.007 [−0.019, +0.004] |
| CEDAR test acc @0.5 (FRR / FAR) | 91.1% (10.0% / 7.8%) | 91.4% (11.1% / 6.1%) | |

Other SigComp-test comparisons: 9B GRPO − 2B GRPO −0.014 [−0.056, +0.021];
9B GRPO − 2B control −0.022 [−0.063, +0.019]; Inkling + LoRA − 9B GRPO
+0.020 [−0.015, +0.051].

- **Written answers.** A verdict in 384/384 (SigComp test) and 360/360
  (CEDAR test) answers, always the same as the score; stated accuracy on
  SigComp test 80.7%; 67 tokens on average (CEDAR 74).
- **Faithfulness, spot check.** Some comparisons name specific features
  (the shape of a capital letter, the baseline, an underline); others
  overstate how alike two genuine signatures are, and at least one is wrong while the verdict is right (on
  CEDAR it described a signature as Cyrillic). The comparisons also
  transcribe names, which should be blanked before quoting.

### 12.8 Class-collected sheets: final evaluation (done, 2026-11-28)

**Data.** One Adobe Scan PDF, 27 pages = 27 filled sheets. Two pages were
the same sheet scanned twice (identical strokes; ink overlap 0.2–0.5 vs
≈ 0.01 between different writers), so one was dropped: **26 writers, 156
pairs** (52 genuine: A↔B; 104 forged: A or B vs C or D). Images stay under
the gitignored `data/` (consent covers the Anthropic and OpenAI APIs; they
are not shown anywhere). One reference (W27 B) is partly washed
out by the scan app; kept, which can only make its two genuine pairs harder.

**Cropping fixes** (`src/prepare_class.py`), all made before any model saw
the data:
1. Box detection: a faintly printed border with gaps gives an open outline;
   if it spans most of the page width its bounding rectangle is used (8
   sheets failed before).
2. Students sign on the border line: the crop now keeps 1% inset instead of
   4.5% and erases the printed border as straight ink runs (a third of the
   box anywhere, a tenth of it near an edge), so ink touching the border
   survives.
3. `task.load_image` crops to the ink's bounding box, so stray specks
   stretched the model input to the whole box in 70 of 104 images. Removed:
   ink blobs < 20 px, flat slivers in the outer tenth, and marks < 80 px
   more than 60 px from any stroke (pen dots are 40+ px and sit next to
   strokes). After this, 0 of 104 boxes are stretched by specks.

**Shortcut check** (`python src/check_shortcut_sigcomp.py class`, writer
5-fold CV). Query-only statistics: AUC 0.52–0.63. Pair statistics: 0.64
(logistic), 0.79 (boosted trees, model input). **The pen:** each writer
wrote A and B back to back with their own pen, the imitations came from
other students' pens, so −|log stroke-width ratio| between query and
reference alone reaches **AUC 0.831** (median 0.08 for genuine pairs, 0.20
for forged; ink-amount ratio 0.70). Binarizing removes ink colour and
darkness but not width. On real ballots the reference and the ballot are
usually written with different pens, so this cue flatters any system that
uses it. Reported as a pen-adjusted AUC: pairs in five quantile bins of the
cue, AUC averaged within bins (the lowest bin holds only forged pairs and is
skipped).

**Plan fixed before scoring (Sanzhar's OK).** 11 systems: the three CEDAR
LoRAs (Qwen3.5-2B, 9B, Inkling 2 Mini), the 2B control, 2B and 9B GRPO
(reasoning-mode scoring), the three zero-shot bases, Claude Haiku 5.5 and
GPT-6 Luna. Thresholds: 0.5 (API: stated verdict) and the val EER threshold
of each system's last tuning data (CEDAR val; SigComp val for the control
and GRPO). Local models: one job at a time,
2 h in total (9B GRPO 63 min); APIs a few minutes each, no failed calls.

**Results** (`python src/class_report.py`):

| System | AUC [95% CI] | EER | Acc @own (FRR / FAR) | Val thr | Acc @val thr (FRR / FAR) | Pen-adj. AUC | corr(score, cue) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B zero-shot | 0.545 [0.48, 0.61] | 45.7% | 33.3% (0.0 / 100.0) | 0.852 | 54.5% (51.9 / 42.3) | 0.492 | +0.04 |
| Qwen3.5-9B zero-shot | 0.613 [0.54, 0.69] | 40.4% | 61.5% (84.6 / 15.4) | 0.378 | 62.8% (61.5 / 25.0) | 0.584 | +0.09 |
| Inkling 2 Mini zero-shot | 0.664 [0.59, 0.75] | 39.4% | 58.3% (38.5 / 43.3) | 0.539 | 58.3% (40.4 / 42.3) | 0.530 | +0.23 |
| Claude Haiku 5.5 | 0.661 [0.58, 0.74] | 34.6% | 64.7% (30.8 / 37.5) | 0.600 | 64.1% (48.1 / 29.8) | 0.660 | +0.15 |
| GPT-6 Luna | 0.735 [0.66, 0.81] | 33.2% | 45.5% (3.8 / 79.8) | 0.780 | 71.2% (50.0 / 18.3) | 0.680 | +0.25 |
| Qwen3.5-2B + LoRA | 0.762 [0.67, 0.85] | 26.9% | 59.0% (13.5 / 54.8) | 0.980 | 68.6% (28.8 / 32.7) | 0.758 | +0.22 |
| Qwen3.5-9B + LoRA | 0.815 [0.73, 0.88] | 26.4% | 71.8% (15.4 / 34.6) | 0.818 | 74.4% (19.2 / 28.8) | 0.791 | +0.28 |
| **Inkling 2 Mini + LoRA** | **0.898 [0.84, 0.95]** | **17.8%** | **76.3%** (7.7 / 31.7) | 0.895 | **80.8%** (11.5 / 23.1) | **0.850** | +0.36 |
| 2B continued SFT (control) | 0.777 [0.70, 0.85] | 27.9% | 64.1% (26.9 / 40.4) | 0.531 (SigComp) | 66.7% (26.9 / 36.5) | 0.739 | +0.28 |
| 2B GRPO | 0.760 [0.67, 0.85] | 32.2% | 69.2% (32.7 / 29.8) | 0.005 (SigComp) | 66.0% (28.8 / 36.5) | 0.736 | +0.30 |
| 9B GRPO | 0.808 [0.75, 0.86] | 26.9% | 73.7% (28.8 / 25.0) | 0.988 (SigComp) | 73.7% (30.8 / 24.0) | 0.800 | +0.22 |

Paired writer bootstrap (AUC a − b [95% CI]):

| Comparison | Difference |
|---|---|
| Inkling + LoRA − Qwen-9B + LoRA | +0.083 [+0.017, +0.165] |
| Inkling + LoRA − GPT-6 Luna | +0.163 [+0.089, +0.238] |
| Inkling + LoRA − Claude Haiku 5.5 | +0.237 [+0.151, +0.324] |
| Qwen-9B + LoRA − Claude Haiku 5.5 | +0.154 [+0.077, +0.233] |
| Qwen-9B + LoRA − Qwen-2B + LoRA | +0.053 [−0.008, +0.128] |
| Qwen-2B + LoRA − zero-shot | +0.218 [+0.127, +0.304] |
| Qwen-9B + LoRA − zero-shot | +0.202 [+0.116, +0.278] |
| Inkling + LoRA − zero-shot | +0.234 [+0.168, +0.288] |
| 9B GRPO − 9B LoRA | −0.007 [−0.040, +0.030] |
| 2B GRPO − 2B control | −0.017 [−0.054, +0.010] |
| 2B GRPO − 2B LoRA | −0.002 [−0.030, +0.029] |

- **Written answers.** Both GRPO models state a verdict in 156/156 answers,
  always the same as the score; stated accuracy 69.2% (2B) and 73.7% (9B);
  54 and 75 tokens on average. The comparisons transcribe classmates' names
  and are not to be quoted.
- **Thresholds transfer unevenly.** At their own rule several systems are
  lopsided on this data (GPT-6 Luna accepts 80% of imitations; 2B zero-shot
  accepts every pair), and the SigComp-val threshold of 2B GRPO is 0.005.
- **Pen.** Every system's score correlates positively with pen similarity
  (+0.04 to +0.36). Adjusting costs Inkling + LoRA 0.048 (it stays first),
  GPT-6 Luna 0.055 and Inkling zero-shot 0.134; fine-tuned models all stay
  above every zero-shot and API model; close systems swap (9B GRPO 0.800 vs
  9B LoRA 0.791).

### 12.9 Why GRPO: plain fine-tuning, asked to explain (done, 2026-11-30)

**Question.** GRPO does not change AUC (§12.6–12.8), and on SigComp the 2B
continued-SFT control (same 30 SigComp writers, one-word answers) does as
well. Does the control also write a comparison when asked, i.e. is RL needed
for the explanations at all?

**What ran.** The control's final checkpoint
(`runs/qwen3.5-2b-lora-r32-lr2e-05-from-qwen3.5-2b-sigcomppairs/step240`)
scored in the reasoning format (`evaluate.py --reasoning`, the GRPO prompt,
greedy, ≤ 128 tokens) on SigComp test and CEDAR test, plus its one-word score
on CEDAR test (never run before). Nov 30, one job at a time.

| 2B, same SigComp writers | AUC SigComp test | AUC CEDAR test | No comparison before the verdict (< 8 words) | Tokens |
|---|---|---|---|---|
| Control, one word | 0.900 [0.87, 0.93] | 0.926 [0.87, 0.97] | – | – |
| Control, asked to explain | 0.897 [0.86, 0.93] | 0.919 [0.86, 0.97] | 193/384 (50%) · 176/360 (49%) | 29 · 30 |
| GRPO | 0.893 [0.87, 0.92] | 0.916 [0.84, 0.97] | 0/384 · 0/360 | 52 · 54 |

Paired writer bootstrap: GRPO − control (asked to explain) −0.004 [−0.024,
+0.022] (SigComp), −0.003 [−0.024, +0.015] (CEDAR); control asked to explain −
control one word −0.003 [−0.013, +0.006] and −0.007 [−0.018, +0.001].

- **The control skips the comparison in about half its answers**, mostly on
  forgeries: SigComp 42% of genuine / 59% of forged pairs, CEDAR 26% / 72%.
  The skipped answers are just "Answer: forged" (or "genuine").
- When it does write one, it is shorter (≈ 30 tokens vs ≈ 53). Stated
  accuracy is the same (79.2% vs 79.7% SigComp; 84.2% vs 83.9% CEDAR).
- **Conclusion (Sanzhar, 2026-11-30).** This is why we use GRPO: it does not
  rank pairs better, but it is the only model that writes a comparison every
  time. Plain fine-tuning on the same data, asked to explain, stops at the
  answer in half the cases. Whether the comparisons are true to the images is
  still unchecked.

### 12.10 Missing cells for the website (done, 2026-12-02)

**What ran** (Dec 2, one job at a time;
same commands as §12.5 and §12.8): Qwen3.5-4B + LoRA and
Qwen3.5-4B zero-shot on the classmates (156 pairs); Qwen3.5-4B and 2B zero-shot on
SigComp (all 54 writers, 1,287 pairs). Reports: `src/class_report.py`,
`src/sigcomp_report.py` (both now list these systems).

| System | Classmates AUC [95% CI] | SigComp AUC [95% CI] |
|---|---|---|
| Qwen3.5-4B + LoRA | 0.825 [0.75, 0.89] | 0.870 [0.84, 0.90] (§12.5) |
| Qwen3.5-4B zero-shot | 0.604 [0.54, 0.67] | 0.633 [0.61, 0.66] |
| Qwen3.5-2B zero-shot | 0.545 [0.48, 0.61] (§12.8) | 0.616 [0.58, 0.65] |

Paired writer bootstrap: classmates, 4B LoRA − 4B zero-shot +0.221 [+0.148, +0.292],
− Haiku +0.164 [+0.088, +0.243], − Luna +0.090 [−0.000, +0.182]; SigComp, 4B LoRA −
4B zero-shot +0.236 [+0.192, +0.277], 2B LoRA − 2B zero-shot +0.231 [+0.190, +0.271].
On the classmates 4B + LoRA lands next to 9B + LoRA (0.815); pen-adjusted 0.815
(9B 0.791, Inkling 0.850). Zero-shot 4B puts 66–75% of its probability on the two
verdict words (CEDAR test: 67%), as before.

### 12.4 Schedule

| Dates (rough) | Phase |
|---|---|
| Nov 25 | Phase 2: two SFT runs (third cancelled), val scoring, selection, one test evaluation (done) |
| Nov 25 | Cross-dataset: ICDAR SigComp 2011 Dutch offline, all eight systems (done, §12.5) |
| Nov 26 | GRPO on Qwen3.5-2B (SigComp train writers), SFT control, evaluation (done, §12.6) |
| Nov 27–28 | GRPO on Qwen3.5-9B, evaluation on SigComp and CEDAR test (done, §12.7; Inkling too slow) |
| Nov 28 | Class-collected sheets, 11 systems (done, §12.8) |
| Nov 30 | Control asked to explain: why GRPO (done, §12.9) |
| Dec 2 | Missing cells for the website: 4B on classmates, 2B/4B zero-shot on SigComp (done, §12.10) |
| Nov 30 – Dec 3 | Analysis (calibration, errors), write-up figures |
| Dec 4–6 | Write-up |

Every phase starts only after Sanzhar's OK. Jobs run one at a time.
