"""LoRA fine-tuning of a VLM (Qwen, Inkling) for signature verification.

Training is measured in optimizer steps. One step = --grad-accum pairs (default
8), each run forward and backward one at a time, then one AdamW update.

Pairs (--pairs):
  fresh (default)  every step draws new random pairs from the train writers in
                   data/splits.json, half genuine and half forged. The 30 train
                   writers allow ~34k distinct (reference, query) pairs, so the
                   model almost never sees the same pair twice.
  fixed            cycle through the fixed list data/pairs_train.jsonl,
                   reshuffled on every pass (the original setup).
  sigcomp          fresh pairs from the 30 SigComp 2011 Dutch train writers
                   (data/sigcomp_splits.json): the continued-SFT control for
                   GRPO; use with --init-adapter and --val-split sigcomp_val.
Augmentation (--augment / --no-augment, default on): each image of a training
pair gets a random pen-width change, rotation and rescale (task.augment). Val
and test images are never augmented.

Each example is the exact evaluation prompt (two images + task text, in the
model's chat template) followed by the label word. All prompt tokens, image
tokens included, are masked (-100); the loss is cross-entropy on the answer
tokens only.

Every --eval-every steps the adapter is saved to <out>/step<N>/ and scored on
the first --val-limit val pairs (-> <out>/val_log.jsonl: AUC, EER, accuracy,
val loss `nll`, answer mass); the best step by val AUC is written to
<out>/best.json. Test is never touched here.

Defaults are the recipe chosen by the Qwen3.5-2B sweep (2026-11-24, see
figures/sweep_2b.png): rank 32, alpha 64, lr 1e-4, 600 steps.

Usage:
  python src/train_lora.py --model Qwen/Qwen3.5-2B --steps 20 --eval-every 10 --val-limit 16  # smoke
  python src/train_lora.py --model Qwen/Qwen3.5-4B
  python src/train_lora.py --model Qwen/Qwen3.5-2B --lr 2e-4 --rank 8         # sweep point
  python src/train_lora.py --model thinkingmachines/Inkling-2-Mini --targets inkling-attn
  python src/train_lora.py --model Qwen/Qwen3.5-2B --pairs sigcomp --val-split sigcomp_val \
      --init-adapter runs/qwen3.5-2b-lora-r32-lr0.0001/step600 --lr 2e-5 --steps 300
"""

import argparse
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm import tqdm

from metrics import summarize
from task import load_image, load_pairs, load_splits, sample_pair, sample_sigcomp_pair
from vlm_common import (DEFAULT_MODEL, ROOT, answer_token_ids, encode_images, load_model,
                        score_pair)

# Which linear layers get LoRA adapters. Names are matched against full module
# paths, so "language_model" keeps the vision tower frozen unless asked.
#   attn        attention projections only (the original 2B recipe); note that
#               on Qwen3.5+ only every 4th layer has softmax attention
#   llm         every linear layer of the language model: attention (softmax
#               and linear/DeltaNet) + MLP, i.e. every decoder layer is adapted
#   llm+vision  additionally the vision encoder's attention + MLP
#   inkling-attn  Inkling 2 Mini: the attention projections of all 24 decoder
#               layers (q, k, v, o and o's output gate; the Linear sits in a
#               .linear child). Experts, router and vision stay frozen; with
#               the router frozen no load-balancing loss is needed.
_LLM_ATTN = r"q_proj|k_proj|v_proj|o_proj"
_LLM_LINEAR_ATTN = r"in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|in_proj_qkvz|in_proj_ba|out_proj"
_LLM_MLP = r"gate_proj|up_proj|down_proj"
_VISION = r"qkv|proj|fc1|fc2|linear_fc1|linear_fc2|gate_proj|up_proj|down_proj"
TARGETS = {
    "attn": rf".*language_model.*\.({_LLM_ATTN})",
    "llm": rf".*language_model.*\.({_LLM_ATTN}|{_LLM_LINEAR_ATTN}|{_LLM_MLP})",
    "llm+vision": (rf".*language_model.*\.({_LLM_ATTN}|{_LLM_LINEAR_ATTN}|{_LLM_MLP})"
                   rf"|.*visual\.blocks.*\.({_VISION})"),
    "inkling-attn": (r".*language_model\.layers\.\d+\.self_attn\."
                     r"((q_proj|k_proj|v_proj|o_proj)\.linear|o_proj\.gate_proj)"),
}


class PairSource:
    """The pairs for optimizer step `step`, plus the random generator used to
    augment them. Deterministic in (seed, step), so a resumed run continues
    exactly where it stopped."""

    def __init__(self, mode: str, per_step: int, seed: int, limit: int = 0):
        self.mode, self.per_step, self.seed = mode, per_step, seed
        if mode == "fresh":
            self.manifest = json.loads((ROOT / "data" / "cedar_manifest.json").read_text())
            self.writers = load_splits()["train"]
            self.sample = sample_pair
        elif mode == "sigcomp":
            self.manifest = json.loads((ROOT / "data" / "sigcomp_manifest.json").read_text())
            self.writers = json.loads((ROOT / "data" / "sigcomp_splits.json").read_text())["train"]
            self.sample = sample_sigcomp_pair
        else:
            self.fixed = load_pairs("train", limit)
            self._orders = {}

    def _fixed_order(self, n_pass: int) -> list:
        if n_pass not in self._orders:
            order = list(self.fixed)
            random.Random(f"{self.seed}:pass{n_pass}").shuffle(order)
            self._orders = {n_pass: order}  # keep only the current pass
        return self._orders[n_pass]

    def step(self, step: int) -> tuple[list, random.Random]:
        rng = random.Random(f"{self.seed}:step{step}")
        if self.mode in ("fresh", "sigcomp"):
            labels = ["genuine", "forged"] * (self.per_step // 2)
            if self.per_step % 2:
                labels.append(rng.choice(["genuine", "forged"]))
            rng.shuffle(labels)
            pairs = []
            for label in labels:
                w = rng.choice(self.writers)
                pairs.append(self.sample(w, self.manifest[w], label, rng))
            return pairs, rng
        n = len(self.fixed)
        idx = [step * self.per_step + j for j in range(self.per_step)]
        return [self._fixed_order(g // n)[g % n] for g in idx], rng


def make_example(processor, pair: dict, device: str, rng: random.Random | None):
    # Load (and augment) each image once, so the full sequence and the
    # prompt-only sequence contain exactly the same image tokens.
    images = [load_image(pair["ref"], rng), load_image(pair["query"], rng)]
    inputs = encode_images(processor, images, answer=pair["label"]).to(device)
    prompt_len = encode_images(processor, images)["input_ids"].shape[1]
    labels = inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100  # loss only on the answer tokens
    return inputs, labels


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def validate(model, processor, device, val_pairs, token_ids) -> dict:
    model.eval()
    preds = []
    for p in tqdm(val_pairs, desc="val", leave=False):
        s = score_pair(model, processor, device, p["ref"], p["query"], token_ids)
        preds.append({**p, **s})
    model.train()
    out = summarize(preds)
    # Val loss on the verdict: -log P(correct word), with P renormalized over
    # the two answer words as in scoring. Training loss averages over both
    # answer tokens and the second one is nearly free, so compare this with
    # about 2x the logged training loss.
    p_correct = [p["p_genuine"] if p["label"] == "genuine" else 1 - p["p_genuine"]
                 for p in preds]
    out["nll"] = round(sum(-math.log(max(q, 1e-6)) for q in p_correct) / len(preds), 4)
    out["mean_answer_mass"] = round(sum(p["answer_mass"] for p in preds) / len(preds), 4)
    return out


def run_name(args) -> str:
    name = args.model.rstrip("/").split("/")[-1].lower().removesuffix("-instruct")
    name += f"-lora-r{args.rank}-lr{args.lr:g}"
    if args.targets != "llm":
        name += f"-{args.targets.replace('+', '-')}"
    if args.init_adapter:
        name += "-from-" + Path(args.init_adapter).resolve().parent.name.split("-lora")[0]
    if args.pairs != "fresh":
        name += f"-{args.pairs}pairs"
    if not args.augment:
        name += "-noaug"
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--steps", type=int, default=600, help="optimizer steps")
    ap.add_argument("--grad-accum", type=int, default=8, help="pairs per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20, help="warmup optimizer steps")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=None, help="default 2 * rank")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", choices=list(TARGETS), default="llm")
    ap.add_argument("--pairs", choices=["fresh", "fixed", "sigcomp"], default="fresh")
    ap.add_argument("--init-adapter", default=None,
                    help="continue training this LoRA adapter instead of a new one")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--limit", type=int, default=0, help="--pairs fixed: use the first N")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=20, help="crash-resume checkpoint")
    ap.add_argument("--val-limit", type=int, default=60,
                    help="first N val pairs (60 = all 10 val writers); 0 = all")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="trade compute for memory (27B+ models)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default runs/<auto run name>")
    args = ap.parse_args()

    out_dir = Path(args.out or ROOT / "runs" / run_name(args))
    out_dir.mkdir(parents=True, exist_ok=True)
    source = PairSource(args.pairs, args.grad_accum, args.seed, args.limit)
    val_pairs = load_pairs(args.val_split)
    if args.val_limit and args.val_split != "val":
        # files are ordered by writer: take evenly spaced pairs to cover them all
        val_pairs = val_pairs[::max(1, len(val_pairs) // args.val_limit)][:args.val_limit]
    elif args.val_limit:
        val_pairs = val_pairs[:args.val_limit]
    torch.manual_seed(args.seed)

    # Crash resume: the adapter, the optimizer state and the step counter are
    # saved together every --save-every steps.
    state_path = out_dir / "state.json"
    resume = state_path.exists() and (out_dir / "adapter_model.safetensors").exists()
    start_step = json.loads(state_path.read_text())["step"] if resume else 0
    if resume:
        print(f"resuming {out_dir} from step {start_step}")
    else:
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=1) + "\n")

    model, processor, device = load_model(args.model)
    token_ids = answer_token_ids(processor)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if resume:
        model = PeftModel.from_pretrained(model, str(out_dir), is_trainable=True)
    elif args.init_adapter:
        model = PeftModel.from_pretrained(model, str(ROOT / args.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha or 2 * args.rank,
            lora_dropout=args.dropout,
            target_modules=TARGETS[args.targets],
            task_type="CAUSAL_LM",
        ))
    model.print_trainable_parameters()
    n_wrapped = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))
    print(f"LoRA wraps {n_wrapped} linear layers (targets={args.targets}); "
          f"pairs={args.pairs} augment={args.augment} -> {out_dir}")
    model.train()

    # The base model runs in bf16 (fp16 on Apple), but the trainable LoRA
    # weights stay fp32: AdamW's eps (1e-8) underflows in fp16 and training
    # diverged that way on the 2B run. PEFT casts activations to the adapter
    # dtype inside the LoRA forward, so mixed dtypes are fine.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    if resume and (out_dir / "optimizer.pt").exists():
        optim.load_state_dict(torch.load(out_dir / "optimizer.pt", map_location=device))

    log_path = out_dir / "train_log.jsonl"
    recent = deque(maxlen=5 * args.grad_accum)  # divergence guard window
    running, n_running, t0 = 0.0, 0, time.time()

    for step in tqdm(range(start_step, args.steps), initial=start_step, total=args.steps,
                     desc="steps"):
        pairs, rng = source.step(step)
        for pair in pairs:
            inputs, labels = make_example(processor, pair, device,
                                          rng if args.augment else None)
            loss = model(**inputs, labels=labels).loss
            (loss / args.grad_accum).backward()
            running += loss.item()
            n_running += 1
            # If loss blows up, exit WITHOUT saving: the last checkpoint
            # (<= --save-every steps old) survives and a rerun resumes from it.
            recent.append(loss.item())
            if len(recent) == recent.maxlen and sum(recent) / len(recent) > 2.0:
                print(f"divergence detected (avg loss {sum(recent)/len(recent):.2f}); "
                      "exiting without saving", flush=True)
                sys.exit(3)

        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in optim.param_groups:
            g["lr"] = lr
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optim.step()
        optim.zero_grad()
        done = step + 1

        if done % 5 == 0:
            with log_path.open("a") as f:
                f.write(json.dumps({
                    "step": done, "lr": round(lr, 8),
                    "loss": round(running / n_running, 4),
                    "grad_norm": round(float(gnorm), 4),
                    "sec_per_step": round((time.time() - t0) / 5, 2),
                }) + "\n")
            running, n_running, t0 = 0.0, 0, time.time()
        if done % args.save_every == 0 or done == args.steps:
            model.save_pretrained(out_dir)
            torch.save(optim.state_dict(), out_dir / "optimizer.pt")
            state_path.write_text(json.dumps({"step": done}))
        if done % args.eval_every == 0 or done == args.steps:
            model.save_pretrained(out_dir / f"step{done}")
            val = validate(model, processor, device, val_pairs, token_ids)
            with (out_dir / "val_log.jsonl").open("a") as f:
                f.write(json.dumps({"step": done, **val}) + "\n")
            print(f"step {done}: val acc={val['accuracy']} auc={val.get('auc')} "
                  f"eer={val.get('eer')}", flush=True)

    vals = [json.loads(line) for line in (out_dir / "val_log.jsonl").read_text().splitlines()]
    best = max(vals, key=lambda v: (v.get("auc") or 0, -v["step"]))
    (out_dir / "best.json").write_text(json.dumps(best, indent=1) + "\n")
    print(f"best val AUC {best.get('auc')} at step {best['step']} -> {out_dir}/step{best['step']}")


if __name__ == "__main__":
    main()
