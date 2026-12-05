"""GRPO (group relative policy optimization) for a Qwen VLM or Inkling 2 Mini on
SigComp 2011 Dutch.

Each optimizer step takes --pairs-per-step fresh pairs (half genuine, half
forged) from the 30 SigComp train writers (src/split_sigcomp.py), images
augmented as in SFT. For each pair the model samples --group answers to
REASON_PROMPT (a short comparison, then "Answer: genuine|forged"; at most
--max-new tokens, temperature --temperature, no top-k/top-p, so samples come
from the policy itself).

Reward per answer: 1 if the stated verdict is correct and at least
--min-words words of comparison come before it, else 0 (wrong, no verdict,
cut off by the token cap, or no comparison).
Advantage: (reward - group mean) / (group std + 1e-4). Groups where all
answers got the same reward carry no signal and are skipped.

Loss per pair, over the answers with nonzero advantage:
  sum over answer tokens of [ -A * log p(token) + beta * KL_token ] / max_new,
averaged over the group (the constant max_new normalizer avoids a length
bias; Dr. GRPO). KL_token is the k3 estimator against the reference policy,
the adapter we started from (--init-adapter, kept frozen as a second
adapter; with no init adapter, the base model). One update per batch of
samples (on-policy), so the PPO ratio is 1 and clipping never acts; it is
left out. LoRA dropout is off (model in eval mode throughout), so sampling
and training see the same policy.

Every --eval-every steps (and before step 1) the adapter is saved to
<out>/step<N>/ and scored greedily on --val-limit evenly spaced sigcomp_val
pairs (vlm_common.score_pair_reasoning) -> <out>/val_log.jsonl. Per-step
statistics -> <out>/train_log.jsonl; sample answers -> <out>/samples.jsonl.
Crash resume as in train_lora.py (adapter + optimizer + step, every
--save-every steps; sampling is seeded by step).

Usage:
  python src/train_grpo.py --steps 3 --eval-every 3 --val-limit 8      # smoke test
  python src/train_grpo.py                                             # the run
  python src/train_grpo.py --model Qwen/Qwen3.5-9B \
      --init-adapter runs/qwen3.5-9b-lora-r32-lr0.0001/step600
  python src/train_grpo.py --model thinkingmachines/Inkling-2-Mini --micro-batch 1 \
      --init-adapter runs/inkling-2-mini-lora-r32-lr0.0001-inkling-attn/step600
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm import tqdm

from metrics import summarize
from task import load_image, load_pairs, sample_sigcomp_pair
from train_lora import TARGETS
from vlm_common import (ROOT, load_model, parse_verdict, reasoning_prompt_text,
                        score_pair_reasoning, verdict_token_ids)


def step_pairs(manifest: dict, writers: list, n: int, seed: int, step: int):
    rng = random.Random(f"{seed}:step{step}")
    labels = ["genuine", "forged"] * (n // 2) + ([rng.choice(["genuine", "forged"])] if n % 2 else [])
    rng.shuffle(labels)
    pairs = []
    for label in labels:
        w = rng.choice(writers)
        pairs.append(sample_sigcomp_pair(w, manifest[w], label, rng))
    return pairs, rng


def eos_ids(model, tok) -> set:
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, list) else [ids])
    return {i for i in ids | {tok.eos_token_id} if i is not None}


def completion_mask(comp: torch.Tensor, eos: set) -> torch.Tensor:
    """1 for answer tokens up to and including the first end-of-turn token."""
    is_eos = torch.zeros_like(comp, dtype=torch.bool)
    for e in eos:
        is_eos |= comp == e
    after = torch.cumsum(is_eos.int(), dim=1) - is_eos.int()  # eos tokens seen before
    return (after == 0).int()


def token_logprobs(model, inputs, seqs, n_prompt: int, mask: torch.Tensor) -> torch.Tensor:
    """log p(answer token | prefix) for each answer token, shape (rows, L)."""
    rows, L = seqs.shape[0], seqs.shape[1] - n_prompt
    assert inputs["input_ids"].shape == (rows, n_prompt), "inputs must be the prompt of these rows"
    attn = torch.cat([inputs["attention_mask"], mask.to(seqs.device)], dim=1)
    extra = {}
    for k, v in inputs.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if torch.is_tensor(v) and v.dim() >= 2 and tuple(v.shape[:2]) == (rows, n_prompt):
            # per-token prompt tensors (e.g. multimodal token types): answer tokens are text = 0
            v = torch.cat([v, v.new_zeros((rows, L, *v.shape[2:]))], dim=1)
        extra[k] = v
    out = model(input_ids=seqs, attention_mask=attn, logits_to_keep=L + 1, **extra)
    logits = out.logits[:, -(L + 1):-1].float()
    return torch.gather(logits.log_softmax(-1), 2, seqs[:, n_prompt:, None]).squeeze(2)


@torch.no_grad()
def validate(model, processor, device, pairs, verdict_ids, max_new) -> dict:
    preds = []
    for p in tqdm(pairs, desc="val", leave=False):
        preds.append({**p, **score_pair_reasoning(model, processor, device, p["ref"], p["query"],
                                                  verdict_ids, max_new)})
    out = summarize(preds)
    n = len(preds)
    out["mean_answer_mass"] = round(sum(p["answer_mass"] for p in preds) / n, 4)
    out["share_answered"] = round(sum(p["answered"] for p in preds) / n, 4)
    out["mean_completion_tokens"] = round(sum(p["completion_tokens"] for p in preds) / n, 1)
    stated = [p for p in preds if p["stated_verdict"]]
    out["stated_accuracy"] = round(sum(p["stated_verdict"] == p["label"] for p in stated) / max(len(stated), 1), 4)
    out["example"] = preds[0]["completion"][:600]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-adapter", default="runs/qwen3.5-2b-lora-r32-lr0.0001/step600",
                    help="start from this LoRA adapter (also the KL reference); '' = new LoRA")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--pairs-per-step", type=int, default=8)
    ap.add_argument("--group", type=int, default=8, help="sampled answers per pair")
    ap.add_argument("--max-new", type=int, default=128, help="token cap per answer")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-words", type=int, default=8, help="comparison length for reward")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.02, help="KL coefficient (0 = none)")
    ap.add_argument("--rank", type=int, default=32, help="new LoRA only")
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--val-limit", type=int, default=48, help="evenly spaced sigcomp_val pairs")
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="answers per backward pass (0 = all kept answers of a pair at once)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    name = args.model.rstrip("/").split("/")[-1].lower() + f"-grpo-lr{args.lr:g}-g{args.group}-t{args.max_new}"
    if args.beta != 0.02:
        name += f"-beta{args.beta:g}"
    if not args.init_adapter:
        name += "-fromzeroshot"
    out_dir = Path(args.out or ROOT / "runs" / name)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data" / "sigcomp_manifest.json").read_text())
    writers = json.loads((ROOT / "data" / "sigcomp_splits.json").read_text())["train"]
    val_all = load_pairs("sigcomp_val")
    val_pairs = val_all[::max(1, len(val_all) // args.val_limit)][:args.val_limit]

    state_path = out_dir / "state.json"
    resume = state_path.exists() and (out_dir / "adapter_model.safetensors").exists()
    start = json.loads(state_path.read_text())["step"] if resume else 0
    if resume:
        print(f"resuming {out_dir} from step {start}")
    else:
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=1) + "\n")

    model, processor, device = load_model(args.model)
    tok = processor.tokenizer
    verdict_ids = verdict_token_ids(processor)
    print("verdict token ids:", {k: [tok.decode([i]) for i in v] for k, v in verdict_ids.items()})
    if resume or args.init_adapter:
        src = str(out_dir) if resume else str(ROOT / args.init_adapter)
        model = PeftModel.from_pretrained(model, src, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                                 target_modules=TARGETS["llm"], task_type="CAUSAL_LM"))
    has_ref = args.beta > 0 and bool(args.init_adapter)
    if has_ref:
        model.load_adapter(str(ROOT / args.init_adapter), adapter_name="ref", is_trainable=False)
        model.set_adapter("default")
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 LoRA weights, as in train_lora.py
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable tensors {len(trainable)}, params {sum(p.numel() for p in trainable):,}; "
          f"KL reference: {'init adapter' if has_ref else 'base model' if args.beta > 0 else 'none'}")
    model.eval()  # no LoRA dropout: sampling and training use the same policy
    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    if resume and (out_dir / "optimizer.pt").exists():
        optim.load_state_dict(torch.load(out_dir / "optimizer.pt", map_location=device))

    def ref_logprobs(inputs, seqs, n_prompt, mask):
        with torch.no_grad():
            if has_ref:
                model.set_adapter("ref")
                try:
                    return token_logprobs(model, inputs, seqs, n_prompt, mask)
                finally:
                    model.set_adapter("default")
                    for p in trainable:  # set_adapter toggles requires_grad
                        p.requires_grad_(True)
            with model.disable_adapter():
                return token_logprobs(model, inputs, seqs, n_prompt, mask)

    def save(path):
        model.save_pretrained(path, selected_adapters=["default"])

    def run_val(step):
        save(out_dir / f"step{step}")
        v = validate(model, processor, device, val_pairs, verdict_ids, args.max_new)
        with (out_dir / "val_log.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, **v}) + "\n")
        print(f"step {step}: val auc={v.get('auc')} acc={v['accuracy']} answered={v['share_answered']} "
              f"tokens={v['mean_completion_tokens']}\n  e.g. {v['example'][:300]!r}", flush=True)

    if not resume:
        run_val(0)

    text = reasoning_prompt_text(processor)
    eos = eos_ids(model, tok)
    for step in tqdm(range(start, args.steps), initial=start, total=args.steps, desc="steps"):
        t0 = time.time()
        pairs, rng = step_pairs(manifest, writers, args.pairs_per_step, args.seed, step)
        stats = {"reward": [], "reasoned_correct": [], "answered": [], "length": [], "capped": [],
                 "kl": [], "spread_groups": 0, "gen_sec": 0.0}
        for i, pair in enumerate(pairs):
            images = [load_image(pair["ref"], rng if args.augment else None),
                      load_image(pair["query"], rng if args.augment else None)]
            inputs = processor(text=[text] * args.group, images=[images] * args.group,
                               return_tensors="pt").to(device)
            n_prompt = inputs["input_ids"].shape[1]
            torch.manual_seed(args.seed * 1_000_003 + step * 1009 + i)
            tg = time.time()
            with torch.no_grad():
                seqs = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=True,
                                      temperature=args.temperature, top_k=0, top_p=1.0,
                                      repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
            stats["gen_sec"] += time.time() - tg
            comp = seqs[:, n_prompt:]
            mask = completion_mask(comp, eos)
            texts = tok.batch_decode(comp, skip_special_tokens=True)
            rewards = []
            for t, n_tok, m in zip(texts, mask.sum(1).tolist(), mask.tolist()):
                v = parse_verdict(t, args.min_words)
                r = float(v["verdict"] == pair["label"] and v["reasoned"])
                rewards.append(r)
                stats["answered"].append(v["verdict"] is not None)
                stats["length"].append(n_tok)
                stats["capped"].append(n_tok == args.max_new and all(m))
            stats["reward"] += rewards
            if i == 0 and step % 5 == 0:
                with (out_dir / "samples.jsonl").open("a") as f:
                    f.write(json.dumps({"step": step, **pair, "rewards": rewards, "answers": texts}) + "\n")
            r = torch.tensor(rewards, device=device)
            if r.std() == 0:
                continue  # every answer equally good or bad: no signal
            stats["spread_groups"] += 1
            adv = (r - r.mean()) / (r.std() + 1e-4)
            keep = adv.abs() > 0
            seqs, mask, adv = seqs[keep], mask[keep].to(device), adv[keep]
            # backward in chunks of --micro-batch answers (same loss, less memory)
            mb = args.micro_batch or len(seqs)
            for j in range(0, len(seqs), mb):
                s_, m_, a_ = seqs[j:j + mb], mask[j:j + mb], adv[j:j + mb]
                # image features must match the number of rows: re-encode the prompt for these rows
                sub = processor(text=[text] * len(s_), images=[images] * len(s_),
                                return_tensors="pt").to(device)
                logp = token_logprobs(model, sub, s_, n_prompt, m_)
                per_tok = -a_[:, None] * logp
                if args.beta > 0:
                    d = ref_logprobs(sub, s_, n_prompt, m_) - logp
                    kl = torch.exp(d) - d - 1
                    per_tok = per_tok + args.beta * kl
                    stats["kl"].append(((kl * m_).sum() / m_.sum()).item())
                loss = (per_tok * m_).sum() / (args.max_new * args.group * len(pairs))
                loss.backward()

        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in optim.param_groups:
            g["lr"] = lr
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if stats["spread_groups"]:
            optim.step()
        optim.zero_grad()
        done = step + 1
        n = len(stats["reward"])
        with (out_dir / "train_log.jsonl").open("a") as f:
            f.write(json.dumps({
                "step": done, "lr": round(lr, 9),
                "reward": round(sum(stats["reward"]) / n, 4),
                "share_answered": round(sum(stats["answered"]) / n, 4),
                "share_capped": round(sum(stats["capped"]) / n, 4),
                "mean_tokens": round(sum(stats["length"]) / n, 1),
                "spread_groups": stats["spread_groups"],
                "kl": round(sum(stats["kl"]) / len(stats["kl"]), 5) if stats["kl"] else None,
                "grad_norm": round(float(gnorm), 4),
                "gen_sec": round(stats["gen_sec"], 1), "sec": round(time.time() - t0, 1),
                "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if device == "cuda" else None,
            }) + "\n")
        if done % args.save_every == 0 or done == args.steps:
            save(out_dir)
            torch.save(optim.state_dict(), out_dir / "optimizer.pt")
            state_path.write_text(json.dumps({"step": done}))
        if done % args.eval_every == 0 or done == args.steps:
            run_val(done)


if __name__ == "__main__":
    main()
