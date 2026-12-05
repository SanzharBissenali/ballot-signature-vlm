"""Evaluate a VLM on signature pairs: zero-shot, or fine-tuned with --adapter.

Each pair gets a continuous score P(genuine) (see vlm_common.score_pair). The
summary reports accuracy/FRR/FAR at threshold 0.5, AUC, and EER. When the same
tag has already been run on val, test metrics are also reported at the val EER
threshold -- a threshold chosen without looking at test.

Usage:
  python src/evaluate.py --model Qwen/Qwen3.5-4B --split val
  python src/evaluate.py --model Qwen/Qwen3.5-4B --split test
  python src/evaluate.py --model Qwen/Qwen3.5-4B --adapter runs/qwen3.5-4b --split test
  python src/evaluate.py --model thinkingmachines/Inkling-2-Mini --split val --thinking high

--thinking EFFORT (Inkling only) lets the model write a thinking block first
(greedy, at most --max-think tokens) and scores the answer that follows it;
the tag gets a "-thinking-<effort>" suffix.

--reasoning (Qwen, Inkling) uses REASON_PROMPT: a short greedy comparison (at most
--max-new tokens), then P(genuine) from the token after "Answer:"
(vlm_common.score_pair_reasoning); the tag gets a "-reasoning" suffix unless
the adapter is a GRPO run, which is always scored this way.
"""

import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from results import load_resumable, preds_path, report
from task import load_pairs
from vlm_common import (DEFAULT_MODEL, answer_token_ids, load_model, score_pair,
                        score_pair_reasoning, score_pair_thinking, verdict_token_ids)


def default_tag(model_id: str, adapter: str | None) -> str:
    """qwen3.5-4b-zeroshot, or for an adapter runs/<run>/step<N> the tag
    <run>-step<N> (e.g. qwen3.5-4b-lora-r16-lr0.0001-step400), so different
    runs and steps never share a resumable predictions file."""
    if not adapter:
        name = model_id.rstrip("/").split("/")[-1].lower().removesuffix("-instruct")
        return f"{name}-zeroshot"
    p = Path(adapter).resolve()
    return f"{p.parent.name}-{p.name}" if p.name.startswith("step") else p.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = all pairs")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default=None, help="name for the results files")
    ap.add_argument("--thinking", default=None, metavar="EFFORT",
                    help="Inkling: think first at this reasoning effort (none..max)")
    ap.add_argument("--max-think", type=int, default=1024)
    ap.add_argument("--reasoning", action="store_true",
                    help="Qwen: short comparison first, then 'Answer: <verdict>'")
    ap.add_argument("--max-new", type=int, default=128, help="--reasoning: token cap")
    args = ap.parse_args()
    if args.adapter and "grpo" in Path(args.adapter).resolve().parent.name:
        args.reasoning = True

    tag = args.tag or default_tag(args.model, args.adapter)
    if args.thinking and not args.tag:
        tag += f"-thinking-{args.thinking}"
    if args.reasoning and not args.tag and "grpo" not in tag:
        tag += "-reasoning"
    pairs = load_pairs(args.split, args.limit)

    # Predictions are appended one line at a time so a crashed run resumes.
    path = preds_path(tag, args.split)
    preds = load_resumable(path, pairs)
    todo = pairs[len(preds):]

    model, processor, device = load_model(args.model, args.adapter)
    token_ids = verdict_token_ids(processor) if args.reasoning else answer_token_ids(processor)
    print(f"tag={tag} model={args.model} adapter={args.adapter} device={device} "
          f"pairs={len(pairs)} done={len(preds)}")

    t0 = time.time()
    with path.open("a") as f:
        for p in tqdm(todo):
            if args.reasoning:
                s = score_pair_reasoning(model, processor, device, p["ref"], p["query"],
                                         token_ids, args.max_new)
            elif args.thinking:
                s = score_pair_thinking(model, processor, device, p["ref"], p["query"],
                                        token_ids, args.thinking, args.max_think)
            else:
                s = score_pair(model, processor, device, p["ref"], p["query"], token_ids)
            preds.append({**p, **s, "pred": "genuine" if s["p_genuine"] >= 0.5 else "forged"})
            f.write(json.dumps(preds[-1]) + "\n")
            f.flush()

    extra = {}
    if args.thinking:
        extra = {"thinking_effort": args.thinking, "max_think": args.max_think,
                 "mean_think_tokens": round(sum(p["think_tokens"] for p in preds) / len(preds), 1),
                 "share_answer_opened": round(sum(p["answer_opened"] for p in preds) / len(preds), 4)}
    if args.reasoning:
        extra = {"reasoning": True, "max_new": args.max_new,
                 "mean_completion_tokens": round(sum(p["completion_tokens"] for p in preds) / len(preds), 1),
                 "share_answered": round(sum(p["answered"] for p in preds) / len(preds), 4)}
    report(preds, tag, args.split, {
        "model": args.model,
        "adapter": args.adapter,
        **extra,
        "mean_answer_mass": round(sum(p["answer_mass"] for p in preds) / len(preds), 4),
        "seconds_per_pair": round((time.time() - t0) / max(len(todo), 1), 3),
    })


if __name__ == "__main__":
    main()
