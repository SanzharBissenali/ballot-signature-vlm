"""Generate the explanation that follows a verdict (Inkling).

Note (2026-11-24): with the prompt as the only instruction, Inkling stops right
after the verdict word; a follow-up "explain" turn is the next thing to try.

The verdict word is placed in the answer slot and the model continues with its
explanation (greedy). --verdict own uses the model's own first-token verdict;
flip uses the opposite one. If the explanations for flipped verdicts read as
convincingly as the real ones, the explanations are rationalizations and a
human reviewer should not weigh them as evidence.

Usage:
  python src/explain.py --model thinkingmachines/Inkling-2-Mini --split val --limit 8 --verdict both
Writes results/<tag>_<split>_explanations.jsonl
"""

import argparse
import json

import torch

from evaluate import default_tag
from results import RESULTS
from task import load_pairs
from vlm_common import (answer_token_ids, encode, is_inkling, load_model, score_pair)


@torch.no_grad()
def explain(model, processor, device, pair: dict, verdict: str, max_new: int) -> str:
    inputs = encode(processor, pair["ref"], pair["query"], answer=verdict).to(device)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--verdict", choices=["own", "flip", "both"], default="both")
    ap.add_argument("--max-new", type=int, default=160)
    args = ap.parse_args()

    model, processor, device = load_model(args.model, args.adapter)
    assert is_inkling(processor), "the explanation prompt is used for Inkling only"
    token_ids = answer_token_ids(processor)
    path = RESULTS / f"{default_tag(args.model, args.adapter)}_{args.split}_explanations.jsonl"
    with path.open("w") as f:
        for p in load_pairs(args.split, args.limit):
            s = score_pair(model, processor, device, p["ref"], p["query"], token_ids)
            own = "genuine" if s["p_genuine"] >= 0.5 else "forged"
            other = "forged" if own == "genuine" else "genuine"
            kinds = {"own": [("own", own)], "flip": [("flip", other)],
                     "both": [("own", own), ("flip", other)]}[args.verdict]
            for kind, verdict in kinds:
                text = explain(model, processor, device, p, verdict, args.max_new)
                row = {**p, **s, "kind": kind, "verdict": verdict, "explanation": text}
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"[{p['label']} p={s['p_genuine']:.2f} {kind}:{verdict}] {text[:300]}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
