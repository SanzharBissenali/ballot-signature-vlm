"""GRPO report: Qwen3.5-2B before and after training on the 30 SigComp train
writers, on the 16 held-out SigComp test writers (384 pairs).

Systems: the 2B SFT start point (one-word, and in the reasoning format), the
continued-SFT control, GRPO, and the earlier systems for reference. Systems
scored on all of SigComp before the split are restricted to the test writers
(same pairs). Thresholds "@val" are the EER threshold on the 8 SigComp val
writers. Also: paired writer bootstraps, the stroke-width check (see
sigcomp_report.py), agreement between the stated verdict and the score, and
CEDAR test for the forgetting check.

Usage: python src/grpo_report.py            # Qwen3.5-2B (2026-11-26)
       python src/grpo_report.py --size 9b  # Qwen3.5-9B (2026-11-28; no control)
"""
import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from check_shortcut_sigcomp import feats
from metrics import bootstrap_ci, eer, summarize
from paired_bootstrap import paired_diff
from results import RESULTS
from task import load_image, load_pairs

GRPO = "qwen3.5-2b-grpo-lr2e-05-g8-t128-step240"
CONTROL = "qwen3.5-2b-lora-r32-lr2e-05-from-qwen3.5-2b-sigcomppairs-step240"
SFT = "qwen3.5-2b-lora-r32-lr0.0001-step600"
GRPO9 = "qwen3.5-9b-grpo-lr2e-05-g8-t128-step240"
SFT9 = "qwen3.5-9b-lora-r32-lr0.0001-step600"
INKLING = "inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600"
API = [("GPT-6 Luna", "gpt-6-luna"), ("Claude Haiku 5.5", "claude-haiku-5-5")]
CONFIGS = {
    "2b": dict(
        grpo=GRPO, sft=SFT,
        systems=[("2B SFT start, one word", SFT), ("2B SFT start, reasoning", SFT + "-reasoning"),
                 ("2B continued SFT (control)", CONTROL), ("2B GRPO", GRPO),
                 ("Inkling 2 Mini + LoRA", INKLING), ("Qwen3.5-9B + LoRA", SFT9)] + API,
        diffs=[(GRPO, CONTROL), (GRPO, SFT + "-reasoning"), (GRPO, SFT), (CONTROL, SFT),
               (SFT + "-reasoning", SFT), (INKLING, GRPO), (INKLING, CONTROL)],
        reasoning=[SFT + "-reasoning", GRPO]),
    "9b": dict(
        grpo=GRPO9, sft=SFT9,
        systems=[("9B SFT start, one word", SFT9), ("9B GRPO", GRPO9), ("2B GRPO", GRPO),
                 ("2B continued SFT (control)", CONTROL), ("Inkling 2 Mini + LoRA", INKLING)] + API,
        diffs=[(GRPO9, SFT9), (GRPO9, GRPO), (GRPO9, CONTROL), (INKLING, GRPO9)],
        reasoning=[GRPO, GRPO9]),
}

def preds(tag: str, split: str) -> dict:
    """{(ref, query): pred} on split, from its own file or the full-SigComp file."""
    own = RESULTS / f"{tag}_{split}_preds.jsonl"
    keys = {(p["ref"], p["query"]) for p in load_pairs(split)}
    path = own if own.exists() else RESULTS / f"{tag}_sigcomp_preds.jsonl"
    out = {(p["ref"], p["query"]): p for p in map(json.loads, path.open())}
    out = {k: v for k, v in out.items() if k in keys}
    assert len(out) == len(keys), (tag, split, len(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=list(CONFIGS), default="2b")
    cfg = CONFIGS[ap.parse_args().size]
    SYS, GRPO, SFT = cfg["systems"], cfg["grpo"], cfg["sft"]
    print("SigComp test, 16 writers, 384 pairs")
    print("| System | AUC [95% CI] | EER | Acc @0.5 | FRR | FAR | Acc @val thr | FRR | FAR |")
    print("|---|---|---|---|---|---|---|---|---|")
    P = {}
    for name, tag in SYS:
        P[tag] = preds(tag, "sigcomp_test")
        rows = list(P[tag].values())
        s, c = summarize(rows), bootstrap_ci(rows, 0.5)
        _, thr = eer(list(preds(tag, "sigcomp_val").values()))
        v = summarize(rows, thr)
        print(f"| {name} | {s['auc']:.3f} [{c['auc'][0]:.2f}, {c['auc'][1]:.2f}] | {s['eer']:.3f} | "
              f"{s['accuracy']:.3f} | {s['frr_valid_rejected']:.3f} | {s['far_forgery_accepted']:.3f} | "
              f"{v['accuracy']:.3f} ({thr:.2f}) | {v['frr_valid_rejected']:.3f} | {v['far_forgery_accepted']:.3f} |")

    print("\nPaired writer bootstrap of AUC (a - b) on the 16 test writers:")
    for a, b in cfg["diffs"]:
        d, lo, hi, p = paired_diff(P[a], P[b])
        print(f"  {a} - {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  share<=0 {p:.3f}")

    keys = sorted(P[GRPO])
    y = np.array([P[GRPO][k]["label"] == "genuine" for k in keys])
    sw = {}
    for k in keys:
        for path in k:
            if path not in sw:
                sw[path] = feats(np.asarray(load_image(path)))[-1]
    x = np.array([np.log(sw[k[1]] / sw[k[0]]) for k in keys])
    bins = np.clip(np.searchsorted(np.quantile(x, np.linspace(0, 1, 6)), x, side="right") - 1, 0, 4)
    a = roc_auc_score(y, x)
    print(f"\nStroke-width cue alone on the test writers: AUC {max(a, 1 - a):.3f}")
    for name, tag in SYS:
        s = np.array([P[tag][k]["p_genuine"] for k in keys])
        strat = np.mean([roc_auc_score(y[bins == b], s[bins == b]) for b in range(5)])
        print(f"  {name:28s} plain {roc_auc_score(y, s):.3f}  stratified {strat:.3f}  "
              f"corr(score, cue) {np.corrcoef(s, x)[0, 1]:+.2f}")

    print("\nReasoning answers: stated verdict vs score, length")
    for tag in cfg["reasoning"]:
        rows = list(P[tag].values())
        st = [p for p in rows if p.get("stated_verdict")]
        agree = np.mean([(p["p_genuine"] >= 0.5) == (p["stated_verdict"] == "genuine") for p in st])
        acc = np.mean([p["stated_verdict"] == p["label"] for p in st])
        print(f"  {tag}: stated verdict in {len(st)}/{len(rows)}, agrees with score {agree:.3f}, "
              f"stated accuracy {acc:.3f}, mean tokens {np.mean([p['completion_tokens'] for p in rows]):.1f}")

    print("\nCEDAR test (360 pairs), forgetting check:")
    for tag in (SFT, GRPO):
        path = RESULTS / f"{tag}_test.json"
        if path.exists():
            s = json.loads(path.read_text())
            c = s["ci95_writer_bootstrap"]["auc"]
            print(f"  {tag}: AUC {s['auc']:.3f} [{c[0]:.2f}, {c[1]:.2f}]  acc {s['accuracy']:.3f}  "
                  f"FRR {s['frr_valid_rejected']:.3f}  FAR {s['far_forgery_accepted']:.3f}")
    a, b = RESULTS / f"{GRPO}_test_preds.jsonl", RESULTS / f"{SFT}_test_preds.jsonl"
    if a.exists():
        load = lambda p: {(r["ref"], r["query"]): r for r in map(json.loads, p.open())}
        d, lo, hi, p = paired_diff(load(a), load(b))
        print(f"  GRPO - SFT start on CEDAR test: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
