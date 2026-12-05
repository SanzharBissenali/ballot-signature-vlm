"""Class-collected sheets report: every system on data/pairs_class.jsonl
(26 writers, 156 pairs; src/prepare_class.py), fixed in advance (2026-11-28).

Per system: AUC with a writer-bootstrap 95% CI, EER, and accuracy/FRR/FAR at
  - its own decision rule (0.5; for API models, their stated verdict), and
  - a threshold chosen without the class data: the val EER threshold of the
    data the system was last tuned on (CEDAR val for CEDAR LoRAs, zero-shot
    models and API models; SigComp val for the SigComp-trained control/GRPO).
Paired writer bootstraps of AUC differences, and the pen (stroke-width) check:
each writer wrote A and B back to back with one pen while C and D came from
other students' pens, so |log stroke-width ratio| between query and reference
separates genuine from forged pairs on its own (AUC ~0.83). Pairs are split
into five quantile bins of that cue and AUC is averaged within bins, so a
system leaning on the pen loses AUC there.

Usage: python src/class_report.py   (systems with no results yet are skipped)
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from check_shortcut_sigcomp import feats
from metrics import bootstrap_ci, summarize
from paired_bootstrap import load, paired_diff
from results import RESULTS
from task import load_image, load_pairs

SFT2 = "qwen3.5-2b-lora-r32-lr0.0001-step600"
SFT9 = "qwen3.5-9b-lora-r32-lr0.0001-step600"
SFT4 = "qwen3.5-4b-lora-r32-lr0.0001-step600"  # added 2026-12-02 (website)
INK = "inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600"
CONTROL = "qwen3.5-2b-lora-r32-lr2e-05-from-qwen3.5-2b-sigcomppairs-step240"
GRPO2 = "qwen3.5-2b-grpo-lr2e-05-g8-t128-step240"
GRPO9 = "qwen3.5-9b-grpo-lr2e-05-g8-t128-step240"
# (name, tag, split whose val EER threshold is used)
SYSTEMS = [
    ("Qwen3.5-2B zero-shot", "qwen3.5-2b-zeroshot", "val"),
    ("Qwen3.5-9B zero-shot", "qwen3.5-9b-zeroshot", "val"),
    ("Qwen3.5-4B zero-shot", "qwen3.5-4b-zeroshot", "val"),
    ("Inkling 2 Mini zero-shot", "inkling-2-mini-zeroshot", "val"),
    ("Claude Haiku 5.5", "claude-haiku-5-5", "val"),
    ("GPT-6 Luna", "gpt-6-luna", "val"),
    ("Qwen3.5-2B + LoRA (CEDAR)", SFT2, "val"),
    ("Qwen3.5-4B + LoRA (CEDAR)", SFT4, "val"),
    ("Qwen3.5-9B + LoRA (CEDAR)", SFT9, "val"),
    ("Inkling 2 Mini + LoRA (CEDAR)", INK, "val"),
    ("2B continued SFT (control)", CONTROL, "sigcomp_val"),
    ("2B GRPO", GRPO2, "sigcomp_val"),
    ("9B GRPO", GRPO9, "sigcomp_val"),
]
DIFFS = [(GRPO9, SFT9), (GRPO2, CONTROL), (GRPO2, SFT2), (SFT9, SFT2), (INK, SFT9),
         (INK, "claude-haiku-5-5"), (INK, "gpt-6-luna"), (SFT9, "claude-haiku-5-5"),
         (SFT2, "qwen3.5-2b-zeroshot"), (SFT4, "qwen3.5-4b-zeroshot"), (SFT4, "claude-haiku-5-5"), (SFT4, "gpt-6-luna"), (SFT9, "qwen3.5-9b-zeroshot"), (INK, "inkling-2-mini-zeroshot")]


def fmt(r: dict) -> str:
    return f"{r['accuracy']:.3f} | {r['frr_valid_rejected']:.3f} | {r['far_forgery_accepted']:.3f}"


def main() -> None:
    pairs = load_pairs("class")
    keys = [(p["ref"], p["query"]) for p in pairs]
    print(f"Class sheets: {len({p['writer'] for p in pairs})} writers, {len(pairs)} pairs "
          f"({sum(p['label'] == 'genuine' for p in pairs)} genuine)\n")
    print("| System | AUC [95% CI] | EER | Acc @own | FRR | FAR | val thr | Acc @val thr | FRR | FAR |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    P = {}
    for name, tag, vsplit in SYSTEMS:
        if not (RESULTS / f"{tag}_class_preds.jsonl").exists():
            print(f"| {name} | (not run) |")
            continue
        P[tag] = load(tag, "class")
        assert sorted(P[tag]) == sorted(keys), f"{tag}: incomplete ({len(P[tag])} pairs)"
        rows = [P[tag][k] for k in keys]
        s, ci = summarize(rows), bootstrap_ci(rows)
        t = json.loads((RESULTS / f"{tag}_{vsplit}.json").read_text())["eer_threshold"]
        tv = summarize(rows, t)
        print(f"| {name} | {s['auc']:.3f} [{ci['auc'][0]:.2f}, {ci['auc'][1]:.2f}] | {s['eer']:.3f} | "
              f"{fmt(s)} | {t:.3f} ({'CEDAR' if vsplit == 'val' else 'SigComp'}) | {fmt(tv)} |")

    print("\nPaired writer bootstrap, AUC(a) - AUC(b) [95% CI], share of replicates <= 0:")
    for a, b in DIFFS:
        if a in P and b in P:
            d, lo, hi, p = paired_diff(P[a], P[b])
            print(f"  {a} - {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {p:.3f}")

    sw = {}
    for k in keys:
        for path in k:
            if path not in sw:
                sw[path] = feats(np.asarray(load_image(path)))[-1]
    x = np.array([-abs(np.log(sw[q] / sw[r])) for r, q in keys])  # higher = more similar pens
    y = np.array([P_ == "genuine" for P_ in (p["label"] for p in pairs)])
    print(f"\nPen check: -|log stroke-width ratio| alone: AUC {roc_auc_score(y, x):.3f}")
    bins = np.clip(np.searchsorted(np.quantile(x, np.linspace(0, 1, 6)), x, side="right") - 1, 0, 4)
    print("  genuine share per quintile:", " ".join(f"{y[bins == b].mean():.2f}" for b in range(5)))
    print("  (quintiles with only one class are skipped in the stratified mean)")
    print("| System | plain AUC | stroke-width-adjusted AUC | corr(score, cue) |")
    print("|---|---|---|---|")
    for name, tag, _ in SYSTEMS:
        if tag not in P:
            continue
        s = np.array([P[tag][k]["p_genuine"] for k in keys])
        strat = [roc_auc_score(y[bins == b], s[bins == b]) for b in range(5)
                 if 0 < y[bins == b].sum() < (bins == b).sum()]
        print(f"| {name} | {roc_auc_score(y, s):.3f} | {np.mean(strat):.3f} | "
              f"{np.corrcoef(s, x)[0, 1]:+.2f} |")

    for tag in (GRPO2, GRPO9):
        if tag in P:
            rows = [P[tag][k] for k in keys]
            st = [r for r in rows if r.get("stated_verdict")]
            agree = np.mean([(r["p_genuine"] >= 0.5) == (r["stated_verdict"] == "genuine") for r in st])
            acc = np.mean([r["stated_verdict"] == r["label"] for r in st])
            print(f"\n{tag}: stated verdict in {len(st)}/{len(rows)}, agrees with score {agree:.3f}, "
                  f"stated accuracy {acc:.3f}, "
                  f"mean completion tokens {np.mean([r['completion_tokens'] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
