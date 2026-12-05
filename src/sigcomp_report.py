"""SigComp 2011 Dutch report: every system in one table, paired writer
bootstraps against Inkling 2 Mini + LoRA, and a stroke-width check.

The stroke-width check: the ratio of stroke widths between query and reference
(on the model input) separates genuine from forged SigComp pairs with AUC 0.68
on its own. Pairs are split into five quantile bins of that ratio and AUC is
averaged within bins, so a system that leaned on the cue would lose AUC.

Usage: python src/sigcomp_report.py   (needs results/<tag>_sigcomp*.json[l]
and data/sigcomp_raw/; see src/prepare_sigcomp.py)
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from paired_bootstrap import load, paired_diff
from results import RESULTS
from task import load_image
from check_shortcut_sigcomp import feats

SYS = [
    ("Inkling-2-Mini LoRA", "inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600"),
    ("Qwen3.5-9B LoRA", "qwen3.5-9b-lora-r32-lr0.0001-step600"),
    ("Qwen3.5-4B LoRA", "qwen3.5-4b-lora-r32-lr0.0001-step600"),
    ("Qwen3.5-2B LoRA", "qwen3.5-2b-lora-r32-lr0.0001-step600"),
    ("Inkling-2-Mini zero-shot", "inkling-2-mini-zeroshot"),
    ("Qwen3.5-9B zero-shot", "qwen3.5-9b-zeroshot"),
    ("Claude Haiku 5.5", "claude-haiku-5-5"),
    ("GPT-6 Luna", "gpt-6-luna"),
    ("Qwen3.5-4B zero-shot", "qwen3.5-4b-zeroshot"),   # added 2026-12-02 (website)
    ("Qwen3.5-2B zero-shot", "qwen3.5-2b-zeroshot"),
]


def ci(s, k):
    c = s.get("ci95_writer_bootstrap", {}).get(k)
    return f" [{c[0]:.2f}, {c[1]:.2f}]" if c else ""


print("| System | CEDAR test AUC | SigComp AUC | EER | Acc | FRR | FAR | Acc @CEDAR-val thr | FRR | FAR | mass |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, tag in SYS:
    s = json.loads((RESULTS / f"{tag}_sigcomp.json").read_text())
    t = json.loads((RESULTS / f"{tag}_test.json").read_text())
    v = s.get("at_val_eer_threshold")
    vt = f"{v['accuracy']:.3f} (thr {v['threshold']:.2f}) | {v['frr_valid_rejected']:.3f} | {v['far_forgery_accepted']:.3f}" if v else "— | — | —"
    print(f"| {name} | {t['auc']:.3f} | {s['auc']:.3f}{ci(s,'auc')} | {s['eer']:.3f} | {s['accuracy']:.3f}{ci(s,'accuracy')} | "
          f"{s['frr_valid_rejected']:.3f} | {s['far_forgery_accepted']:.3f} | {vt} | {s.get('mean_answer_mass', float('nan')):.3f} |")

print("\nPaired writer bootstrap, AUC(Inkling LoRA) - AUC(other), SigComp:")
A = load(SYS[0][1], "sigcomp")
for name, tag in SYS[1:]:
    d, lo, hi, p = paired_diff(A, load(tag, "sigcomp"))
    print(f"  vs {name:26s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  share<=0 {p:.3f}")
print("Paired, Qwen-9B LoRA - Qwen-9B zero-shot; Inkling zero-shot - Haiku; Inkling zero-shot - Luna:")
for a, b in ((SYS[1][1], SYS[5][1]), (SYS[4][1], SYS[6][1]), (SYS[4][1], SYS[7][1]),
             (SYS[2][1], SYS[8][1]), (SYS[3][1], SYS[9][1])):
    d, lo, hi, p = paired_diff(load(a, "sigcomp"), load(b, "sigcomp"))
    print(f"  {a} - {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  share<=0 {p:.3f}")

# stroke-width stratification on the model input
keys = sorted(A)
sw = {}
for k in keys:
    for path in k:
        if path not in sw:
            sw[path] = feats(np.asarray(load_image(path)))[-1]
x = np.array([np.log(sw[k[1]] / sw[k[0]]) for k in keys])
y = np.array([A[k]["label"] == "genuine" for k in keys])
print(f"\nStroke-width log-ratio (query/ref) alone: AUC {max(roc_auc_score(y, x), 1 - roc_auc_score(y, x)):.3f}")
edges = np.quantile(x, np.linspace(0, 1, 6))
bins = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4)
w_auc_cue = []
for b in range(5):
    m = bins == b
    a = roc_auc_score(y[m], x[m]); w_auc_cue.append(max(a, 1 - a))
print("  within-quintile AUC of the cue itself:", " ".join(f"{a:.2f}" for a in w_auc_cue),
      " genuine share per bin:", " ".join(f"{y[bins==b].mean():.2f}" for b in range(5)))
print("Stratified AUC (mean over 5 stroke-width quintiles) vs plain AUC:")
for name, tag in SYS:
    P = load(tag, "sigcomp")
    s = np.array([P[k]["p_genuine"] for k in keys])
    strat = np.mean([roc_auc_score(y[bins == b], s[bins == b]) for b in range(5)])
    print(f"  {name:26s} plain {roc_auc_score(y, s):.3f}  stratified {strat:.3f}  corr(score, cue) {np.corrcoef(s, x)[0,1]:+.2f}")
