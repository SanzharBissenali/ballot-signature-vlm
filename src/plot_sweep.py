"""Learning curves for the Qwen3.5-2B learning-rate x rank sweep.

Reads results/sweep/<run>/{train_log,val_log}.jsonl (copied from runs/)
and draws one panel per metric, all six configs overlaid: color =
learning rate, line style = rank. The dotted gray line is zero-shot Qwen3.5-2B
on the same 60 val pairs. Also prints a per-run summary table.

Usage: python src/plot_sweep.py  ->  figures/sweep_2b.png
"""

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from metrics import summarize  # noqa: E402
from task import ROOT  # noqa: E402

SWEEP = ROOT / "results" / "sweep"
OUT = ROOT / "figures" / "sweep_2b.png"
VAL_N = 60

# Reference categorical palette, first three slots (validated all-pairs).
LR_COLOR = {5e-5: "#1baf7a", 1e-4: "#2a78d6", 2e-4: "#eb6834"}
RANK_STYLE = {8: dict(ls="--", marker="o", mfc="white"), 32: dict(ls="-", marker="o")}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

PANELS = [  # (key, title, y-limits)
    ("auc", "Val AUC (60 pairs)", (0.5, 1.0)),
    ("eer", "Val EER (60 pairs)", (0.0, 0.5)),
    ("accuracy", "Val accuracy at 0.5", (0.4, 1.0)),
    ("pred_genuine_rate", 'Share of val pairs called "genuine"', (0.0, 1.05)),
    ("loss", "Training loss (50-step moving mean)", None),
]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_runs():
    runs = []
    for d in sorted(SWEEP.glob("qwen3.5-2b-lora-r*-lr*")):
        r, lr = re.search(r"-r(\d+)-lr([\d.e-]+)$", d.name).groups()
        runs.append({
            "name": d.name, "rank": int(r), "lr": float(lr),
            "val": read_jsonl(d / "val_log.jsonl"),
            "train": read_jsonl(d / "train_log.jsonl"),
        })
    return sorted(runs, key=lambda x: (x["lr"], x["rank"]))


def zeroshot_first60():
    preds = read_jsonl(ROOT / "results" / "qwen3.5-2b-zeroshot_val_preds.jsonl")
    preds = sorted(preds, key=lambda p: p.get("idx", 0))[:VAL_N]
    return summarize(preds)


def main() -> None:
    runs = load_runs()
    zs = zeroshot_first60()

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=SURF)
    axes = axes.ravel()
    for ax, (key, title, ylim) in zip(axes, PANELS):
        ax.set_facecolor(SURF)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for run in runs:
            style = dict(color=LR_COLOR[run["lr"]], lw=2, ms=4, **RANK_STYLE[run["rank"]])
            if key == "loss":
                steps = np.array([t["step"] for t in run["train"]])
                loss = np.array([t["loss"] for t in run["train"]])
                k = 10  # train log every 5 steps -> 50-step window
                sm = np.convolve(loss, np.ones(k) / k, mode="valid")
                style.pop("marker")
                ax.plot(steps[k - 1:], sm, **style)
            else:
                ax.plot([v["step"] for v in run["val"]], [v[key] for v in run["val"]], **style)
        if key != "loss" and zs.get(key) is not None:
            ax.axhline(zs[key], color=INK2, lw=1.2, ls=":")
            ax.annotate("zero-shot", (600, zs[key]), xytext=(0, 3), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8, color=INK2)
        ax.set_title(title, color=INK)
        ax.set_xlabel("optimizer step (8 pairs each)")
        ax.set_xlim(0, 620)
        if ylim:
            ax.set_ylim(*ylim)

    # legend panel: color = learning rate, style = rank
    leg = axes[-1]
    leg.axis("off")
    for lr, c in LR_COLOR.items():
        leg.plot([], [], color=c, lw=2.5, label=f"lr {lr:g}")
    for r, st in RANK_STYLE.items():
        leg.plot([], [], color=INK2, lw=2, ms=4, label=f"rank {r}", **st)
    leg.plot([], [], color=INK2, lw=1.2, ls=":", label="zero-shot (same 60 pairs)")
    leg.legend(loc="upper left", frameon=False, fontsize=10, title="Qwen3.5-2B LoRA sweep",
               title_fontproperties={"weight": "bold", "size": 10})
    leg.text(0.0, 0.18, "Each val point: 60 fixed pairs from all 10 val writers.\n"
             "Typical noise at this size: about ±0.05 AUC.\n"
             "α = 2 × rank; 600 steps; fresh pairs; augmentation on.",
             transform=leg.transAxes, fontsize=8.5, color=INK2, va="top")

    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=160, facecolor=SURF)
    print(f"wrote {OUT}")

    print("\n| lr | rank | peak val AUC (step) | AUC @600 | EER @600 | acc @600 | "
          "called genuine @600 | train loss, last 50 steps |")
    print("|---|---|---|---|---|---|---|---|")
    for run in runs:
        v = run["val"]
        best = max(v, key=lambda x: (x["auc"], -x["step"]))
        last = v[-1]
        tail = np.mean([t["loss"] for t in run["train"][-10:]])
        print(f"| {run['lr']:g} | {run['rank']} | {best['auc']:.3f} ({best['step']}) | "
              f"{last['auc']:.3f} | {last['eer']:.3f} | {last['accuracy']:.3f} | "
              f"{last['pred_genuine_rate']:.2f} | {tail:.3f} |")
    print(f"\nzero-shot, same 60 pairs: AUC {zs['auc']:.3f}, EER {zs['eer']:.3f}, "
          f"acc {zs['accuracy']:.3f}")


if __name__ == "__main__":
    main()
