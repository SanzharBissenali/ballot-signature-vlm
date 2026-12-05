"""Train loss vs. val loss, val AUC and val EER over training, per checkpoint.

Both losses are in nats on the verdict token. The logged training loss averages
the two answer tokens ("g"+"enuine" / "forg"+"ed"); the second token is
almost free, so the verdict-token training loss is about 2x the logged value,
and that is what is drawn (50-step moving mean, i.e. 400 pairs). Val loss is
-log P(correct word) with P renormalized over the two answer words (answer mass
is ~0.999 after fine-tuning, so this matches the full-softmax value).

Sources: results/sweep/<run>/{train_log,val_log}.jsonl (60-pair val during
training) and results/<run>-step<N>_val_preds.jsonl (all 240 val pairs, scored
afterwards per checkpoint). One row per run; also prints a per-checkpoint table.

Usage: python src/plot_losses.py <run> [<run> ...]  ->  figures/losses.png
"""

import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from metrics import summarize  # noqa: E402
from task import ROOT  # noqa: E402

SWEEP = ROOT / "results" / "sweep"
TRAIN_C, V60_C, V240_C = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def nll(preds) -> float:
    pc = [p["p_genuine"] if p["label"] == "genuine" else 1 - p["p_genuine"] for p in preds]
    return sum(-math.log(max(q, 1e-6)) for q in pc) / len(preds)


def full_val(run: str) -> list:
    """Per checkpoint on all val pairs: step, nll, and the summary metrics."""
    rows = []
    for f in (ROOT / "results").glob(f"{run}-step*_val_preds.jsonl"):
        step = int(f.name.split("-step")[1].split("_")[0])
        ps = read_jsonl(f)
        rows.append({"step": step, "nll": nll(ps), **summarize(ps)})
    return sorted(rows, key=lambda r: r["step"])


def zeroshot_val(run: str) -> dict | None:
    model = run.split("-lora")[0]
    f = ROOT / "results" / f"{model}-zeroshot_val_preds.jsonl"
    if not f.exists():
        return None
    ps = read_jsonl(f)
    return {"nll": nll(ps), **summarize(ps)}


def train_curve(run: str):
    train = read_jsonl(SWEEP / run / "train_log.jsonl")
    steps = np.array([t["step"] for t in train])
    loss2 = 2 * np.array([t["loss"] for t in train])
    k = 10  # logged every 5 steps -> 50-step moving mean
    return steps[k - 1:], np.convolve(loss2, np.ones(k) / k, mode="valid")


def style(ax, title):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, 620)
    ax.set_title(title, color=INK)


def main(runs: list) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.labelcolor": INK2,
                         "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})
    fig, axes = plt.subplots(len(runs), 3, figsize=(14, 3.6 * len(runs)),
                             facecolor=SURF, squeeze=False)
    table = []
    for row, run in zip(axes, runs):
        val60 = read_jsonl(SWEEP / run / "val_log.jsonl")
        fv = full_val(run)
        zs = zeroshot_val(run)
        ts, tl = train_curve(run)
        name = run.split("-lora")[0].replace("qwen", "Qwen")

        ax = row[0]
        style(ax, f"{name}: loss on the verdict token (nats)")
        ax.plot(ts, tl, color=TRAIN_C, lw=2, label="train (50-step mean)")
        v = [x for x in val60 if "nll" in x]
        if v:
            ax.plot([x["step"] for x in v], [x["nll"] for x in v], color=V60_C, lw=1.5,
                    ls="--", marker="o", ms=3.5, mfc="white", label="val, 60 pairs")
        ax.plot([r["step"] for r in fv], [r["nll"] for r in fv], color=V240_C, lw=2,
                marker="o", ms=4, label="val, all 240 pairs")
        ax.set_ylim(0, None)
        ax.legend(frameon=False, fontsize=8)

        for ax, key, title, ylim in ((row[1], "auc", "val AUC", (0.5, 1.0)),
                                     (row[2], "eer", "val EER", (0.0, 0.5))):
            style(ax, f"{name}: {title}")
            ax.plot([x["step"] for x in val60], [x[key] for x in val60], color=V60_C,
                    lw=1.5, ls="--", marker="o", ms=3.5, mfc="white", label="60 pairs")
            ax.plot([r["step"] for r in fv], [r[key] for r in fv], color=V240_C, lw=2,
                    marker="o", ms=4, label="all 240 pairs")
            if zs:
                ax.axhline(zs[key], color=INK2, lw=1.2, ls=":")
                ax.annotate("zero-shot (240)", (610, zs[key]), xytext=(0, 3),
                            textcoords="offset points", ha="right", va="bottom",
                            fontsize=8, color=INK2)
            ax.set_ylim(*ylim)
            ax.legend(frameon=False, fontsize=8, loc="lower right" if key == "auc" else "center right")
        for ax in row:
            ax.set_xlabel("optimizer step (8 pairs each)")

        tl_at = {int(s): l for s, l in zip(ts, tl)}
        v60 = {x["step"]: x for x in val60}
        for r in fv:
            table.append((name, r, tl_at.get(r["step"]), v60.get(r["step"], {})))
        if zs:
            table.append((name, {"step": "zero-shot", **zs}, None, {}))

    fig.tight_layout()
    out = ROOT / "figures" / "losses.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURF)
    print(f"wrote {out}\n")

    print("| Model | Step | Train loss | Val loss (60) | Val loss (240) | AUC (240) | "
          "EER (240) | Acc @0.5 (240) | Called genuine (240) |")
    print("|---|---|---|---|---|---|---|---|---|")
    f = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    for name, r, tl_s, v in table:
        print(f"| {name} | {r['step']} | {f(tl_s)} | {f(v.get('nll'))} | {r['nll']:.3f} | "
              f"{r['auc']:.3f} | {r['eer']:.3f} | {r['accuracy']:.3f} | "
              f"{r['pred_genuine_rate']:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3.5-2b-lora-r32-lr0.0001", "qwen3.5-4b-lora-r32-lr0.0001",
                          "qwen3.5-9b-lora-r32-lr0.0001"])
