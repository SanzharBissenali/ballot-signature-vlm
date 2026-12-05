"""Figures for the final deck (slides/make_final_deck.py).

Charts use the colour style of ExpertLens (Marsili, Kang et al., arXiv 2610.02123):
magenta-pink for the lead method, then blue, green, purple, orange, light tints
for confidence bands, dot markers, a light grey grid. One colour per model
family on every slide; zero-shot = a light tint of that colour; + GRPO = hatched;
API models = orange. Slide text itself stays black and white.

Every number is read from results/ (or results/sweep, results/curves for the
learning curves); every image is a CEDAR signature, shown exactly as the models
see it (src/task.load_image). No SigComp or class-sheet images.

Usage (from the repo root):
  uv run --no-project --python 3.12 --with numpy --with pillow --with matplotlib \
      python slides/make_final_figs.py
Writes slides/final_figs/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from task import load_image  # noqa: E402

OUT = ROOT / "slides" / "final_figs"
OUT.mkdir(exist_ok=True)
RES = ROOT / "results"
CEDAR = "data/cedar/signatures/"

# ExpertLens palette: (main, light tint)
PINK, PINK_T = "#e91e63", "#ffcbe1"
BLUE, BLUE_T = "#238cc4", "#bcd8ec"
GREEN, GREEN_T = "#2e7d32", "#a9d3ad"
PURPLE, PURPLE_T = "#8753b5", "#dcccec"
ORANGE, ORANGE_T = "#e67e22", "#f8d2a0"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 15, "axes.titlesize": 16,
    "axes.labelsize": 15, "legend.fontsize": 12.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": "#222222", "ytick.color": "#222222", "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})

# system -> (label, colour, hatch)
FT = dict(color=None, hatch=None)
SYS = {
    "inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600": ("Inkling 2 Mini + LoRA", PINK, None),
    "qwen3.5-9b-lora-r32-lr0.0001-step600": ("Qwen3.5-9B + LoRA", BLUE, None),
    "qwen3.5-4b-lora-r32-lr0.0001-step600": ("Qwen3.5-4B + LoRA", PURPLE, None),
    "qwen3.5-2b-lora-r32-lr0.0001-step600": ("Qwen3.5-2B + LoRA", GREEN, None),
    "qwen3.5-9b-grpo-lr2e-05-g8-t128-step240": ("Qwen3.5-9B + LoRA + GRPO", BLUE, "///"),
    "qwen3.5-2b-grpo-lr2e-05-g8-t128-step240": ("Qwen3.5-2B + LoRA + GRPO", GREEN, "///"),
    "claude-haiku-5-5": ("Claude Haiku 5.5", ORANGE, None),
    "gpt-6-luna": ("GPT-6 Luna", ORANGE, None),
    "inkling-2-mini-zeroshot": ("Inkling 2 Mini zero-shot", PINK_T, None),
    "qwen3.5-9b-zeroshot": ("Qwen3.5-9B zero-shot", BLUE_T, None),
    "qwen3.5-4b-zeroshot": ("Qwen3.5-4B zero-shot", PURPLE_T, None),
    "qwen3.5-2b-zeroshot": ("Qwen3.5-2B zero-shot", GREEN_T, None),
    "qwen2-vl-2b-zeroshot": ("Qwen2-VL-2B zero-shot", "#d9d9d9", None),
}


def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def summary(tag, split):
    return json.loads((RES / f"{tag}_{split}.json").read_text())


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------- signatures as the model sees them ----------
def pair_image(ref, query, name, h=260, gap=70, base=CEDAR):
    """Reference and questioned signature side by side, same height, thin frame."""
    ims = []
    for p in (ref, query):
        im = load_image(base + p).convert("L")
        im = im.resize((round(im.width * h / im.height), h), Image.LANCZOS)
        ims.append(ImageOps.expand(ImageOps.expand(im, border=18, fill=255), border=2, fill=120))
    canvas = Image.new("L", (ims[0].width + gap + ims[1].width, max(i.height for i in ims)), 255)
    canvas.paste(ims[0], (0, 0))
    canvas.paste(ims[1], (ims[0].width + gap, 0))
    canvas.save(OUT / name)
    print("wrote", OUT / name)


def raw_vs_clean():
    """The CEDAR background shortcut: raw scans (genuine on grey paper, forgery on
    white) and the same two after binarize + crop."""
    g, f = CEDAR + "full_org/original_12_8.png", CEDAR + "full_forg/forgeries_12_5.png"
    fig, ax = plt.subplots(2, 2, figsize=(10, 4.6))
    for j, (p, lab) in enumerate(((g, "genuine"), (f, "forged"))):
        raw = Image.open(ROOT / p).convert("L")
        ax[0, j].imshow(raw, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(f"raw scan, {lab}  (median background {np.median(np.asarray(raw)):.0f}/255)",
                           fontsize=14)
        ax[1, j].imshow(load_image(p).convert("L"), cmap="gray", vmin=0, vmax=255)
        ax[1, j].set_title(f"binarized + cropped, {lab}", fontsize=14)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(True); s.set_color("#9a9a9a")
    fig.tight_layout()
    save(fig, "shortcut_raw_vs_clean.png")


# ---------- bar charts ----------
def hbars(tags, split, name, xlabel, xlim=(0.5, 1.0), figsize=(8.6, 4.4), legend=True):
    """Horizontal AUC bars with writer-bootstrap 95% CIs, in the given order (top first)."""
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(tags))[::-1]
    for yi, tag in zip(y, tags):
        lab, col, hatch = SYS[tag]
        s = summary(tag, split)
        v, (lo, hi) = s["auc"], s["ci95_writer_bootstrap"]["auc"]
        ax.barh(yi, v - xlim[0], left=xlim[0], height=0.66, color=col, edgecolor="white",
                hatch=hatch, lw=0)
        if hatch:  # draw the hatch in white over the colour
            ax.barh(yi, v - xlim[0], left=xlim[0], height=0.66, color="none", edgecolor="white",
                    hatch=hatch, lw=0)
        ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333", elinewidth=1.1,
                    capsize=3.5)
        ax.text(hi + 0.008, yi, f"{v:.3f}", va="center", fontsize=13)
    ax.set_yticks(y, [SYS[t][0] for t in tags])
    ax.set_xlim(xlim[0], xlim[1] + 0.045)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    if legend:
        handles = [Patch(color=PINK, label="fine-tuned (ours)"), Patch(color=PINK_T, label="zero-shot"),
                   Patch(facecolor=BLUE, hatch="///", edgecolor="white", label="+ GRPO"),
                   Patch(color=ORANGE, label="API model, zero-shot")]
        used = {("///" if SYS[t][2] else SYS[t][1]) for t in tags}
        keep = [h for h, k in zip(handles, ("ft", "zs", "grpo", "api")) if
                (k == "ft" and used & {PINK, BLUE, PURPLE, GREEN}) or
                (k == "zs" and used & {PINK_T, BLUE_T, PURPLE_T, GREEN_T, "#d9d9d9"}) or
                (k == "grpo" and "///" in used) or (k == "api" and ORANGE in used)]
        ax.legend(handles=keep, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=len(keep), fontsize=12, handlelength=1.6, columnspacing=1.4)
    save(fig, name)


def frontier_bars():
    hbars(["claude-haiku-5-5", "gpt-6-luna", "qwen3.5-9b-zeroshot", "inkling-2-mini-zeroshot",
           "qwen3.5-4b-zeroshot", "qwen3.5-2b-zeroshot", "qwen2-vl-2b-zeroshot"], "test",
          "frontier_zeroshot_auc.png", "AUC on CEDAR test (360 pairs, 15 unseen writers)")


def cedar_final_bars(with_inkling):
    tags = ["qwen3.5-9b-lora-r32-lr0.0001-step600", "qwen3.5-4b-lora-r32-lr0.0001-step600",
            "qwen3.5-2b-lora-r32-lr0.0001-step600", "claude-haiku-5-5", "gpt-6-luna",
            "qwen3.5-9b-zeroshot"]
    if with_inkling:
        tags.insert(0, "inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600")
    hbars(tags, "test", f"cedar_test_auc{'_inkling' if with_inkling else ''}.png",
          "AUC on CEDAR test (360 pairs, 15 unseen writers)")


def sigcomp_bars():
    hbars(["inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600", "qwen3.5-9b-lora-r32-lr0.0001-step600",
           "qwen3.5-4b-lora-r32-lr0.0001-step600", "qwen3.5-2b-lora-r32-lr0.0001-step600",
           "gpt-6-luna", "claude-haiku-5-5", "qwen3.5-9b-zeroshot", "inkling-2-mini-zeroshot"], "sigcomp",
          "sigcomp_auc.png", "AUC on SigComp 2011 Dutch (1,287 pairs, 54 writers)", figsize=(8.6, 4.8))


def class_bars():
    hbars(["inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600", "qwen3.5-9b-lora-r32-lr0.0001-step600",
           "qwen3.5-9b-grpo-lr2e-05-g8-t128-step240", "qwen3.5-2b-lora-r32-lr0.0001-step600",
           "qwen3.5-2b-grpo-lr2e-05-g8-t128-step240", "gpt-6-luna", "claude-haiku-5-5",
           "inkling-2-mini-zeroshot", "qwen3.5-9b-zeroshot", "qwen3.5-2b-zeroshot"], "class",
          "class_auc.png", "AUC on classmates' signatures (156 pairs, 26 writers)", xlim=(0.4, 1.0),
          figsize=(8.6, 5.2))


# ---------- triage: how many signatures still go to a human? ----------
# Policy: the model auto-accepts a pair when p_genuine >= t; everything else goes
# to a human (the model never rejects on its own). For each t: forgeries accepted
# (FAR) and genuine signatures sent to humans. Since nearly all real ballots are
# genuine, the second number is ~ the share of all ballots a person must check.
def _human_curve(s, y, grid):
    """Share of genuine pairs sent to humans as a continuous function of the share
    of forgeries auto-accepted: ROC operating points joined by straight lines."""
    ts = np.unique(s)[::-1]
    far = np.concatenate([[0.0], [(s[~y] >= t).mean() for t in ts]])
    hum = np.concatenate([[1.0], [1 - (s[y] >= t).mean() for t in ts]])
    ux = np.unique(far)
    uh = np.array([hum[far == x].min() for x in ux])  # same FAR: keep the best cutoff
    return np.interp(grid, ux, uh)


def triage_curve(tag, split, n_boot=2000, seed=0):
    P = jl(RES / f"{tag}_{split}_preds.jsonl")
    s = np.array([p["p_genuine"] for p in P], float)
    y = np.array([p["label"] == "genuine" for p in P])
    w = np.array([p["writer"] for p in P])
    grid = np.linspace(0, 0.20, 401)
    writers = np.unique(w)
    idx = {x: np.nonzero(w == x)[0] for x in writers}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):  # resample writers, as for every other CI in the deck
        ii = np.concatenate([idx[x] for x in rng.choice(writers, len(writers))])
        boots.append(_human_curve(s[ii], y[ii], grid))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return grid, _human_curve(s, y, grid), lo, hi


def triage_step(tag, split):
    """Step version: best share sent to humans with FAR <= x (no interpolation)."""
    P = jl(RES / f"{tag}_{split}_preds.jsonl")
    s = np.array([p["p_genuine"] for p in P], float)
    y = np.array([p["label"] == "genuine" for p in P])
    pts = [(0.0, 1.0)] + [((s[~y] >= t).mean(), 1 - (s[y] >= t).mean()) for t in np.unique(s)]
    grid = np.linspace(0, 0.20, 401)
    return grid, np.array([min(h for f, h in pts if f <= x + 1e-12) for x in grid])


INK = "inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600"


def triage_plot(lines, name, bands=True):
    """lines: (tag, colour, linestyle). bands=True: continuous curves + writer-bootstrap
    95% bands + Inkling's values at 1% and 5% in a corner box; False: step curves only."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, split, title in [(axes[0], "test", "CEDAR test (15 new writers)"),
                             (axes[1], "class", "Classmates (26 writers)")]:
        ax.axhspan(50, 80, facecolor="none", edgecolor="#b0b0b0", hatch="///", lw=0, zorder=0,
                   label="counties today: 50–80% (slide 2)")
        for tag, c, ls in lines:
            if bands:
                x, h, lo, hi = triage_curve(tag, split)
                ax.fill_between(100 * x, 100 * lo, 100 * hi, color=c, alpha=0.16, lw=0, zorder=1)
                ax.plot(100 * x, 100 * h, color=c, ls=ls, lw=2.4, label=SYS[tag][0], zorder=3)
            else:  # continuous line, no band
                P = jl(RES / f"{tag}_{split}_preds.jsonl")
                x = np.linspace(0, 0.20, 401)
                h = _human_curve(np.array([q["p_genuine"] for q in P], float),
                                 np.array([q["label"] == "genuine" for q in P]), x)
                ax.plot(100 * x, 100 * h, color=c, ls=ls, lw=2.4, label=SYS[tag][0], zorder=3)
            if not bands and tag == INK:  # dots at Inkling's 1% and 5% + share sent to humans
                for a in (1, 5):
                    v = 100 * np.interp(a / 100, x, h)
                    ax.plot(a, v, "o", color=PINK, ms=7, zorder=4)
                    dy = -36 if (split, a) == ("test", 1) else -24  # clear the rising line on its left
                    ax.annotate(f"{v:.0f}%", (a, v), xytext=(0, dy), textcoords="offset points",
                                ha="center", fontsize=14, color=PINK, fontweight="bold", zorder=5,
                                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            if bands and tag == INK:
                v = [100 * np.interp(a, x, h) for a in (0.01, 0.05)]
                for a, vv in zip((1, 5), v):
                    ax.plot(a, vv, "o", color=PINK, ms=7, zorder=4)
                ax.text(0.03, 0.975, f"Inkling + LoRA:  {v[0]:.0f}% at 1%,  {v[1]:.0f}% at 5%",
                        transform=ax.transAxes, ha="left", va="top", fontsize=13.5, color=PINK,
                        fontweight="bold", zorder=5)
        ax.set_xlim(20, 0)  # reversed: stricter (fewer forgeries let through) to the right
        ax.set_ylim(0, 108 if bands else 102)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xticks([20, 15, 10, 5, 1])
        ax.set_title(title)
        ax.set_xlabel("forgeries the machine lets through (%)")
    axes[0].set_ylabel("signatures a human must check (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3 if len(l) > 4 else 4,
               frameon=False, fontsize=13)
    save(fig, name)


def triage_curves():
    ink, haiku = (INK, PINK, "-"), ("claude-haiku-5-5", ORANGE, "-")
    triage_plot([ink, ("qwen3.5-9b-lora-r32-lr0.0001-step600", BLUE, "-"), haiku], "triage.png")
    triage_plot([ink, ("qwen3.5-9b-grpo-lr2e-05-g8-t128-step240", BLUE, "--"), haiku], "triage_grpo.png")
    triage_plot([ink, ("qwen3.5-9b-lora-r32-lr0.0001-step600", BLUE, "-"),
                 ("qwen3.5-9b-grpo-lr2e-05-g8-t128-step240", BLUE, "--"), ("gpt-6-luna", ORANGE, "-"),
                 ("claude-haiku-5-5", ORANGE, "--")], "triage_steps.png", bands=False)


# ---------- learning curves ----------
def sweep_curves():
    lr_col = {"1e-4": PINK, "2e-4": BLUE, "5e-5": GREEN}
    lr_name = {"1e-4": "0.0001", "2e-4": "0.0002", "5e-5": "5e-05"}
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for r, ls in (("r32", "-"), ("r8", "--")):
        for lr in ("1e-4", "2e-4", "5e-5"):
            v = jl(RES / "sweep" / f"qwen3.5-2b-lora-{r}-lr{lr_name[lr]}" / "val_log.jsonl")
            chosen = r == "r32" and lr == "1e-4"
            ax.plot([0] + [x["step"] for x in v], [0.62] + [x["auc"] for x in v], color=lr_col[lr], ls=ls,
                    lw=2.6 if chosen else 1.5, marker="o", ms=5 if chosen else 3.5,
                    alpha=1 if chosen else 0.85, label=f"rank {r[1:]}, lr {lr}")
    ax.set_xlabel("training step (8 signature pairs per step)")
    ax.set_ylabel("validation AUC")
    ax.set_ylim(0.6, 1.0); ax.set_xlim(0, 615)
    ax.legend(ncol=2, frameon=False, loc="lower right")
    save(fig, "sweep_2b_val_auc.png")


def model_curves():
    models = [("Qwen3.5-2B", RES / "sweep/qwen3.5-2b-lora-r32-lr0.0001", GREEN),
              ("Qwen3.5-4B", RES / "sweep/qwen3.5-4b-lora-r32-lr0.0001", PURPLE),
              ("Qwen3.5-9B", RES / "sweep/qwen3.5-9b-lora-r32-lr0.0001", BLUE)]
    zs = {"Qwen3.5-2B": "qwen3.5-2b-zeroshot", "Qwen3.5-4B": "qwen3.5-4b-zeroshot",
          "Qwen3.5-9B": "qwen3.5-9b-zeroshot", "Inkling 2 Mini": "inkling-2-mini-zeroshot"}
    for name, extra in (("models_val_auc.png", []),
                        ("models_val_auc_inkling.png",
                         [("Inkling 2 Mini", RES / "curves/inkling-lr1e-4", PINK)])):
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
        for lab, d, c in models + extra:
            v, t = jl(d / "val_log.jsonl"), jl(d / "train_log.jsonl")
            z = summary(zs[lab], "val")["auc"]
            ax[0].plot([0] + [x["step"] for x in v], [z] + [x["auc"] for x in v], color=c, lw=2,
                       marker="o", ms=4, label=lab)
            s, l = np.array([x["step"] for x in t]), np.array([x["loss"] for x in t])
            k = max(1, len(l) // 30)
            m = np.convolve(l, np.ones(k) / k, mode="valid")
            sd = np.array([l[i:i + k].std() for i in range(len(l) - k + 1)])
            ax[1].plot(s[k - 1:], m, color=c, lw=1.8, label=lab)
            ax[1].fill_between(s[k - 1:], m - sd, m + sd, color=c, alpha=0.15, lw=0)
        ax[0].set_xlabel("training step"); ax[0].set_ylabel("validation AUC (step 0 = zero-shot)")
        ax[0].set_ylim(0.5, 1.0); ax[0].legend(frameon=False, loc="lower right")
        ax[1].set_xlabel("training step"); ax[1].set_ylabel("training loss (smoothed)")
        ax[1].set_ylim(bottom=0)
        fig.tight_layout()
        save(fig, name)


def models_auc_only():
    """Validation AUC panel of model_curves() alone, for the merged sweep + scaling slide."""
    zs = {"Qwen3.5-2B": "qwen3.5-2b-zeroshot", "Qwen3.5-4B": "qwen3.5-4b-zeroshot",
          "Qwen3.5-9B": "qwen3.5-9b-zeroshot"}
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for lab, d, c in [("Qwen3.5-2B", RES / "sweep/qwen3.5-2b-lora-r32-lr0.0001", GREEN),
                      ("Qwen3.5-4B", RES / "sweep/qwen3.5-4b-lora-r32-lr0.0001", PURPLE),
                      ("Qwen3.5-9B", RES / "sweep/qwen3.5-9b-lora-r32-lr0.0001", BLUE)]:
        v = jl(d / "val_log.jsonl")
        ax.plot([0] + [x["step"] for x in v], [summary(zs[lab], "val")["auc"]] + [x["auc"] for x in v],
                color=c, lw=2.2, marker="o", ms=4, label=lab)
    ax.set_xlabel("training step (step 0 = zero-shot)")
    ax.set_ylabel("validation AUC")
    ax.set_ylim(0.5, 1.0); ax.set_xlim(0, 615)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "models_val_auc_only.png")


def grpo_curves():
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for lab, d, c in (("Qwen3.5-2B", RES / "curves/grpo-2b", GREEN), ("Qwen3.5-9B", RES / "curves/grpo-9b", BLUE)):
        t, v = jl(d / "train_log.jsonl"), jl(d / "val_log.jsonl")
        r = np.array([x["reward"] for x in t]); k = 20
        m = np.convolve(r, np.ones(k) / k, mode="valid")
        sd = np.array([r[i:i + k].std() for i in range(len(r) - k + 1)]) / np.sqrt(k)
        xs = np.arange(k, len(r) + 1)
        ax[0].plot(xs, m, color=c, lw=2, label=lab)
        ax[0].fill_between(xs, m - 1.96 * sd, m + 1.96 * sd, color=c, alpha=0.15, lw=0)
        ax[1].plot([x["step"] for x in v], [x["auc"] for x in v], color=c, lw=2, marker="o", ms=5, label=lab)
    ax[0].set_xlabel("GRPO step (8 pairs × 8 sampled answers)")
    ax[0].set_ylabel("reward (share correct, 20-step mean)")
    ax[0].set_ylim(0.4, 1.0); ax[0].legend(frameon=False, loc="lower right")
    ax[1].set_xlabel("GRPO step"); ax[1].set_ylabel("validation AUC (SigComp val)")
    ax[1].set_ylim(0.6, 1.0); ax[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "grpo_curves.png")


def logos():
    for src, dst in (("logo_QwenLM.png", "logo_qwen_bw.png"),
                     ("logo_thinking-machines-lab.png", "logo_tml_bw.png")):
        im = Image.open(OUT / src).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        g = Image.alpha_composite(bg, im).convert("L").point(lambda v: 0 if v < 200 else 255)
        g.save(OUT / dst)
        print("wrote", OUT / dst)


if __name__ == "__main__":
    logos()
    pair_image("full_org/original_12_8.png", "full_org/original_12_18.png", "pair_genuine.png")
    pair_image("full_org/original_12_8.png", "full_forg/forgeries_12_5.png", "pair_forged.png")
    pair_image("full_org/original_35_5.png", "full_forg/forgeries_35_8.png", "grpo_ex_forged.png")
    pair_image("full_org/original_5_13.png", "full_org/original_5_19.png", "grpo_ex_genuine.png")
    raw_vs_clean()
    frontier_bars()
    cedar_final_bars(False)
    cedar_final_bars(True)
    sigcomp_bars()
    class_bars()
    sweep_curves()
    model_curves()
    models_auc_only()
    grpo_curves()
    triage_curves()
