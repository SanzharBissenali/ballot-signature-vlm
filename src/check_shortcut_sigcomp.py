"""Shortcut check for the SigComp 2011 Dutch pairs (data/pairs_sigcomp.jsonl).

Same question as check_shortcut.py for CEDAR: can genuine and forged pairs be
told apart from how the images were made, without reading handwriting? In
SigComp the genuine questioned files are .png and the references and forgeries
.PNG, so they may have been scanned or saved differently.

Features: global statistics of the query image alone, and of the pair (ref,
query, query - ref), once on the raw scans (with colour) and once on the model
input (task.load_image: binarized, cropped, downscaled). Simple classifiers,
5-fold cross-validation grouped by writer. AUC near 0.5 = no shortcut.

Usage: python src/check_shortcut_sigcomp.py [split]   (default sigcomp; e.g. test
for the same pair-level check on CEDAR test pairs)
"""

import json
import sys

import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from task import ROOT, load_image, otsu_threshold


def feats(rgb: np.ndarray) -> list:
    rgb = rgb.astype(np.float32)
    g = rgb.mean(axis=2)
    ink = g <= otsu_threshold(g.astype(np.uint8))
    h, w = g.shape
    bg, fg = rgb[~ink], rgb[ink] if ink.any() else rgb[:1]
    # stroke width proxy: ink pixels per ink-boundary pixel
    edge = ink & ~(np.roll(ink, 1, 0) & np.roll(ink, -1, 0) & np.roll(ink, 1, 1) & np.roll(ink, -1, 1))
    return [g.mean(), g.std(), np.percentile(g, 5), ink.mean(), (g > 250).mean(), w, h, w / h,
            *bg.mean(0), *bg.std(0), *fg.mean(0), *fg.std(0), ink.sum() / max(edge.sum(), 1)]


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "sigcomp"
    pairs = [json.loads(l) for l in (ROOT / "data" / f"pairs_{split}.jsonl").open()]
    y = np.array([p["label"] == "genuine" for p in pairs], dtype=int)
    groups = np.array([p["writer"] for p in pairs])
    cache = {}

    def f(path, variant):
        k = (path, variant)
        if k not in cache:
            im = Image.open(ROOT / path).convert("RGB") if variant == "raw" else load_image(path)
            cache[k] = np.array(feats(np.asarray(im)))
        return cache[k]

    for variant in ("raw", "model input"):
        Q = np.array([f(p["query"], variant) for p in pairs])
        R = np.array([f(p["ref"], variant) for p in pairs])
        for fname, X in (("query only", Q), ("pair", np.hstack([R, Q, Q - R]))):
            for cname, make in (("logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
                                ("boosted trees", lambda: GradientBoostingClassifier(random_state=0))):
                s = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, groups):
                    s[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                print(f"{variant:12s} {fname:10s} {cname:14s} writer-CV AUC {roc_auc_score(y, s):.3f}")


if __name__ == "__main__":
    main()
