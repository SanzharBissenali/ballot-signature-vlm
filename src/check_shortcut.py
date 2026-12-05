"""Can genuine and forged CEDAR images be told apart without reading handwriting?

Trains simple classifiers on global image statistics (brightness, ink amount,
size) of single images from the train writers and tests on the test writers,
once on the raw scans and once after task.binarize_crop. A high score on raw
scans means the dataset leaks the label through how the images were made.

Result (2026-11-22): raw scans AUC 1.000 (genuine scans have a gray background,
forgeries a pure-white one); after binarize + crop AUC 0.59-0.65.

Usage: python src/check_shortcut.py
"""

import json
import random

import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from task import ROOT, binarize_crop

SEED = 13  # same writer shuffle as make_pairs.py


def stats(a: np.ndarray) -> list:
    a = a.astype(np.float32)
    h, w = a.shape
    return [a.mean(), a.std(), np.median(a), np.percentile(a, 5), (a < 128).mean(),
            (a > 250).mean(), w, h, w / h]


def main() -> None:
    man = json.loads((ROOT / "data" / "cedar_manifest.json").read_text())
    writers = sorted(man, key=int)
    random.Random(SEED).shuffle(writers)
    test_writers = set(writers[40:])

    for variant in ("raw scans", "binarized + cropped"):
        X, y, is_test = [], [], []
        for w, entry in man.items():
            for kind, label in (("genuine", 1), ("forgery", 0)):
                for p in entry[kind]:
                    a = np.asarray(Image.open(ROOT / p).convert("L"))
                    X.append(stats(a if variant == "raw scans" else binarize_crop(a)))
                    y.append(label)
                    is_test.append(w in test_writers)
        X, y, te = np.array(X), np.array(y), np.array(is_test)
        for name, clf in (("logistic", LogisticRegression(max_iter=5000)),
                          ("boosted trees", GradientBoostingClassifier())):
            clf.fit(X[~te], y[~te])
            s = clf.predict_proba(X[te])[:, 1]
            print(f"{variant:20s} {name:14s} test-writer AUC {roc_auc_score(y[te], s):.3f} "
                  f"acc {((s > 0.5) == y[te]).mean():.3f}")


if __name__ == "__main__":
    main()
