"""Paired writer-bootstrap test of AUC differences between two systems.

Both systems are scored on the same test pairs, so each bootstrap replicate
resamples writers once and recomputes both AUCs on the same pairs. This is
tighter (and more correct) than checking whether two separate CIs overlap.

Usage: python src/paired_bootstrap.py <tag_a> <tag_b> [--split test]
Prints AUC(a) - AUC(b), its 95% CI, and the share of replicates with diff <= 0.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from results import RESULTS


def load(tag: str, split: str) -> dict:
    path = RESULTS / f"{tag}_{split}_preds.jsonl"
    return {(p["ref"], p["query"]): p for p in map(json.loads, path.open())}


def auc(preds: dict, keys: list) -> float:
    return roc_auc_score([preds[k]["label"] == "genuine" for k in keys],
                         [preds[k]["p_genuine"] for k in keys])


def paired_diff(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> tuple:
    keys = sorted(set(a) & set(b))
    assert len(keys) == len(a) == len(b), "systems were scored on different pairs"
    by_writer: dict = {}
    for k in keys:
        by_writer.setdefault(a[k]["writer"], []).append(k)
    writers = sorted(by_writer)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        ks = [k for w in rng.choice(writers, size=len(writers)) for k in by_writer[w]]
        diffs.append(auc(a, ks) - auc(b, ks))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return auc(a, keys) - auc(b, keys), lo, hi, float(np.mean(np.array(diffs) <= 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    d, lo, hi, p = paired_diff(load(args.a, args.split), load(args.b, args.split))
    print(f"AUC {args.a} - {args.b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  share(diff<=0)={p:.3f}")


if __name__ == "__main__":
    main()
