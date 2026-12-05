"""Verification metrics shared by the Qwen and API-baseline evaluations.

Positive class = genuine. A pair is accepted (called genuine) when
p_genuine >= threshold.
  FRR (false rejection rate)  = genuine called forged -> valid ballot rejected
  FAR (false acceptance rate) = forged called genuine -> forgery accepted
  EER = the operating point where FAR == FRR (standard in signature work)
"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _arrays(preds: list) -> tuple[np.ndarray, np.ndarray]:
    y = np.array([p["label"] == "genuine" for p in preds], dtype=int)
    s = np.array([p["p_genuine"] for p in preds], dtype=float)
    return y, s


def rates_at(preds: list, threshold: float) -> dict:
    y, s = _arrays(preds)
    accept = s >= threshold
    n_gen, n_forg = max(y.sum(), 1), max((1 - y).sum(), 1)
    return {
        "accuracy": float((accept == y.astype(bool)).mean()),
        "frr_valid_rejected": float((~accept & (y == 1)).sum() / n_gen),
        "far_forgery_accepted": float((accept & (y == 0)).sum() / n_forg),
    }


def eer(preds: list) -> tuple[float, float]:
    """Return (EER, threshold at which it is reached)."""
    y, s = _arrays(preds)
    far, tpr, thr = roc_curve(y, s)
    frr = 1 - tpr
    i = int(np.nanargmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(min(thr[i], 1.0))


def summarize(preds: list, threshold: float = 0.5) -> dict:
    y, s = _arrays(preds)
    out = {"n_pairs": len(preds), "threshold": round(threshold, 4)}
    out.update({k: round(v, 4) for k, v in rates_at(preds, threshold).items()})
    if len(set(y)) == 2:
        e, t = eer(preds)
        out["auc"] = round(float(roc_auc_score(y, s)), 4)
        out["eer"] = round(e, 4)
        out["eer_threshold"] = round(t, 4)
    out["pred_genuine_rate"] = round(float((s >= threshold).mean()), 4)
    return out


def bootstrap_ci(preds: list, threshold: float = 0.5, n_boot: int = 2000,
                 seed: int = 0) -> dict:
    """95% confidence intervals by resampling *writers* with replacement.

    Pairs from the same writer are not independent (same hand, same forger),
    so resampling individual pairs would make the intervals too narrow. Each
    bootstrap replicate draws as many writers as the split has, with
    replacement, and recomputes every metric on all of their pairs.
    """
    by_writer: dict = {}
    for p in preds:
        by_writer.setdefault(p["writer"], []).append(p)
    writers = sorted(by_writer)
    rng = np.random.default_rng(seed)
    keys = ("accuracy", "frr_valid_rejected", "far_forgery_accepted", "auc", "eer")
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        draw = [p for w in rng.choice(writers, size=len(writers)) for p in by_writer[w]]
        y, _ = _arrays(draw)
        if len(set(y)) < 2:
            continue
        r = rates_at(draw, threshold)
        r["auc"] = float(roc_auc_score(*_arrays(draw)))
        r["eer"] = eer(draw)[0]
        for k in keys:
            samples[k].append(r[k])
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in samples.items()}
