"""Resumable prediction files and summary reports, shared by every evaluator.

results/<tag>_<split>_preds.jsonl  one line per pair, appended as it is scored
results/<tag>_<split>.json         metrics summary
"""

import json

from metrics import bootstrap_ci, summarize
from task import ROOT

RESULTS = ROOT / "results"


def preds_path(tag: str, split: str):
    RESULTS.mkdir(exist_ok=True)
    return RESULTS / f"{tag}_{split}_preds.jsonl"


def load_resumable(path, pairs: list) -> list:
    """Predictions already on disk; refuses to mix in a different pair list."""
    if not path.exists():
        return []
    preds = [json.loads(line) for line in path.read_text().splitlines()]
    for p, q in zip(preds, pairs):
        if (p["ref"], p["query"]) != (q["ref"], q["query"]):
            raise SystemExit(f"{path} was made from different pairs; "
                             "delete it or use another --tag")
    return preds


def report(preds: list, tag: str, split: str, meta: dict) -> dict:
    """Write the summary. Test runs are also scored at the val EER threshold
    of the same tag, if val was run first: a threshold chosen without test.
    (For sigcomp_test that is sigcomp_val, otherwise CEDAR val.)"""
    summary = {"tag": tag, "split": split, **meta, **summarize(preds),
               "ci95_writer_bootstrap": bootstrap_ci(preds, 0.5)}
    # sigcomp_test uses the sigcomp_val threshold; every other split the CEDAR val one
    val_split = split[:-len("test")] + "val" if split.endswith("_test") else "val"
    val_path = RESULTS / f"{tag}_{val_split}.json"
    if split != val_split and val_path.exists():
        t = json.loads(val_path.read_text())["eer_threshold"]
        summary["at_val_eer_threshold"] = {**summarize(preds, t),
                                           "ci95_writer_bootstrap": bootstrap_ci(preds, t)}
    out = RESULTS / f"{tag}_{split}.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")
    return summary


def run_parallel(tag: str, split: str, pairs: list, ask, meta: dict,
                 workers: int = 4) -> dict | None:
    """Score pairs concurrently with ask(pair) -> dict containing p_genuine.

    For API baselines, where calls are slow but independent. Each finished pair
    is appended with its index, so an interrupted run resumes; pairs whose call
    failed are simply left out and retried on the next run.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from tqdm import tqdm

    path = preds_path(tag, split)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            p = json.loads(line)
            q = pairs[p["idx"]] if p["idx"] < len(pairs) else None
            if q is None or (p["ref"], p["query"]) != (q["ref"], q["query"]):
                raise SystemExit(f"{path} was made from different pairs")
            done[p["idx"]] = p
    todo = [i for i in range(len(pairs)) if i not in done]
    print(f"tag={tag} split={split} pairs={len(pairs)} done={len(done)} todo={len(todo)}")

    failures = []
    with path.open("a") as f, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(ask, pairs[i]): i for i in todo}
        for fut in tqdm(as_completed(futures), total=len(futures)):
            i = futures[fut]
            try:
                out = fut.result()
            except Exception as e:  # noqa: BLE001 -- logged, retried next run
                failures.append((i, repr(e)[:200]))
                continue
            row = {"idx": i, **pairs[i], **out,
                   "pred": "genuine" if out["p_genuine"] >= 0.5 else "forged"}
            done[i] = row
            f.write(json.dumps(row) + "\n")
            f.flush()

    if failures:
        print(f"{len(failures)} calls failed (rerun to retry); first: {failures[0]}")
    if len(done) < len(pairs):
        print(f"incomplete: {len(done)}/{len(pairs)} pairs scored; no summary written")
        return None
    preds = [done[i] for i in range(len(pairs))]
    return report(preds, tag, split, meta)
