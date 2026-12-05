"""Writer-disjoint split of SigComp 2011 Dutch for in-domain training (GRPO, 2026-11-26).

Until now SigComp was evaluation only (src/prepare_sigcomp.py, all 54 writers).
To train on it, the 54 writers are split once, with a fixed seed:
  train 30 writers  RL / continued-SFT training pairs, drawn fresh each step
  val    8 writers  learning curves, threshold
  test  16 writers  the comparison, touched once per system

The val and test pairs are the existing SigComp pairs of those writers (same
references), so every system already scored on SigComp can be re-scored on
them without running anything again.

Writes
  data/sigcomp_splits.json      {"train": [...], "val": [...], "test": [...]}
  data/sigcomp_manifest.json    writer -> {"reference": [...], "genuine": [...],
                                 "forgery": [...]}  (genuine/forgery = questioned)
  data/pairs_sigcomp_val.jsonl, data/pairs_sigcomp_test.jsonl

Usage: python src/split_sigcomp.py   (after src/prepare_sigcomp.py)
"""

import json
import random
from collections import Counter

from prepare_sigcomp import BASE, pngs
from task import ROOT, load_pairs

SEED = 26
N_TRAIN, N_VAL = 30, 8


def main() -> None:
    pairs = load_pairs("sigcomp")
    writers = sorted({p["writer"] for p in pairs})
    assert len(writers) == 54, len(writers)
    order = list(writers)
    random.Random(SEED).shuffle(order)
    splits = {"train": sorted(order[:N_TRAIN]), "val": sorted(order[N_TRAIN:N_TRAIN + N_VAL]),
              "test": sorted(order[N_TRAIN + N_VAL:])}

    ref_dir, q_dir = next(BASE.glob("Reference*")), next(BASE.glob("Questioned*"))
    rel = lambda p: str(p.relative_to(ROOT))
    manifest = {}
    for w in writers:
        qs = pngs(q_dir / w)
        manifest[w] = {
            "reference": [rel(p) for p in pngs(ref_dir / w)],
            "genuine": [rel(p) for p in qs if p.stem.split("_")[1] == w],
            "forgery": [rel(p) for p in qs if p.stem.split("_")[1] != w],
        }
    # the manifest must describe exactly the evaluation pairs' queries
    assert sorted(q for m in manifest.values() for q in m["genuine"] + m["forgery"]) == \
        sorted(p["query"] for p in pairs)

    (ROOT / "data" / "sigcomp_splits.json").write_text(json.dumps(splits, indent=1) + "\n")
    (ROOT / "data" / "sigcomp_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for name in ("val", "test"):
        sub = [p for p in pairs if p["writer"] in set(splits[name])]
        (ROOT / "data" / f"pairs_sigcomp_{name}.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in sub))
    for name, ws in splits.items():
        m = [manifest[w] for w in ws]
        lab = Counter(p["label"] for p in pairs if p["writer"] in set(ws))
        print(f"{name:5s} {len(ws):2d} writers  refs {sum(len(x['reference']) for x in m):4d}  "
              f"questioned genuine {lab['genuine']:3d} forged {lab['forged']:3d}")


if __name__ == "__main__":
    main()
