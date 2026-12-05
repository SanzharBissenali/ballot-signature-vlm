"""Writer-disjoint splits and fixed (reference, query, label) pairs.

The verification task mirrors ballot review: given a known-genuine reference
signature for a voter and a questioned signature, decide genuine vs forged.

  positive pair: (genuine_i, genuine_j), i != j, same writer -> label "genuine"
  negative pair: (genuine_i, forgery_j) of the same writer     -> label "forged"
                 (skilled forgeries -- the hard, realistic case)
Within a writer every listed pair is distinct.

Splits are writer-disjoint: 30 train / 10 val / 15 test writers. The writer
order comes from one shuffle (seed 13), so the 15 test writers are the same
ones as in the progress report. Each split then samples its pairs with its own
random generator, so changing one split's size never changes another's pairs.

Outputs:
  data/splits.json        writer ids per split (training samples fresh pairs
                          from the train writers; see train_lora.py)
  data/pairs_{split}.jsonl  fixed pairs for val and test (and a fixed train
                          list, used only with train_lora.py --pairs fixed)

Usage: python src/make_pairs.py [--pairs-per-writer 24]
"""

import argparse
import json
import random

from task import ROOT, sample_pair

DATA = ROOT / "data"
SEED = 13
SPLIT_SIZES = {"train": 30, "val": 10, "test": 15}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-per-writer", type=int, default=24,
                    help="half genuine, half forged")
    args = ap.parse_args()

    manifest = json.loads((DATA / "cedar_manifest.json").read_text())
    writers = sorted(manifest.keys(), key=int)
    random.Random(SEED).shuffle(writers)

    splits, start = {}, 0
    for name, size in SPLIT_SIZES.items():
        splits[name] = writers[start : start + size]
        start += size
    (DATA / "splits.json").write_text(json.dumps(splits, indent=1) + "\n")

    for name, split_writers in splits.items():
        rng = random.Random(f"{SEED}:{name}")
        rows = []
        for w in split_writers:
            # distinct pairs within a writer: no pair is counted twice
            seen = set()
            for label in ("genuine", "forged") * (args.pairs_per_writer // 2):
                while True:
                    pair = sample_pair(w, manifest[w], label, rng)
                    if (pair["ref"], pair["query"]) not in seen:
                        break
                seen.add((pair["ref"], pair["query"]))
                rows.append(pair)
        rng.shuffle(rows)
        out = DATA / f"pairs_{name}.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        n_pos = sum(r["label"] == "genuine" for r in rows)
        print(f"{name}: {len(rows)} pairs ({n_pos} genuine / {len(rows) - n_pos} forged) "
              f"from {len(split_writers)} writers -> {out}")


if __name__ == "__main__":
    main()
