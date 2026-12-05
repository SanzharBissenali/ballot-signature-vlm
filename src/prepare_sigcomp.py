"""Cross-dataset pairs from ICDAR SigComp 2011, Dutch offline test set.

Download sigComp2011-test.zip from the TC11 page (the zip password is the
acceptance of the SigComp 2011 disclaimer: research use only, cite Liwicki et
al. 2011, and do NOT show the images in publications or hand-outs), then
extract only the Dutch offline part into data/sigcomp_raw/:

  unzip -P "<password from the disclaimer>" sigComp2011-test.zip \
      "Testdata_SigComp2011/SigComp11-Offlinetestset/Dutch/*" -d data/sigcomp_raw

Layout: Reference(646)/<III>/NN_III.png are genuine reference signatures of
writer III; Questioned(1287)/<III>/NN_III.png are genuine and
NN_FFFFIII.png are skilled forgeries of III by forger FFFF (the extension is
.png or .PNG). 54 writers, 648 genuine and 639 forged questioned signatures.

Every questioned signature becomes one pair with a reference drawn at random
(fixed seed) from the same writer's references: 1,287 pairs, written to
data/pairs_sigcomp.jsonl in the CEDAR pair format, so
  python src/evaluate.py --split sigcomp [--adapter ...]
evaluates them.

Usage: python src/prepare_sigcomp.py
"""

import hashlib
import json
import random
from collections import Counter

from task import ROOT

SEED = 2011
BASE = ROOT / "data" / "sigcomp_raw" / "Testdata_SigComp2011" / "SigComp11-Offlinetestset" / "Dutch"


def pngs(d):
    return sorted(p for p in d.glob("*") if p.suffix.lower() == ".png")


def main() -> None:
    ref_dir = next(BASE.glob("Reference*"))
    q_dir = next(BASE.glob("Questioned*"))
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    rng = random.Random(SEED)
    pairs, ref_hashes = [], set()
    for wdir in sorted(d for d in q_dir.iterdir() if d.is_dir()):
        writer = wdir.name
        refs = pngs(ref_dir / writer)
        assert refs, f"no references for writer {writer}"
        ref_hashes |= {md5(r) for r in refs}
        for q in pngs(wdir):
            idx, who = q.stem.split("_")
            label = "genuine" if who == writer else "forged"
            assert label == "genuine" or (len(who) == 7 and who.endswith(writer)), q.name
            r = rng.choice(refs)
            pairs.append({"writer": writer, "ref": str(r.relative_to(ROOT)),
                          "query": str(q.relative_to(ROOT)), "label": label})
    dup = sum(md5(ROOT / p["query"]) in ref_hashes for p in pairs)
    assert dup == 0, f"{dup} questioned images are byte-identical to a reference"
    out = ROOT / "data" / "pairs_sigcomp.jsonl"
    out.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    print(f"{len(pairs)} pairs, {Counter(p['label'] for p in pairs)}, "
          f"{len({p['writer'] for p in pairs})} writers -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
