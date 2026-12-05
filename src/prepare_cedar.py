"""Extract the CEDAR signature dataset and write a per-writer manifest.

CEDAR layout after extraction:
  signatures/full_org/original_W_S.png   (writer W in 1..55, sample S in 1..24)
  signatures/full_forg/forgeries_W_S.png (skilled forgeries of writer W)

Usage: python src/prepare_cedar.py [--rar data/raw/signatures.rar]
"""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def extract(rar_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # macOS bsdtar reads RAR archives; no unrar dependency needed. A handful of
    # entries use a RAR filter libarchive can't parse — tolerate those (17 of
    # 2,640 images) rather than requiring a proprietary extractor.
    result = subprocess.run(
        ["tar", "-xf", str(rar_path), "-C", str(out_dir)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        skipped = result.stderr.count("Parsing filters is unsupported")
        print(f"warning: {skipped} archive entries could not be extracted")


def build_manifest(extracted: Path) -> dict:
    pat = re.compile(r"(original|forgeries)_(\d+)_(\d+)\.png$")
    writers: dict = defaultdict(lambda: {"genuine": [], "forgery": []})
    n_corrupt = 0
    for png in sorted(extracted.rglob("*.png")):
        m = pat.search(png.name)
        if not m:
            continue
        try:  # exclude partially-extracted files
            with Image.open(png) as im:
                im.load()
        except Exception:
            n_corrupt += 1
            continue
        kind, writer, _sample = m.group(1), int(m.group(2)), int(m.group(3))
        key = "genuine" if kind == "original" else "forgery"
        writers[writer][key].append(str(png.relative_to(ROOT)))
    if n_corrupt:
        print(f"excluded {n_corrupt} unreadable images")
    return dict(sorted(writers.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rar", default=str(DATA / "raw" / "signatures.rar"))
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()

    extracted = DATA / "cedar"
    if not args.skip_extract:
        extract(Path(args.rar), extracted)

    manifest = build_manifest(extracted)
    out = DATA / "cedar_manifest.json"
    out.write_text(json.dumps(manifest, indent=1))

    n_writers = len(manifest)
    n_gen = sum(len(v["genuine"]) for v in manifest.values())
    n_forg = sum(len(v["forgery"]) for v in manifest.values())
    print(f"writers={n_writers} genuine={n_gen} forgeries={n_forg} -> {out}")


if __name__ == "__main__":
    main()
