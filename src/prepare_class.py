"""Turn photos of filled class-collection sheets into evaluation pairs.

The sheet (PS101-signature-collection-A4.pdf) has four full-width boxes
stacked vertically:
  A  the writer's reference signature
  B  the writer's second reference signature
  C  a neighbor's imitation of A or B
  D  another student's imitation of A or B

Each sheet is self-contained: A,B are genuine for that writer and C,D are
skilled forgeries of that writer, so pairs never cross sheets:
  genuine: (A,B) and (B,A)        forged: (A,C) (A,D) (B,C) (B,D)

Usage:
  put one photo per sheet in data/class_photos/ (any names; sorted order
  becomes W01, W02, ... unless the filename stem is already W<number>), then
    python src/prepare_class.py
  crops land in data/class/, pairs in data/pairs_class.jsonl, and
    python src/evaluate.py --split class --adapter runs/lora
  evaluates them. Photos should be flat-on; mild skew and shadows are fine.
  Signature images stay under data/, which is gitignored.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BOX_LABELS = "ABCD"


def find_boxes(gray):
    """Return the four signature boxes as 4x2 corner arrays, top to bottom."""
    h, w = gray.shape
    scale = 1200 / w
    small = cv2.resize(gray, (1200, int(h * scale)))
    thr = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    thr = cv2.dilate(thr, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(thr, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    area_img = small.shape[0] * small.shape[1]
    quads = []
    for c in contours:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            # A faintly printed border can have gaps, leaving an open outline.
            # If it still spans most of the page width, take its bounding
            # rectangle as the box.
            rect = cv2.minAreaRect(c)
            if max(rect[1]) < 0.6 * small.shape[1]:
                continue
            approx = cv2.boxPoints(rect).reshape(4, 1, 2)
        area = cv2.contourArea(approx)
        if not 0.03 * area_img < area < 0.25 * area_img:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(approx)
        if min(rw, rh) == 0:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        if not 2.0 < aspect < 6.0:  # the sheet's boxes are wide and shallow
            continue
        quads.append((area, approx.reshape(4, 2).astype(np.float32)))

    # The border line yields an inner and an outer contour; keep one per box.
    quads.sort(key=lambda q: -q[0])
    kept = []
    for area, quad in quads:
        center = quad.mean(axis=0)
        if any(np.linalg.norm(center - k.mean(axis=0)) < 40 for k in kept):
            continue
        kept.append(quad)
    kept = kept[:4]
    kept.sort(key=lambda q: q.mean(axis=0)[1])
    return [q / scale for q in kept]


def order_corners(quad):
    s = quad.sum(axis=1)
    d = np.diff(quad, axis=1).ravel()
    return np.array(
        [quad[s.argmin()], quad[d.argmin()], quad[s.argmax()], quad[d.argmax()]],
        dtype=np.float32,
    )  # tl, tr, br, bl


def crop_box(gray, quad, inset=0.01):
    tl, tr, br, bl = order_corners(quad)
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), dst)
    warped = cv2.warpPerspective(gray, M, (w, h))
    # a small inset only: some students signed on the border line itself
    dx, dy = int(w * inset), int(h * inset)
    warped = warped[dy : h - dy, dx : w - dx]
    # flatten uneven phone-photo lighting: divide by a heavily blurred copy
    bg = cv2.medianBlur(warped, 51).astype(np.float32)
    flat = np.clip(warped.astype(np.float32) / np.maximum(bg, 1) * 230, 0, 255)
    flat = flat.astype(np.uint8)
    # erase what is left of the printed border: straight ink runs spanning
    # a third of the box anywhere, or a tenth of it near an edge (the scan
    # bends the paper slightly, so the border is not one straight run)
    hh, ww = flat.shape
    ink = (flat < 200).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, ww // 3), np.uint8))
    lines |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((hh // 3, 1), np.uint8))
    near = np.zeros_like(ink)
    by, bx = int(hh * 0.07), int(ww * 0.03)
    near[:by], near[-by:], near[:, :bx], near[:, -bx:] = 1, 1, 1, 1
    edge = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, ww // 10), np.uint8))
    edge |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((hh // 10, 1), np.uint8))
    lines |= edge & near
    lines = cv2.dilate(lines, np.ones((7, 7), np.uint8))
    flat[lines > 0] = 230
    # slivers of border along the very edge, and scan noise: load_image crops
    # to the ink's bounding box, so a single stray pixel would otherwise stretch
    # the model's input to the whole box (pen dots are 40+ pixels at this scale)
    flat[:6], flat[-6:], flat[:, :6], flat[:, -6:] = 230, 230, 230, 230
    n, lab, stats, _ = cv2.connectedComponentsWithStats((flat < 200).astype(np.uint8), 8)
    area = stats[:, cv2.CC_STAT_AREA].copy()
    area[0] = 0  # label 0 is the background
    x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    cw, ch = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    # border slivers: flat runs (<= 8 px thick, 5x longer) in the outer tenth
    sliver = (((ch <= 8) & (cw >= 5 * ch) & ((y < 0.1 * hh) | (y + ch > 0.9 * hh)))
              | ((cw <= 8) & (ch >= 5 * cw) & ((x < 0.05 * ww) | (x + cw > 0.95 * ww))))
    drop = (area > 0) & ((area < 20) | sliver)
    # small marks (< 80 px) far from every stroke are specks, not pen dots
    big = np.isin(lab, np.nonzero((area >= 80) & ~drop)[0]).astype(np.uint8)
    nearby = cv2.dilate(big, np.ones((121, 121), np.uint8))
    for i in np.nonzero((area >= 20) & (area < 80) & ~drop)[0]:
        if not nearby[lab == i].any():
            drop[i] = True
    flat[np.isin(lab, np.nonzero(drop)[0])] = 230
    return flat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default=str(ROOT / "data" / "class_photos"))
    ap.add_argument("--out", default=str(ROOT / "data" / "class"))
    args = ap.parse_args()

    photos = sorted(
        p for p in Path(args.photos).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic", ".tiff"}
    )
    if not photos:
        sys.exit(f"no photos found in {args.photos}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = []
    failed = []
    for i, photo in enumerate(photos, start=1):
        writer = photo.stem if photo.stem.upper().startswith("W") and photo.stem[1:].isdigit() else f"W{i:02d}"
        img = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
        if img is None:
            failed.append(f"{photo.name}: unreadable (HEIC needs converting: "
                          f"sips -s format jpeg in.heic --out out.jpg)")
            continue
        boxes = find_boxes(img)
        if len(boxes) != 4:
            failed.append(f"{photo.name}: found {len(boxes)} boxes, need 4 "
                          "(retake flat-on, or crop the page edges away)")
            continue
        rel = {}
        for label, quad in zip(BOX_LABELS, boxes):
            crop = crop_box(img, quad)
            path = out_dir / f"{writer}_{label}.png"
            cv2.imwrite(str(path), crop)
            rel[label] = (
                str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            )
        for ref, query, label in [
            ("A", "B", "genuine"), ("B", "A", "genuine"),
            ("A", "C", "forged"), ("A", "D", "forged"),
            ("B", "C", "forged"), ("B", "D", "forged"),
        ]:
            pairs.append({"writer": writer, "ref": rel[ref], "query": rel[query], "label": label})
        print(f"{photo.name} -> {writer} (4 boxes)")

    pairs_path = ROOT / "data" / "pairs_class.jsonl"
    pairs_path.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    n_gen = sum(p["label"] == "genuine" for p in pairs)
    print(f"\nwrote {pairs_path}: {len(pairs)} pairs "
          f"({n_gen} genuine, {len(pairs) - n_gen} forged) "
          f"from {len(pairs) // 6} sheets")
    if failed:
        print("\nNEEDS ATTENTION:")
        for f in failed:
            print(f"  {f}")


if __name__ == "__main__":
    main()
