"""Collect every results/<tag>_test.json into one markdown table.

Two rows per system: its own decision threshold (0.5; for API models, their
stated verdict) and the threshold chosen on val (val EER). Each cell is the
point estimate with the writer-bootstrap 95% CI.

Usage: python src/results_table.py
"""

import json

from results import RESULTS


def cell(summary: dict, key: str) -> str:
    v = summary.get(key)
    if v is None:
        return "—"
    ci = summary.get("ci95_writer_bootstrap", {}).get(key)
    return f"{v:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else f"{v:.3f}"


def main() -> None:
    keys = ("accuracy", "frr_valid_rejected", "far_forgery_accepted", "auc", "eer")
    print("| System | Threshold | Accuracy | FRR | FAR | AUC | EER |")
    print("|---|---|---|---|---|---|---|")
    for path in sorted(RESULTS.glob("*_test.json")):
        s = json.loads(path.read_text())
        rows = [("0.5", s)]
        if "at_val_eer_threshold" in s:
            v = s["at_val_eer_threshold"]
            rows.append((f"val EER ({v['threshold']:.2f})", v))
        for label, r in rows:
            print(f"| {s['tag']} | {label} | " + " | ".join(cell(r, k) for k in keys) + " |")


if __name__ == "__main__":
    main()
