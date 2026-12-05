"""Zero-shot OpenAI (GPT-6 family) baseline via the Responses API.

Needs OPENAI_API_KEY, from the environment or a gitignored .env file in the
repo root (a line `OPENAI_API_KEY=...`). Same images, same task text and the
same {verdict, confidence} answer format as the Claude baseline, enforced with
a strict JSON schema. P(genuine) is derived from the stated confidence.

Usage:
  python src/baseline_openai.py --model gpt-6-luna --split val --limit 4   # smoke
  python src/baseline_openai.py --model gpt-6-luna --split val
  python src/baseline_openai.py --model gpt-6-luna --split test
"""

import argparse
import base64
import json
import os
import time

from openai import OpenAI

from results import run_parallel
from task import (API_PROMPT, API_SCHEMA, ROOT, load_pairs, png_bytes,
                  verbal_to_p_genuine)

SYSTEM = "You are a helpful assistant."  # same as the Claude baseline

# Strict mode is the most portable without numeric bounds; the confidence is
# clamped to [0, 100] in verbal_to_p_genuine instead.
SCHEMA = json.loads(json.dumps(API_SCHEMA))
SCHEMA["properties"]["confidence"] = {"type": "integer"}


def load_dotenv() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def image_part(rel_path: str, detail: str) -> dict:
    data = base64.b64encode(png_bytes(rel_path)).decode()
    return {"type": "input_image", "image_url": f"data:image/png;base64,{data}",
            "detail": detail}


def make_ask(client: OpenAI, model: str, effort: str | None, detail: str):
    def ask(pair: dict) -> dict:
        kwargs = {}
        if effort:
            kwargs["reasoning"] = {"effort": effort}
        t0 = time.time()
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    image_part(pair["ref"], detail), image_part(pair["query"], detail),
                    {"type": "input_text", "text": API_PROMPT},
                ]},
            ],
            text={"format": {"type": "json_schema", "name": "signature_verdict",
                             "schema": SCHEMA, "strict": True}},
            store=False,
            **kwargs,
        )
        out = json.loads(resp.output_text)
        usage = resp.usage
        details = getattr(usage, "output_tokens_details", None)
        return {
            "verdict": out["verdict"],
            "confidence": out["confidence"],
            "p_genuine": verbal_to_p_genuine(out["verdict"], out["confidence"]),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "seconds": round(time.time() - t0, 3),
        }

    return ask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default=None,
                    help="none|minimal|low|medium|high|xhigh|max; omit for the model default")
    ap.add_argument("--detail", default="high", choices=["low", "high", "auto", "original"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    load_dotenv()
    client = OpenAI(max_retries=5)
    tag = args.tag or (args.model + (f"-{args.effort}" if args.effort else ""))
    summary = run_parallel(
        tag, args.split, load_pairs(args.split, args.limit),
        make_ask(client, args.model, args.effort, args.detail),
        meta={"model": args.model, "effort": args.effort or "default",
              "image_detail": args.detail, "via": "openai responses api"},
        workers=args.workers,
    )
    if summary:
        print(f"{tag}: acc={summary['accuracy']} auc={summary.get('auc')} "
              f"eer={summary.get('eer')}")


if __name__ == "__main__":
    main()
