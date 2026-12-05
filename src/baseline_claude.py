"""Zero-shot Claude baseline, run through the Claude Code CLI (`claude -p`).

Uses the local Claude Code login (a Claude subscription), so no API key is
needed. Each pair is one headless call, locked down to behave like a plain
model call: custom system prompt, no tools, no settings/MCP/slash commands,
run from an empty directory so no CLAUDE.md or project memory is picked up.
Claude Code still adds ~650 tokens of fixed context of its own.

Both images are the same preprocessed PNGs the Qwen models see. Claude exposes
no token probabilities, so it returns {verdict, confidence} via --json-schema
and P(genuine) is derived from that (task.verbal_to_p_genuine).

Usage:
  python src/baseline_claude.py --split val --limit 4      # smoke test
  python src/baseline_claude.py --split val
  python src/baseline_claude.py --split test
"""

import argparse
import base64
import json
import subprocess
import tempfile

from results import run_parallel
from task import API_PROMPT, API_SCHEMA, load_pairs, png_bytes, verbal_to_p_genuine

SYSTEM = "You are a helpful assistant."  # mirrors Qwen2-VL's default system prompt


def image_block(rel_path: str) -> dict:
    data = base64.b64encode(png_bytes(rel_path)).decode()
    return {"type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": data}}


def make_ask(model: str, effort: str | None, workdir: str):
    cmd = [
        "claude", "-p", "--model", model,
        "--system-prompt", SYSTEM,
        "--tools", "", "--setting-sources", "", "--strict-mcp-config",
        "--disable-slash-commands", "--no-session-persistence",
        "--input-format", "stream-json", "--output-format", "stream-json",
        "--verbose", "--json-schema", json.dumps(API_SCHEMA),
    ]
    if effort:
        cmd += ["--effort", effort]

    def ask(pair: dict) -> dict:
        msg = {"type": "user", "message": {"role": "user", "content": [
            image_block(pair["ref"]), image_block(pair["query"]),
            {"type": "text", "text": API_PROMPT},
        ]}}
        r = subprocess.run(cmd, input=json.dumps(msg) + "\n", capture_output=True,
                           text=True, cwd=workdir, timeout=600)
        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        result = next((e for e in events if e.get("type") == "result"), None)
        if result is None or result.get("is_error") or not result.get("structured_output"):
            detail = (result or {}).get("result") or r.stderr[-300:]
            raise RuntimeError(f"claude call failed: {detail}")
        out = result["structured_output"]
        usage = result.get("usage", {})
        return {
            "verdict": out["verdict"],
            "confidence": out["confidence"],
            "p_genuine": verbal_to_p_genuine(out["verdict"], out["confidence"]),
            "thinking_tokens": usage.get("output_tokens_details", {}).get("thinking_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "seconds": result.get("duration_ms", 0) / 1000,
            "list_cost_usd": result.get("total_cost_usd"),
        }

    return ask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default=None,
                    help="low|medium|high|xhigh|max; omit for the model default")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    tag = args.tag or (args.model + (f"-{args.effort}" if args.effort else ""))
    pairs = load_pairs(args.split, args.limit)
    with tempfile.TemporaryDirectory() as workdir:
        summary = run_parallel(
            tag, args.split, pairs, make_ask(args.model, args.effort, workdir),
            meta={"model": args.model, "effort": args.effort or "default",
                  "via": "claude-code-cli (subscription)"},
            workers=args.workers,
        )
    if summary:
        print(f"{tag}: acc={summary['accuracy']} auc={summary.get('auc')} "
              f"eer={summary.get('eer')}")


if __name__ == "__main__":
    main()
