"""
Diagnose blank model replies. Makes ONE API call for a task that came back
empty, and prints the raw response structure so we can see why no text was read.

Usage (PowerShell, from the project folder):
    python diagnose_blank.py --task bar_00004 --dataset dataset
"""

import argparse
import base64
import json
import os
import urllib.request
from pathlib import Path


def call(model, max_tokens, image_path, question):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit('Set the key first: $env:ANTHROPIC_API_KEY = "..."')
    with open(image_path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("ascii")
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                {"type": "text", "text": question + " Reply with only the answer."},
            ],
        }],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json", "x-api-key": key,
                 "anthropic-version": "2023-06-01"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--model", default="claude-haiku-5-5")
    args = ap.parse_args()

    manifest = json.load(open(Path(args.dataset) / "tasks.json", encoding="utf-8"))
    task = next(t for t in manifest["tasks"] if t["id"] == args.task)
    image = Path(args.dataset) / task["image"]

    for max_tokens in (50, 500):
        print(f"\n===== max_tokens={max_tokens} =====")
        resp = call(args.model, max_tokens, image, task["question"])
        print("stop_reason:", resp.get("stop_reason"))
        print("content block types:", [b.get("type") for b in resp.get("content", [])])
        print("usage:", resp.get("usage"))
        print("full response:")
        print(json.dumps(resp, indent=2)[:2000])


if __name__ == "__main__":
    main()