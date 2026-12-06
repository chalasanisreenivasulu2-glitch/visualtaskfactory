"""
Visual Task Factory: evaluation harness.

Runs one or more vision models over the dataset, scores each answer against the
stored ground truth, and writes per-task results plus accuracy breakdowns by
category, sub-type and difficulty.

Models are pluggable adapters:
  anthropic:<model-id>  Claude vision via the Messages API (needs ANTHROPIC_API_KEY)
  oracle                answers from the stored ground truth (pipeline self-test only,
                        NOT a model result)

Usage:
    export ANTHROPIC_API_KEY=...
    python eval_tasks.py --dataset dataset/ --models anthropic:claude-haiku-5-5 --out results/
    python eval_tasks.py --dataset dataset/ --models oracle --out results_selftest/

Scoring is exact match after normalization (case, punctuation, whitespace).
Integer answers are read as the first integer in the response; yes/no answers
as the first yes/no token. Responses that cannot be parsed score as wrong.
"""

import argparse
import base64
import csv
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path


# ---------- answer parsing and scoring --------------------------------------

FULL_MONTH = {"Jan": "January", "Feb": "February", "Mar": "March", "Apr": "April", "Jun": "June",
              "Jul": "July", "Aug": "August", "Sep": "September", "Oct": "October",
              "Nov": "November", "Dec": "December"}


def normalize_label(text):
    """Lowercase, drop punctuation, collapse whitespace."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def parse_number(text):
    """The answer a reply gives: a bold number if there is one, else the number
    after 'is', 'about', 'answer', 'total' or '=', else the last number."""
    bold = re.findall(r"\*\*\s*(-?\d+)\s*\*\*", text)
    if bold:
        return bold[0]
    m = re.search(r"(?:total|answer|difference|is|about|=)\D{0,12}?(-?\d+)", text.lower())
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else None


def parse_answer(task, response):
    """Turn a free-text model response into the task's answer format."""
    if response is None:
        return None
    cat, sub = task["category"], task["subtype"]
    text = response.strip()
    if task.get("label_set"):
        # Business tasks carry their own label vocabulary.
        if sub in ("value_of", "difference"):
            return parse_number(text)
        hits = [lab for lab in task["label_set"]
                if re.search(rf"\b(?:{re.escape(lab)}|{re.escape(FULL_MONTH.get(lab, lab))})\b", text, re.I)]
        return hits[0] if len(hits) == 1 else (hits[0] if hits else None)
    if cat in ("presence", "spatial"):
        m = re.search(r"\b(yes|no)\b", text.lower())
        return m.group(1) if m else None
    if cat == "shape_count" or (cat == "bar_chart" and sub == "value_of"):
        m = re.search(r"(?:total|answer|=)\D{0,10}(-?\d+)", text.lower())
        if m:
            return m.group(1)
        nums = re.findall(r"-?\d+", text)
        return nums[-1] if nums else None
    if cat == "bar_chart" and sub == "tallest":
        m = re.search(r"\bitem\s+([a-g])\b", text.lower()) or re.search(r"\b([a-g])\b", text.lower())
        return f"Item {m.group(1).upper()}" if m else None
    if cat == "pie_chart":
        m = re.search(r"\bsegment\s+([a-g])\b", text.lower()) or re.search(r"\b([a-g])\b", text.lower())
        return f"Segment {m.group(1).upper()}" if m else None
    if cat == "line_chart":
        m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", text.lower())
        return m.group(1).capitalize() if m else None
    return text


def is_correct(task, parsed):
    if parsed is None:
        return False
    return normalize_label(str(parsed)) == normalize_label(str(task["answer"]))


# ---------- model adapters --------------------------------------------------

def image_b64(path):
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("ascii")


def ask_anthropic(model_id, image_path, question, retries=2):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    body = {
        "model": model_id,
        "max_tokens": 2048,  # Haiku 5.5 thinks before answering; 50 caused blank replies
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": image_b64(image_path)}},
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
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def ask_oracle(task):
    """Self-test adapter: returns the stored answer. Scores 100% by construction,
    which verifies the harness and scorer, not any model."""
    return task["answer"]


def get_adapter(spec):
    if spec == "oracle":
        return "oracle", None
    if spec.startswith("anthropic:"):
        return "anthropic", spec.split(":", 1)[1]
    raise ValueError(f"unknown model spec: {spec}")


# ---------- driver ----------------------------------------------------------

def evaluate(model_spec, tasks, dataset_dir):
    kind, model_id = get_adapter(model_spec)
    rows = []
    for n, task in enumerate(tasks, start=1):
        print(f"  [{n}/{len(tasks)}] {task['id']}", flush=True)
        image_path = dataset_dir / task["image"]
        try:
            if kind == "oracle":
                raw = ask_oracle(task)
            else:
                raw = ask_anthropic(model_id, image_path, task["question"])
            error = None
        except Exception as e:  # keep going; record the failure
            raw, error = None, str(e)
        parsed = parse_answer(task, raw)
        rows.append({
            "model": model_spec,
            "id": task["id"],
            "category": task["category"],
            "subtype": task["subtype"],
            "difficulty": task["difficulty"],
            "question": task["question"],
            "stored_answer": task["answer"],
            "raw_response": raw,
            "parsed_answer": parsed,
            "correct": is_correct(task, parsed),
            "error": error,
        })
    return rows


def accuracy_table(rows, key_fn):
    buckets = defaultdict(lambda: [0, 0])
    for r in rows:
        k = key_fn(r)
        buckets[k][0] += int(r["correct"])
        buckets[k][1] += 1
    return {k: {"correct": c, "total": t, "accuracy": round(c / t, 3) if t else None}
            for k, (c, t) in sorted(buckets.items())}


def summarize(rows):
    return {
        "overall": accuracy_table(rows, lambda r: "all"),
        "by_category": accuracy_table(rows, lambda r: r["category"]),
        "by_category_subtype": accuracy_table(rows, lambda r: f"{r['category']}/{r['subtype']}"),
        "by_difficulty": accuracy_table(rows, lambda r: r["difficulty"]),
        "api_errors": sum(1 for r in rows if r["error"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", required=True, help="comma-separated model specs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="evaluate only the first N tasks (smoke test)")
    args = ap.parse_args()

    if any(m.strip().startswith("anthropic:") for m in args.models.split(",")):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set in this PowerShell window. "
                             'Run: $env:ANTHROPIC_API_KEY = "your-key-here"')

    dataset_dir = Path(args.dataset)
    with open(dataset_dir / "tasks.json", encoding="utf-8") as f:
        manifest = json.load(f)
    tasks = manifest["tasks"][: args.limit] if args.limit else manifest["tasks"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"dataset_seed": manifest["seed"], "num_tasks": len(tasks), "models": {}}
    all_rows = []

    for spec in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"Evaluating {spec} on {len(tasks)} tasks...")
        rows = evaluate(spec, tasks, dataset_dir)
        all_rows.extend(rows)
        report["models"][spec] = summarize(rows)
        o = report["models"][spec]["overall"]["all"]
        print(f"  accuracy {o['accuracy']} ({o['correct']}/{o['total']}), "
              f"api errors: {report['models'][spec]['api_errors']}")

    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()) if all_rows else [])
        w.writeheader()
        w.writerows(all_rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f"Wrote {out_dir}/results.jsonl, results.csv, summary.json")


if __name__ == "__main__":
    main()