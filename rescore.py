"""
Rescore saved model replies with the current parser. No API calls are made.

Usage (PowerShell):
    python rescore.py --dataset dataset_business --results results_business_sonnet results_business_opus results_business_haiku
"""
import argparse
import csv
import json
from pathlib import Path

from eval_tasks import parse_answer, is_correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--tolerances", help="JSON of per-task tolerances for numeric answers")
    args = ap.parse_args()
    tols = json.load(open(args.tolerances)) if args.tolerances else {}
    tasks = {t["id"]: t for t in json.load(open(Path(args.dataset) / "tasks.json", encoding="utf-8"))["tasks"]}
    for folder in args.results:
        rows = list(csv.DictReader(open(Path(folder) / "results.csv", encoding="utf-8")))
        changed, correct = [], 0
        for r in rows:
            task = tasks[r["id"]]
            parsed = parse_answer(task, r["raw_response"])
            ok = is_correct(task, parsed)
            correct += ok
            if str(ok) != r["correct"]:
                changed.append((r["id"], r["stored_answer"], parsed, r["raw_response"][:50]))
        print(f"{folder}: strict {correct}/{len(rows)} = {correct/len(rows):.1%}")
        if tols:
            tolerant = 0
            for r in rows:
                task = tasks[r["id"]]
                parsed = parse_answer(task, r["raw_response"])
                ok = is_correct(task, parsed)
                if not ok and r["id"] in tols and parsed is not None:
                    try:
                        ok = abs(float(parsed) - float(task["answer"])) <= tols[r["id"]]
                    except ValueError:
                        ok = False
                tolerant += ok
            print(f"   within one chart pixel: {tolerant}/{len(rows)} = {tolerant/len(rows):.1%}")
        for c in changed:
            print(f"   changed: {c}")
        # Misses remaining after rescoring
    print("done")


if __name__ == "__main__":
    main()