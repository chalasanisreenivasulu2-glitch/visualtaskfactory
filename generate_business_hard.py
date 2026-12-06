"""
Visual Task Factory (harder business charts).

Adds the difficulty that real dashboards have and the first business set lacked:
  - dense_bar:   8 regions, where the top two values differ by only 3-5%
                 (near-tie), and two-step questions that need two bars read
                 and subtracted
  - dense_line:  12 months, where the top two points differ by only 3-5%

Every answer is computed from the generator's parameters. Each task stores
its label_set, so the validator and evaluator read only that chart's labels.

Usage:
    python generate_business_hard.py --config business_hard_config.json --out dataset_business_hard
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_business import PALETTE, MONTHS, style

REGIONS8 = ["North", "South", "East", "West", "Central", "Pacific", "Atlantic", "Mountain"]


def near_tie_values(rng, n, top_range, tie_low, tie_high, floor_frac=0.7):
    """n distinct values. The top value is random; the second is 3-5% below it
    (a near-tie); the rest sit below the second value by a clear margin."""
    top = rng.randrange(*top_range)
    gap = rng.uniform(tie_low, tie_high)
    second = round(top * (1 - gap))
    rest = set()
    while len(rest) < n - 2:
        rest.add(rng.randrange(int(second * 0.25), int(second * floor_frac)))
    values = [top, second] + sorted(rest, reverse=True)
    rng.shuffle(values)
    return values


def make_dense_bar(rng, idx, out_dir, difficulty):
    n = 8
    labels = REGIONS8[:n]
    values = near_tie_values(rng, n, (500, 950), 0.03, 0.05)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=100)
    ax.bar(labels, values, color=PALETTE[0], width=0.62)
    ax.set_title("Q3 Revenue by Region ($K)", fontsize=13, fontweight="bold", loc="left")
    ax.set_ylabel("Revenue ($K)")
    ax.set_ylim(0, max(values) * 1.18)
    style(ax)
    fig.tight_layout()
    fname = f"densebar_{idx:05d}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)

    if rng.random() < 0.5:
        answer = labels[values.index(max(values))]
        question = "Which region had the highest revenue in Q3? Answer with the region name."
        subtype = "tallest_neartie"
    else:
        # Two-step: read two bars and subtract, with a gap large enough to matter.
        a, b = rng.sample(range(n), 2)
        while abs(values[a] - values[b]) < 60:
            a, b = rng.sample(range(n), 2)
        answer = str(abs(values[a] - values[b]))
        question = (f"What is the difference in Q3 revenue between {labels[a]} and {labels[b]}, "
                    f"in thousands of dollars? Answer with an integer.")
        subtype = "difference"
    return {
        "id": f"densebar_{idx:05d}", "image": f"images/{fname}",
        "category": "dense_bar", "subtype": subtype, "difficulty": difficulty,
        "question": question, "answer": answer, "label_set": labels,
        "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values},
    }


def make_dense_line(rng, idx, out_dir, difficulty):
    n = 12
    labels = MONTHS[:n]
    values = near_tie_values(rng, n, (200, 380), 0.03, 0.05, floor_frac=0.75)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=100)
    ax.plot(labels, values, marker="o", color=PALETTE[1], linewidth=2.2)
    ax.set_title("Monthly Active Customers, 2026 (thousands)", fontsize=13, fontweight="bold", loc="left")
    ax.set_ylabel("Active customers (K)")
    ax.set_ylim(0, max(values) * 1.18)
    style(ax)
    fig.tight_layout()
    fname = f"denseline_{idx:05d}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)

    answer = labels[values.index(max(values))]
    return {
        "id": f"denseline_{idx:05d}", "image": f"images/{fname}",
        "category": "dense_line", "subtype": "peak_neartie", "difficulty": difficulty,
        "question": "Which month had the highest number of active customers? Answer with the month.",
        "answer": answer, "label_set": labels, "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values},
    }


GENERATORS = {"dense_bar": make_dense_bar, "dense_line": make_dense_line}


def generate(config):
    seed = config["seed"]
    out_dir = Path(config["out_dir"])
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    tasks, idx = [], 0
    for spec in config["tasks"]:
        gen = GENERATORS[spec["category"]]
        rng = random.Random(f"{seed}-{spec['category']}")
        for difficulty, count in spec["counts"].items():
            for _ in range(count):
                tasks.append(gen(rng, idx, img_dir, difficulty))
                idx += 1
    manifest = {"seed": seed, "num_tasks": len(tasks), "generator_version": "0.3.0", "tasks": tasks}
    with open(out_dir / "tasks.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    config = json.load(open(args.config, encoding="utf-8-sig"))
    if args.out:
        config["out_dir"] = args.out
    m = generate(config)
    print(f"Generated {m['num_tasks']} harder business tasks in {config['out_dir']}/tasks.json")


if __name__ == "__main__":
    main()