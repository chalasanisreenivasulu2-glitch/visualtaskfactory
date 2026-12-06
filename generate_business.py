"""
Visual Task Factory (business charts): generates dashboard-style charts with
real business labels, titles and units, plus ground-truth answers computed
from the generator's own parameters.

Each task stores its allowed label set ("label_set"), so the validator and
evaluator read answers against the vocabulary of that chart rather than guessing.

Usage:
    python generate_business.py --config business_config.json --out dataset_business/
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIONS = ["North", "South", "East", "West", "Central"]
CHANNELS = ["Retail", "Online", "Wholesale", "Partners", "Direct"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PALETTE = ["#1f6feb", "#2da44e", "#d29922", "#8957e5", "#cf222e", "#0969da", "#1a7f37", "#9a6700"]


def sample_separated(rng, population, k, frac=0.15):
    """k distinct values where the top two and bottom two differ by >= frac, so the
    largest and smallest are visually unambiguous."""
    while True:
        vals = rng.sample(population, k)
        s = sorted(vals, reverse=True)
        if (s[0] - s[1]) / s[0] >= frac and (s[-2] - s[-1]) / s[-2] >= frac:
            return vals


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d0d7de", linewidth=0.8)
    ax.set_axisbelow(True)


def make_regional_bar(rng, idx, out_dir, difficulty):
    n = {"easy": 3, "medium": 4, "hard": 5}[difficulty]
    labels = REGIONS[:n]
    values = sample_separated(rng, range(120, 900, 10), n)  # $K
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=100)
    ax.bar(labels, values, color=PALETTE[0], width=0.6)
    ax.set_title("Q3 Revenue by Region ($K)", fontsize=13, fontweight="bold", loc="left")
    ax.set_ylabel("Revenue ($K)")
    ax.set_ylim(0, max(values) * 1.18)
    style(ax)
    fig.tight_layout()
    fname = f"bar_{idx:05d}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)

    if rng.random() < 0.5:
        target = labels[values.index(max(values))]
        question = "Which region had the highest revenue in Q3? Answer with the region name."
        answer = target
        subtype = "tallest"
    else:
        i = rng.randrange(n)
        question = f"What was {labels[i]} revenue in Q3, in thousands of dollars? Answer with an integer."
        answer = str(values[i])
        subtype = "value_of"
    return {
        "id": f"bar_{idx:05d}", "image": f"images/{fname}",
        "category": "regional_bar", "subtype": subtype, "difficulty": difficulty,
        "question": question, "answer": answer, "label_set": labels,
        "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values},
    }


def make_monthly_line(rng, idx, out_dir, difficulty):
    n = {"easy": 4, "medium": 6, "hard": 12}[difficulty]
    labels = MONTHS[:n]
    values = sample_separated(rng, range(20, 400, 2), n)  # thousands of customers
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=100)
    ax.plot(labels, values, marker="o", color=PALETTE[1], linewidth=2.2)
    ax.set_title("Monthly Active Customers, 2026 (thousands)", fontsize=13, fontweight="bold", loc="left")
    ax.set_ylabel("Active customers (K)")
    ax.set_ylim(0, max(values) * 1.18)
    style(ax)
    fig.tight_layout()
    fname = f"line_{idx:05d}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)

    if rng.random() < 0.5:
        answer = labels[values.index(max(values))]
        question = "Which month had the highest number of active customers? Answer with the month."
    else:
        answer = labels[values.index(min(values))]
        question = "Which month had the lowest number of active customers? Answer with the month."
    return {
        "id": f"line_{idx:05d}", "image": f"images/{fname}",
        "category": "monthly_line", "subtype": "peak" if "highest" in question else "trough",
        "difficulty": difficulty, "question": question, "answer": answer,
        "label_set": labels, "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values},
    }


def make_channel_pie(rng, idx, out_dir, difficulty):
    n = {"easy": 3, "medium": 4, "hard": 5}[difficulty]
    labels = CHANNELS[:n]
    values = sample_separated(rng, range(5, 60), n)
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=100)
    ax.pie(values, labels=labels, colors=PALETTE[:n], startangle=90, counterclock=False,
           wedgeprops={"linewidth": 1, "edgecolor": "white"}, textprops={"fontsize": 11})
    ax.set_title("Revenue Share by Channel, 2026", fontsize=13, fontweight="bold")
    ax.axis("equal")
    fig.tight_layout()
    fname = f"pie_{idx:05d}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)
    answer = labels[values.index(max(values))]
    return {
        "id": f"pie_{idx:05d}", "image": f"images/{fname}",
        "category": "channel_pie", "subtype": "largest_slice", "difficulty": difficulty,
        "question": "Which sales channel contributed the largest share of revenue? Answer with the channel name.",
        "answer": answer, "label_set": labels, "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values},
    }


GENERATORS = {
    "regional_bar": make_regional_bar,
    "monthly_line": make_monthly_line,
    "channel_pie": make_channel_pie,
}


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
    manifest = {"seed": seed, "num_tasks": len(tasks), "generator_version": "0.2.0", "tasks": tasks}
    with open(out_dir / "tasks.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    config = json.load(open(args.config, encoding="utf-8-sig"))  # accepts a BOM from PowerShell
    if args.out:
        config["out_dir"] = args.out
    m = generate(config)
    print(f"Generated {m['num_tasks']} business tasks in {config['out_dir']}/tasks.json")


if __name__ == "__main__":
    main()
