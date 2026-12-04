"""
Visual Task Factory: generates synthetic visual tasks with ground-truth answers
computed from the generator's own parameters (not from a model).

Usage:
    python generate_tasks.py --config config.json --out dataset/

Repeatability: every random choice flows from one seed in the config, so the
same config always regenerates byte-identical tasks (answers and metadata).
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


def sample_separated(rng, population, k, frac=0.15):
    """Sample k distinct values whose top two and bottom two differ by >= frac
    (relative), so the max/min answer is visually determined, not a near-tie."""
    while True:
        vals = rng.sample(population, k)
        s = sorted(vals, reverse=True)
        if (s[0] - s[1]) / s[0] >= frac and (s[-2] - s[-1]) / s[-2] >= frac:
            return vals


COLORS = ["red", "blue", "green", "orange", "purple", "brown", "teal", "gray"]


# ---------- Task type 1: bar charts ----------------------------------------

def make_bar_chart_task(rng, idx, out_dir, difficulty):
    n_bars = {"easy": 3, "medium": 5, "hard": 7}[difficulty]
    labels = [f"Item {chr(65 + i)}" for i in range(n_bars)]
    # Ensure distinct values so "tallest" is unambiguous (validity).
    values = sample_separated(rng, range(10, 100), n_bars)
    colors = [rng.choice(COLORS) for _ in range(n_bars)]

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Units")
    ax.set_ylim(0, max(values) * 1.15)
    fig.tight_layout()

    fname = f"bar_{idx:05d}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)

    kind = rng.choice(["tallest", "value_of"])
    if kind == "tallest":
        target = labels[values.index(max(values))]
        question = "Which bar is the tallest? Answer with the label on the x-axis."
        answer = target
    else:
        i = rng.randrange(n_bars)
        question = f"What is the value of '{labels[i]}'? Answer with an integer."
        answer = str(values[i])

    return {
        "id": f"bar_{idx:05d}",
        "image": f"images/{fname}",
        "category": "bar_chart",
        "subtype": kind,
        "difficulty": difficulty,
        "question": question,
        "answer": answer,
        "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values, "colors": colors},
    }


# ---------- Task type 2: shape counting ------------------------------------

def make_shape_count_task(rng, idx, out_dir, difficulty):
    n_shapes = {"easy": 4, "medium": 9, "hard": 16}[difficulty]
    shape_color = rng.choice(COLORS)
    distractor_color = rng.choice([c for c in COLORS if c != shape_color])
    n_distractors = rng.randint(1, max(2, n_shapes // 2))

    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    # Lay out shapes on a jittered grid so they do not overlap.
    cells = [(x, y) for x in range(1, 10, 2) for y in range(1, 10, 2)]
    rng.shuffle(cells)
    chosen = cells[: n_shapes + n_distractors]
    for k, (cx, cy) in enumerate(chosen):
        color = shape_color if k < n_shapes else distractor_color
        if rng.random() < 0.5:
            ax.add_patch(Circle((cx, cy), 0.6, color=color))
        else:
            ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1.0, 1.0, color=color))

    fname = f"shapes_{idx:05d}.png"
    fig.savefig(out_dir / fname, bbox_inches="tight")
    plt.close(fig)

    return {
        "id": f"shapes_{idx:05d}",
        "image": f"images/{fname}",
        "category": "shape_count",
        "subtype": f"count_{shape_color}",
        "difficulty": difficulty,
        "question": f"How many {shape_color} shapes are in the image? Answer with an integer.",
        "answer": str(n_shapes),
        "ground_truth_source": "generator_parameters",
        "params": {"target_color": shape_color, "distractor_color": distractor_color,
                   "target_count": n_shapes, "distractor_count": n_distractors},
    }


# ---------- Task type 3: line charts (trend reading) -----------------------

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def make_line_chart_task(rng, idx, out_dir, difficulty):
    n_points = {"easy": 4, "medium": 6, "hard": 12}[difficulty]
    labels = MONTHS[:n_points]
    # Distinct values so the peak and trough are unambiguous.
    values = sample_separated(rng, range(20, 200), n_points)
    line_color = rng.choice(COLORS)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot(labels, values, marker="o", color=line_color)
    ax.set_ylabel("Sales")
    ax.set_ylim(0, max(values) * 1.15)
    fig.tight_layout()

    fname = f"line_{idx:05d}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)

    kind = rng.choice(["peak", "trough"])
    if kind == "peak":
        answer = labels[values.index(max(values))]
        question = "Which month has the highest value on the line? Answer with the month label."
    else:
        answer = labels[values.index(min(values))]
        question = "Which month has the lowest value on the line? Answer with the month label."

    return {
        "id": f"line_{idx:05d}",
        "image": f"images/{fname}",
        "category": "line_chart",
        "subtype": kind,
        "difficulty": difficulty,
        "question": question,
        "answer": answer,
        "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values, "color": line_color},
    }


# ---------- Task type 4: yes/no object presence -----------------------------

def make_presence_task(rng, idx, out_dir, difficulty):
    n_shapes = {"easy": 5, "medium": 10, "hard": 18}[difficulty]
    ask_color = rng.choice(COLORS)
    include_target = rng.random() < 0.5
    # Filler shapes never use ask_color, so the answer is exact by construction:
    # "yes" iff exactly one shape was placed in ask_color, "no" iff none were.
    filler_colors = [c for c in COLORS if c != ask_color]

    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    cells = [(x, y) for x in range(1, 10, 2) for y in range(1, 10, 2)]
    rng.shuffle(cells)
    for k, (cx, cy) in enumerate(cells[:n_shapes]):
        color = ask_color if (include_target and k == 0) else rng.choice(filler_colors)
        if rng.random() < 0.5:
            ax.add_patch(Circle((cx, cy), 0.6, color=color))
        else:
            ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1.0, 1.0, color=color))

    fname = f"presence_{idx:05d}.png"
    fig.savefig(out_dir / fname, bbox_inches="tight")
    plt.close(fig)

    answer = "yes" if include_target else "no"

    return {
        "id": f"presence_{idx:05d}",
        "image": f"images/{fname}",
        "category": "presence",
        "subtype": "yes_no",
        "difficulty": difficulty,
        "question": f"Is there a {ask_color} shape in the image? Answer yes or no.",
        "answer": answer,
        "ground_truth_source": "generator_parameters",
        "params": {"ask_color": ask_color, "include_target": include_target,
                   "n_shapes": n_shapes},
    }


# ---------- Task type 5: pie charts (largest slice) -------------------------

def make_pie_chart_task(rng, idx, out_dir, difficulty):
    n_slices = {"easy": 3, "medium": 5, "hard": 7}[difficulty]
    labels = [f"Segment {chr(65 + i)}" for i in range(n_slices)]
    values = sample_separated(rng, range(5, 60), n_slices)  # largest is unambiguous
    colors = rng.sample(COLORS, n_slices)

    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    ax.pie(values, labels=labels, colors=colors, startangle=90, counterclock=False)
    ax.axis("equal")

    fname = f"pie_{idx:05d}.png"
    fig.savefig(out_dir / fname, bbox_inches="tight")
    plt.close(fig)

    answer = labels[values.index(max(values))]
    return {
        "id": f"pie_{idx:05d}",
        "image": f"images/{fname}",
        "category": "pie_chart",
        "subtype": "largest_slice",
        "difficulty": difficulty,
        "question": "Which segment is the largest? Answer with the segment label.",
        "answer": answer,
        "ground_truth_source": "generator_parameters",
        "params": {"labels": labels, "values": values, "colors": colors},
    }


# ---------- Task type 6: spatial relations (left/right) ---------------------

def make_spatial_task(rng, idx, out_dir, difficulty):
    n_shapes = {"easy": 4, "medium": 8, "hard": 14}[difficulty]
    color_a, color_b = rng.sample(COLORS, 2)
    filler_colors = [c for c in COLORS if c not in (color_a, color_b)]

    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    cells = [(x, y) for x in range(1, 10, 2) for y in range(1, 10, 2)]
    rng.shuffle(cells)
    # The two target shapes are the only shapes in their colors, so the
    # relation is unambiguous: place exactly one of each, plus filler.
    pos_a = cells[0]
    # Require a different column so "left of" is well defined.
    pos_b = next(c for c in cells[1:] if c[0] != pos_a[0])
    rest = [c for c in cells if c not in (pos_a, pos_b)]
    placed = [(pos_a, color_a), (pos_b, color_b)]
    for cx, cy in rest[: n_shapes - 2]:
        placed.append(((cx, cy), rng.choice(filler_colors)))

    for (cx, cy), color in placed:
        if rng.random() < 0.5:
            ax.add_patch(Circle((cx, cy), 0.6, color=color))
        else:
            ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1.0, 1.0, color=color))

    fname = f"spatial_{idx:05d}.png"
    fig.savefig(out_dir / fname, bbox_inches="tight")
    plt.close(fig)

    answer = "yes" if pos_a[0] < pos_b[0] else "no"
    return {
        "id": f"spatial_{idx:05d}",
        "image": f"images/{fname}",
        "category": "spatial",
        "subtype": "left_of",
        "difficulty": difficulty,
        "question": f"Is the {color_a} shape to the left of the {color_b} shape? Answer yes or no.",
        "answer": answer,
        "ground_truth_source": "generator_parameters",
        "params": {"color_a": color_a, "color_b": color_b,
                   "pos_a": pos_a, "pos_b": pos_b, "n_shapes": n_shapes},
    }


# ---------- Orchestration ---------------------------------------------------

GENERATORS = {
    "bar_chart": make_bar_chart_task,
    "shape_count": make_shape_count_task,
    "line_chart": make_line_chart_task,
    "presence": make_presence_task,
    "pie_chart": make_pie_chart_task,
    "spatial": make_spatial_task,
}


def generate(config):
    seed = config["seed"]
    out_dir = Path(config["out_dir"])
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    idx = 0
    for spec in config["tasks"]:
        gen = GENERATORS[spec["category"]]
        # One RNG per category, derived from the global seed, so adding a
        # category later does not reshuffle the existing ones.
        rng = random.Random(f"{seed}-{spec['category']}")
        for difficulty, count in spec["counts"].items():
            for _ in range(count):
                tasks.append(gen(rng, idx, img_dir, difficulty))
                idx += 1

    manifest = {
        "seed": seed,
        "num_tasks": len(tasks),
        "generator_version": "0.1.0",
        "tasks": tasks,
    }
    with open(out_dir / "tasks.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="override out_dir from config")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    if args.out:
        config["out_dir"] = args.out

    manifest = generate(config)
    print(f"Generated {manifest['num_tasks']} tasks in {config['out_dir']}/tasks.json")


if __name__ == "__main__":
    main()
