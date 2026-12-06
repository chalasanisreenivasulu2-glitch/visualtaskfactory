"""
Visual Task Factory (business charts): independent validation.

Re-derives each answer from the rendered image alone (pixel masks, connected
components, and Tesseract OCR). It never reads the generator's `params`.
Labels are matched against the task's `label_set`, which is the vocabulary of
that chart, and the checker fails closed: if it cannot read a chart, it reports
"unverified" with a reason.

Usage:
    python validate_business.py --dataset dataset_business --out validation_business.json
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib.colors as mcolors
import pytesseract

_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import os
if os.path.exists(_TESS):
    pytesseract.pytesseract.tesseract_cmd = _TESS

from generate_business import PALETTE

TOL = 40
MIN_AREA = 150
PALETTE_RGB = {hex_: np.array(mcolors.to_rgb(hex_)) * 255 for hex_ in PALETTE}


def load(path):
    return np.array(Image.open(path).convert("RGB")).astype(int)


def color_mask(img, hex_):
    return np.abs(img - PALETTE_RGB[hex_]).max(axis=2) <= TOL


def components(mask, min_area=MIN_AREA):
    labeled, _ = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(labeled), start=1):
        if sl is None:
            continue
        blob = labeled[sl] == i
        area = int(blob.sum())
        if area < min_area:
            continue
        ys, xs = np.nonzero(blob)
        out.append({"area": area, "cy": float(ys.mean() + sl[0].start),
                    "cx": float(xs.mean() + sl[1].start),
                    "top": sl[0].start, "bottom": sl[0].stop,
                    "left": sl[1].start, "right": sl[1].stop})
    return out


def ocr_words(img_arr, scale=3, passes=((3, 11),)):
    """OCR word boxes in image coordinates. `passes` is a list of (scale, psm)
    settings; results are merged, keeping one box per distinct word."""
    words = []
    for sc, psm in passes:
        im = Image.fromarray(img_arr.astype(np.uint8)).convert("L")
        im = im.resize((im.width * sc, im.height * sc), Image.LANCZOS)
        data = pytesseract.image_to_data(im, output_type=pytesseract.Output.DICT,
                                         config=f"--psm {psm}")
        for i, text in enumerate(data["text"]):
            text = text.strip()
            if text:
                words.append({"text": text,
                              "cx": data["left"][i] / sc + data["width"][i] / sc / 2,
                              "cy": data["top"][i] / sc + data["height"][i] / sc / 2})
    # Keep one box per word text (first seen), so merged passes don't double count.
    seen, out = set(), []
    for w in words:
        if w["text"] not in seen:
            seen.add(w["text"]); out.append(w)
    return out


def label_words(words, label_set):
    """OCR words that exactly match one of the chart's labels."""
    return [w for w in words if w["text"] in label_set]


def question_label(question, label_set):
    for lab in label_set:
        if re.search(rf"\b{re.escape(lab)}\b", question):
            return lab
    return None


def bars(img):
    """Filled rectangles in the bar color."""
    out = []
    for blob in components(color_mask(img, PALETTE[0])):
        if (blob["right"] - blob["left"]) >= 15 and (blob["bottom"] - blob["top"]) >= 5:
            out.append(blob)
    return out


GRID_RGB = np.array([208, 215, 222])  # gridline color used by the chart style


def gridline_rows(img):
    """Rows that are mostly gridline-colored across the plot, i.e. the tick lines."""
    m = np.abs(img - GRID_RGB).max(axis=2) <= 12
    frac = m.sum(axis=1) / img.shape[1]
    rows = np.where(frac > 0.3)[0]
    groups, cur = [], []
    for r in rows:
        if cur and r - cur[-1] > 1:
            groups.append(cur); cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    return [float(np.mean(g)) for g in groups]


def y_axis_calibration(img, words, left_edge):
    """Map tick values to gridline rows. Returns (v0, value_per_px, y0) or None."""
    ticks = [(w["cy"], float(w["text"])) for w in words
             if re.fullmatch(r"\d+", w["text"]) and w["cx"] < left_edge]
    grid = gridline_rows(img)
    pairs = []
    for cy, val in ticks:
        near = [g for g in grid if abs(g - cy) <= 12]
        if len(near) == 1:
            pairs.append((near[0], val))
    if len(pairs) < 2:
        return None
    pairs.sort()
    (y0, v0), (y1, v1) = pairs[-1], pairs[0]
    if y0 == y1:
        return None
    per_px = (v1 - v0) / (y1 - y0)
    return v0, per_px, y0


def validate_regional_bar(img, task):
    labels = task["label_set"]
    bs = bars(img)
    if not bs:
        return None, "no bars found"
    words = ocr_words(img)
    lw = label_words(words, labels)
    if len(lw) != len(bs):
        return None, f"found {len(lw)} region labels for {len(bs)} bars"
    # Bar -> label by horizontal position (labels sit under their bars).
    def label_for(b):
        cx = (b["left"] + b["right"]) / 2
        return min(lw, key=lambda w: abs(w["cx"] - cx))["text"]
    if len({label_for(b) for b in bs}) != len(bs):
        return None, "two bars matched the same label"
    if task["subtype"].startswith("tallest"):
        top = min(bs, key=lambda b: b["top"])
        return label_for(top), None
    if task["subtype"] == "difference":
        # Two regions named in the question, in the order they appear.
        named = sorted((question_label(task["question"], [lab]) and task["question"].find(lab), lab)
                       for lab in labels if re.search(rf"\b{re.escape(lab)}\b", task["question"]))
        if len(named) != 2:
            return None, "could not find two regions in the question"
        vals = []
        cal = y_axis_calibration(img, words, min(b["left"] for b in bs))
        if cal is None:
            return None, "could not match tick labels to gridlines"
        v0, scale, y0 = cal
        for _, lab in named:
            hits = [b for b in bs if label_for(b) == lab]
            if len(hits) != 1:
                return None, f"expected one bar for {lab}, found {len(hits)}"
            vals.append(v0 + (hits[0]["top"] - y0) * scale)
        # Tolerance: each bar is read to one pixel, so the difference is good to two pixels.
        return (f"{abs(vals[0] - vals[1]):.1f}", 2 * abs(scale)), None
    target = question_label(task["question"], labels)
    if target is None:
        return None, "could not parse region from question"
    matches = [b for b in bs if label_for(b) == target]
    if len(matches) != 1:
        return None, f"expected one bar for {target}, found {len(matches)}"
    left_edge = min(b["left"] for b in bs)
    cal = y_axis_calibration(img, words, left_edge)
    if cal is None:
        return None, "could not match tick labels to gridlines"
    v0, scale, y0 = cal
    value = v0 + (matches[0]["top"] - y0) * scale
    return (f"{value:.1f}", abs(scale)), None


def line_color(img):
    counts = {hx: int(color_mask(img, hx).sum()) for hx in PALETTE}
    best = max(counts, key=counts.get)
    return best if counts[best] > 200 else None


def recover_one_missing_month(lw, labels):
    """Recover one missed month label from an otherwise ordered OCR sequence.

    Tesseract can miss a small label such as ``Sep`` even when the other eleven
    labels are readable. We only synthesize a label when exactly one expected
    month is absent, every detected label is unique, and the detected labels
    appear left-to-right in the expected order. The missing x-position is
    interpolated from its neighboring labels; no recovery is attempted for
    multiple gaps, duplicates, or out-of-order OCR.
    """
    if len(lw) != len({w["text"] for w in lw}):
        return None
    by_x = sorted(lw, key=lambda w: w["cx"])
    detected = [w["text"] for w in by_x]
    missing = [lab for lab in labels if lab not in detected]
    if len(missing) != 1 or len(detected) != len(labels) - 1:
        return None
    expected_without_missing = [lab for lab in labels if lab != missing[0]]
    if detected != expected_without_missing:
        return None

    idx = labels.index(missing[0])
    if idx == 0:
        x = by_x[0]["cx"] - (by_x[1]["cx"] - by_x[0]["cx"])
        cy = by_x[0]["cy"]
    elif idx == len(labels) - 1:
        x = by_x[-1]["cx"] + (by_x[-1]["cx"] - by_x[-2]["cx"])
        cy = by_x[-1]["cy"]
    else:
        left = by_x[idx - 1]
        right = by_x[idx]
        x = (left["cx"] + right["cx"]) / 2
        cy = (left["cy"] + right["cy"]) / 2
    return by_x[:idx] + [{"text": missing[0], "cx": x, "cy": cy}] + by_x[idx:]


def validate_monthly_line(img, task):
    labels = task["label_set"]
    hx = line_color(img)
    if hx is None:
        return None, "could not find the line color"
    mask = color_mask(img, hx)
    yy, xx = np.mgrid[-2:3, -2:3]
    disc = (xx ** 2 + yy ** 2) <= 4
    markers = components(ndimage.binary_opening(mask, structure=disc), min_area=20)
    words = ocr_words(img, passes=((3, 11), (4, 11), (3, 12), (4, 12)))
    lw = label_words(words, labels)
    ordered_lw = sorted(lw, key=lambda w: w["cx"])
    found = [w["text"] for w in ordered_lw]
    if found != labels:
        recovered = recover_one_missing_month(ordered_lw, labels)
        if recovered is None:
            return None, f"month labels incomplete or out of order: {found}"
        lw = recovered
    else:
        lw = ordered_lw
    if len(lw) != len(set(w["text"] for w in lw)):
        return None, "duplicate month labels detected"
    if len(markers) != len(labels):
        return None, f"found {len(markers)} markers for {len(labels)} labels"
    values = {}
    for w in lw:
        near = [m for m in markers if abs(m["cx"] - w["cx"]) <= 8]
        if len(near) != 1:
            return None, f"expected one marker under {w['text']}, found {len(near)}"
        values[w["text"]] = near[0]["cy"]
    pick = min if "peak" in task["subtype"] else max  # smaller y = higher point
    return pick(values, key=values.get), None


def validate_channel_pie(img, task):
    labels = task["label_set"]
    areas = {}
    for hx in PALETTE:
        m = color_mask(img, hx)
        if m.sum() > 500:
            areas[hx] = m
    if len(areas) < 2:
        return None, "could not find pie slice colors"
    counts = {hx: int(m.sum()) for hx, m in areas.items()}
    biggest = max(counts, key=counts.get)
    ys, xs = np.nonzero(sum(areas.values()) > 0)
    center = (xs.mean(), ys.mean())
    by, bx = np.nonzero(areas[biggest])
    ang = np.arctan2(by.mean() - center[1], bx.mean() - center[0])
    words = ocr_words(img, passes=((3, 11), (4, 11), (3, 12), (4, 12), (5, 11), (2, 11)))
    lw = label_words(words, labels)
    if len(lw) < len(labels):
        return None, f"read {len(lw)} of {len(labels)} channel labels"
    def angdiff(w):
        a = np.arctan2(w["cy"] - center[1], w["cx"] - center[0])
        d = abs(a - ang)
        return min(d, 2 * np.pi - d)
    return min(lw, key=angdiff)["text"], None


VALIDATORS = {
    "regional_bar": validate_regional_bar,
    "dense_bar": validate_regional_bar,
    "monthly_line": validate_monthly_line,
    "dense_line": validate_monthly_line,
    "channel_pie": validate_channel_pie,
}


def normalize(s):
    return str(s).strip().lower()


def validate_task(task, dataset_dir):
    img = load(dataset_dir / task["image"])
    got, reason = VALIDATORS[task["category"]](img, task)
    if got is None:
        return {"status": "unverified", "reason": reason}
    if task["subtype"] in ("value_of", "difference"):
        value, per_px = got
        # Tolerance: one pixel of chart height, in value units. The image cannot
        # resolve finer than that, so a fixed tolerance would overclaim precision.
        tol = round(per_px, 1)
        diff = abs(float(value) - float(task["answer"]))
        return {"status": "agree" if diff <= tol else "disagree",
                "validator_answer": value, "stored_answer": task["answer"],
                "tolerance": tol}
    status = "agree" if normalize(got) == normalize(task["answer"]) else "disagree"
    return {"status": status, "validator_answer": got, "stored_answer": task["answer"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="validation_business.json")
    args = ap.parse_args()
    d = Path(args.dataset)
    manifest = json.load(open(d / "tasks.json", encoding="utf-8"))
    results, summary = {}, defaultdict(Counter)
    for task in manifest["tasks"]:
        r = validate_task(task, d)
        results[task["id"]] = r
        summary[f"{task['category']}/{task['subtype']}"][r["status"]] += 1
    report = {"dataset_seed": manifest["seed"], "num_tasks": len(manifest["tasks"]),
              "summary": {k: dict(v) for k, v in sorted(summary.items())},
              "totals": dict(Counter(r["status"] for r in results.values())),
              "results": results}
    json.dump(report, open(args.out, "w", encoding="utf-8"), indent=2, sort_keys=True)
    print(json.dumps({"totals": report["totals"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
