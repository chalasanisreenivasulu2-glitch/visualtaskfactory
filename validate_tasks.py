"""
Visual Task Factory: independent validation.

Re-derives each task's answer from the rendered image alone (pixel color masks,
connected components, and tesseract OCR for labels). It NEVER reads the
generator's `params`, so agreement is evidence that the stored ground truth
matches what is actually drawn.

Status per task:
  agree       validator answer matches the stored answer
  disagree    validator answer differs -> flagged for review
  unverified  validator cannot check this task type/instance (reason recorded)

Usage:
    python validate_tasks.py --dataset dataset/ --out validation.json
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
import difflib
import os
import pytesseract
_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_TESS):
    pytesseract.pytesseract.tesseract_cmd = _TESS

COLORS = ["red", "blue", "green", "orange", "purple", "brown", "teal", "gray"]
RGB = {c: np.array(mcolors.to_rgb(c)) * 255 for c in COLORS}
TOL = 40            # per-channel tolerance for color matching (absorbs antialiasing)
MIN_AREA = 150      # ignore specks smaller than this (px)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load(path):
    return np.array(Image.open(path).convert("RGB")).astype(int)


def color_mask(img, name):
    diff = np.abs(img - RGB[name]).max(axis=2)
    return diff <= TOL


def components(mask, min_area=MIN_AREA):
    """Return list of (area, centroid_y, centroid_x, bbox) for each connected blob."""
    labeled, n = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(labeled), start=1):
        if sl is None:
            continue
        blob = labeled[sl] == i
        area = int(blob.sum())
        if area < min_area:
            continue
        ys, xs = np.nonzero(blob)
        cy = ys.mean() + sl[0].start
        cx = xs.mean() + sl[1].start
        out.append({"area": area, "cy": float(cy), "cx": float(cx),
                    "top": sl[0].start, "bottom": sl[0].stop,
                    "left": sl[1].start, "right": sl[1].stop})
    return out


def colors_in_question(q):
    """Parse color words from the question text, in the order they appear."""
    found = []
    for m in re.finditer(r"\b(" + "|".join(COLORS) + r")\b", q.lower()):
        found.append((m.start(), m.group(1)))
    return [c for _, c in sorted(found)]


def ocr_words(img_arr, scale=3):
    """OCR word boxes in original-image coordinates."""
    im = Image.fromarray(img_arr.astype(np.uint8)).convert("L")
    im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    data = pytesseract.image_to_data(im, output_type=pytesseract.Output.DICT,
                                     config="--psm 11")
    words = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        x = data["left"][i] / scale + data["width"][i] / scale / 2
        y = data["top"][i] / scale + data["height"][i] / scale / 2
        words.append({"text": text, "cx": x, "cy": y})
    return words



def ocr_crop_word(img, x0, x1, y0, y1, scale=4):
    """Re-read a small region of the chart at higher resolution."""
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(img.shape[1], int(x1)), min(img.shape[0], int(y1))
    if x1 <= x0 or y1 <= y0:
        return []
    crop = Image.fromarray(img[y0:y1, x0:x1].astype(np.uint8)).convert("L")
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
    out = []
    for psm in (7, 8):
        data = pytesseract.image_to_data(crop, output_type=pytesseract.Output.DICT,
                                         config=f"--psm {psm}")
        for i, text in enumerate(data["text"]):
            text = text.strip()
            if text:
                cx = x0 + (data["left"][i] + data["width"][i] / 2) / scale
                out.append({"text": text, "cx": cx})
    return out


def recover_missing_months(img, months, missing_idx):
    """For each missing month, look between its OCR'd neighbours for a word that
    closely matches the expected label. Returns recovered word dicts, or None if
    any month cannot be recovered with confidence (fail closed)."""
    found = sorted(months, key=lambda w: MONTHS.index(w["text"]))
    label_y = float(np.mean([w["cy"] for w in months]))
    recovered = []
    for i in missing_idx:
        prev = [w for w in found if MONTHS.index(w["text"]) < i]
        nxt = [w for w in found if MONTHS.index(w["text"]) > i]
        if not prev or not nxt:
            return None
        p, n = prev[-1], nxt[0]
        cands = ocr_crop_word(img, p["cx"] + 5, n["cx"] - 5, label_y - 12, label_y + 12)
        scored = [(difflib.SequenceMatcher(None, c["text"].lower(), MONTHS[i].lower()).ratio(), c)
                  for c in cands]
        scored = [s for s in scored if s[0] >= 0.6]
        if not scored:
            return None
        best = max(scored, key=lambda s: s[0])[1]  # confirms the label is present
        # Matplotlib spaces categorical labels evenly, so place the label by
        # interpolating between its neighbours rather than trusting the OCR box.
        pi, ni = MONTHS.index(p["text"]), MONTHS.index(n["text"])
        cx = p["cx"] + (n["cx"] - p["cx"]) * (i - pi) / (ni - pi)
        recovered.append({"text": MONTHS[i], "cx": cx, "cy": label_y, "ocr_cx": best["cx"]})
    return recovered

# ---------- validators ------------------------------------------------------

def validate_shape_count(img, task):
    colors = colors_in_question(task["question"])
    if not colors:
        return None, "could not parse color from question"
    n = len(components(color_mask(img, colors[0])))
    return str(n), None


def validate_presence(img, task):
    colors = colors_in_question(task["question"])
    if not colors:
        return None, "could not parse color from question"
    found = len(components(color_mask(img, colors[0]))) > 0
    return ("yes" if found else "no"), None


def validate_spatial(img, task):
    colors = colors_in_question(task["question"])
    if len(colors) < 2:
        return None, "could not parse two colors from question"
    a, b = colors[0], colors[1]
    ca = components(color_mask(img, a))
    cb = components(color_mask(img, b))
    if len(ca) != 1 or len(cb) != 1:
        return None, f"expected one blob per color, got {len(ca)} and {len(cb)}"
    dx = cb[0]["cx"] - ca[0]["cx"]
    if abs(dx) < 3:  # same column: "left of" is not determined by the picture
        return None, f"shapes share a column (dx={dx:.1f}px)"
    return ("yes" if dx > 0 else "no"), None


def validate_bar_tallest(img, task):
    # Find every bar as a colored blob (wide, filled rectangles), across all colors.
    bars = []
    for c in COLORS:
        for blob in components(color_mask(img, c)):
            if (blob["right"] - blob["left"]) >= 15 and (blob["bottom"] - blob["top"]) >= 5:
                bars.append(blob)
    if not bars:
        return None, "no bars found"
    words = ocr_words(img)
    items = [w for w in words if w["text"].upper() in ("A", "B", "C", "D", "E", "F", "G")]
    if len(items) < len(bars):
        return None, f"OCR found {len(items)} item letters for {len(bars)} bars"
    # Map each bar to the nearest item letter on the x-axis (below the bars).
    tallest = min(bars, key=lambda b: b["top"])  # smallest y = tallest bar
    bar_x = tallest["cx"] if "cx" in tallest else (tallest["left"] + tallest["right"]) / 2
    letter = min(items, key=lambda w: abs(w["cx"] - bar_x) + 0 * w["cy"])
    return f"Item {letter['text'].upper()}", None


def validate_line_peak(img, task, want_peak):
    # Line color = the color with the most pixels.
    counts = {c: int(color_mask(img, c).sum()) for c in COLORS}
    line_color = max(counts, key=counts.get)
    mask = color_mask(img, line_color)
    # Markers are discs ~8px wide; the line is ~2px. An opening with a radius-2
    # disc removes the line and keeps the markers, so each marker is a blob.
    yy, xx = np.mgrid[-2:3, -2:3]
    disc = (xx ** 2 + yy ** 2) <= 4
    markers = ndimage.binary_opening(mask, structure=disc)
    blobs = components(markers, min_area=20)
    words = ocr_words(img)
    months = [w for w in words if w["text"] in MONTHS]
    idx = sorted({MONTHS.index(w["text"]) for w in months})
    if len(idx) < 2:
        return None, f"fewer than 2 month labels read: {idx}"
    n = idx[-1] + 1  # chart labels are always Jan..Jn in order
    missing = [i for i in range(n) if i not in idx]
    if missing:
        recovered = recover_missing_months(img, months, missing)
        if recovered is None:
            return None, "month labels incomplete: could not read " + ", ".join(MONTHS[i] for i in missing)
        months = months + recovered
    found = sorted({w["text"] for w in months}, key=MONTHS.index)
    if found != MONTHS[:n]:
        return None, f"month labels incomplete or out of order: {found}"
    if len(months) != n:
        return None, "duplicate month labels detected"
    markers_expected = n
    if len(blobs) != markers_expected:
        return None, f"found {len(blobs)} markers for {markers_expected} labels"
    values = {}
    for m in months:
        near = [b for b in blobs if abs(b["cx"] - m["cx"]) <= 8]
        if len(near) != 1:
            return None, f"expected one marker under {m['text']}, found {len(near)}"
        values[m["text"]] = near[0]["cy"]  # smaller y = higher value
    if want_peak:
        return min(values, key=values.get), None
    return max(values, key=values.get), None


def validate_bar_value(img, task):
    """Read a bar's value by calibrating pixel height to the y-axis tick labels.
    Tick labels are OCR'd from the left margin; the bar is matched to its x-axis
    letter by horizontal position, as in validate_bar_tallest."""
    m = re.search(r"'Item ([A-G])'", task["question"])
    if not m:
        return None, "could not parse item letter from question"
    target = m.group(1)

    bars = []
    for c in COLORS:
        for blob in components(color_mask(img, c)):
            if (blob["right"] - blob["left"]) >= 15 and (blob["bottom"] - blob["top"]) >= 5:
                bars.append(blob)
    if not bars:
        return None, "no bars found"

    words = ocr_words(img)
    letters = [w for w in words if w["text"].upper() in "ABCDEFG" and len(w["text"]) == 1]
    if not letters:
        return None, "OCR found no item letters"
    # Assign each bar the letter nearest its horizontal center; pick the target's bar.
    def letter_for(bar):
        cx = (bar["left"] + bar["right"]) / 2
        return min(letters, key=lambda w: abs(w["cx"] - cx))["text"].upper()
    matches = [b for b in bars if letter_for(b) == target]
    if len(matches) != 1:
        return None, f"expected one bar for {target}, found {len(matches)}"
    bar = matches[0]

    # Y-axis calibration from numeric tick labels in the left margin.
    left_edge = min(b["left"] for b in bars)
    ticks = []
    for w in words:
        if re.fullmatch(r"\d+", w["text"]) and w["cx"] < left_edge:
            ticks.append((w["cy"], float(w["text"])))
    if len(ticks) < 2:
        return None, f"OCR found {len(ticks)} y-axis ticks"
    ticks.sort()
    (y0, v0), (y1, v1) = ticks[-1], ticks[0]  # bottom-most and top-most ticks
    if y0 == y1:
        return None, "degenerate y-axis calibration"
    scale = (v1 - v0) / (y1 - y0)
    value = v0 + (bar["top"] - y0) * scale
    return f"{value:.1f}", None

def validate_pie_largest(img, task):
    # Slice colors: colors occupying a substantial area (text is black, excluded).
    slices = {}
    for c in COLORS:
        m = color_mask(img, c)
        if m.sum() > 500:
            slices[c] = m
    if len(slices) < 2:
        return None, "could not find pie slice colors"
    areas = {c: int(m.sum()) for c, m in slices.items()}
    biggest = max(areas, key=areas.get)
    ys, xs = np.nonzero(sum(slices.values()) > 0)
    center = (xs.mean(), ys.mean())
    by, bx = np.nonzero(slices[biggest])
    slice_c = (bx.mean(), by.mean())
    ang_slice = np.arctan2(slice_c[1] - center[1], slice_c[0] - center[0])

    words = ocr_words(img)
    segs = [w for w in words if w["text"] in ("A", "B", "C", "D", "E", "F", "G")]
    if not segs:
        return None, "OCR found no segment letters"
    # Label whose direction from the pie center best matches the slice direction.
    def angdiff(w):
        a = np.arctan2(w["cy"] - center[1], w["cx"] - center[0])
        d = abs(a - ang_slice)
        return min(d, 2 * np.pi - d)
    best = min(segs, key=angdiff)
    return f"Segment {best['text']}", None


# ---------- driver ----------------------------------------------------------

def normalize(ans):
    return str(ans).strip().lower()


def validate_task(task, dataset_dir):
    img = load(dataset_dir / task["image"])
    cat, sub = task["category"], task["subtype"]
    if cat == "shape_count":
        got, reason = validate_shape_count(img, task)
    elif cat == "presence":
        got, reason = validate_presence(img, task)
    elif cat == "spatial":
        got, reason = validate_spatial(img, task)
    elif cat == "bar_chart" and sub == "tallest":
        got, reason = validate_bar_tallest(img, task)
    elif cat == "bar_chart" and sub == "value_of":
        got, reason = validate_bar_value(img, task)
        if got is not None:
            # Pixel calibration is approximate; accept within 2 units (see README note).
            diff = abs(float(got) - float(task["answer"]))
            status = "agree" if diff <= 2 else "disagree"
            return {"status": status, "validator_answer": got,
                    "stored_answer": task["answer"], "tolerance": 2}
    elif cat == "line_chart":
        got, reason = validate_line_peak(img, task, want_peak=(sub == "peak"))
    elif cat == "pie_chart":
        got, reason = validate_pie_largest(img, task)
    else:
        return {"status": "unverified", "reason": f"no independent check for {cat}/{sub}"}

    if got is None:
        return {"status": "unverified", "reason": reason}
    status = "agree" if normalize(got) == normalize(task["answer"]) else "disagree"
    return {"status": status, "validator_answer": got, "stored_answer": task["answer"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="validation.json")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset)
    with open(dataset_dir / "tasks.json", encoding="utf-8") as f:
        manifest = json.load(f)

    results = {}
    summary = defaultdict(Counter)
    for task in manifest["tasks"]:
        r = validate_task(task, dataset_dir)
        results[task["id"]] = r
        key = f"{task['category']}/{task['subtype']}"
        summary[key][r["status"]] += 1

    report = {
        "dataset_seed": manifest["seed"],
        "num_tasks": len(manifest["tasks"]),
        "summary": {k: dict(v) for k, v in sorted(summary.items())},
        "totals": dict(Counter(r["status"] for r in results.values())),
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    print(json.dumps({"totals": report["totals"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()