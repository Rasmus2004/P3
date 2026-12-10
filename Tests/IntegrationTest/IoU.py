"""IoU: how well DataBehandling's damage prediction matches a hand-painted mask.

Set TEST below and press Run in VS Code.
  1. First run: saves results/<test>_guide.png. Open it in Paint, paint the real damage
     PURE RED (255, 0, 0) and save it as results/<test>_gt.png.
  2. Run again: prints the IoU (total and per segment) and saves results/<test>_iou.png
     (green = hit, red = false alarm, blue = missed). Each segment = one connected blob of
     prediction-or-painted pixels; it gets a box with its own IoU on the image.
ROI and thresholds come from DataBehandling.py (only imported, never changed).
"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

import DataBehandling as db

# ================================================================ SETTINGS
HERE = Path(__file__).parent
REFERENCE = HERE / "captures/RefMin20"
TEST = HERE / "captures/SegMin30"
IOU = HERE / "IoU"
RESULTS = IOU / "Results"        # guide, painted mask (<test>_gt.png) and overlay live here

GT = IOU / "Minor_gt.png"
# =========================================================================


def read_mask(path, shape):
    """Painted image -> True/False per ROI pixel. Red paint, or white on black.
    The image may be ROI size or any whole zoom of it (the guide is 4x)."""
    img = plt.imread(path)
    if img.dtype == np.uint8:
        img = img / 255
    if img.ndim == 2:
        img = np.dstack([img, img, img])
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    gray = img[..., :3].mean(axis=2)
    red = (r > 0.6) & (r - g > 0.4) & (r - b > 0.4)
    if red.any():
        mask = red
    elif ((gray > 0.12) & (gray < 0.88)).mean() < 0.02:
        mask = gray > 0.5                                     # black/white mask
    else:
        raise SystemExit(f"{path.name}: no red paint found. Paint the damage pure red (255, 0, 0).")
    zoom = mask.shape[0] // shape[0]
    if zoom == 0 or mask.shape != (shape[0] * zoom, shape[1] * zoom):
        raise SystemExit(f"{path.name} is {mask.shape[1]}x{mask.shape[0]} px, "
                         f"expected {shape[1]}x{shape[0]} or a whole zoom of it (e.g. 4x)")
    return mask.reshape(shape[0], zoom, shape[1], zoom).mean(axis=(1, 3)) >= 0.5


def iou(pred, gt):
    hit, union = (pred & gt).sum(), (pred | gt).sum()
    return hit / max(union, 1)


def label_box(img, text, x, y, font_scale=0.5):
    """White box with black text, top-left at (x, y), kept inside the image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, font, font_scale, 1)
    x = int(np.clip(x, 0, img.shape[1] - w - 6))
    y = int(np.clip(y, 0, img.shape[0] - h - base - 6))
    cv2.rectangle(img, (x, y), (x + w + 6, y + h + base + 6), (255, 255, 255), -1)
    cv2.rectangle(img, (x, y), (x + w + 6, y + h + base + 6), (0, 0, 0), 1)
    cv2.putText(img, text, (x + 3, y + h + 3), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)


def main():
    RESULTS.mkdir(exist_ok=True)

    # prediction, exactly as DataBehandling makes it
    diff = db.depth_difference(db.load_scan(REFERENCE), db.load_scan(TEST))
    regions = db.find_regions(db.smooth(diff, db.SMOOTH_PX))
    pred = np.any(regions, axis=0) if regions else np.zeros(diff.shape, bool)

    gt_path = GT
    if not gt_path.exists():
        # guide: gray depth (white = 4 mm deep, dark blue = no data), 4x zoomed
        gray = np.clip(np.nan_to_num(diff) / 1.0, 0, 1)
        guide = np.dstack([gray, gray, gray])
        guide[np.isnan(diff)] = (0.15, 0.15, 0.35)
        guide_path = IOU / f"{TEST.name}_guide.png"
        plt.imsave(guide_path, guide.repeat(4, axis=0).repeat(4, axis=1))
        print(f"\nNo painted mask yet. Saved {guide_path}")
        print(f"Paint the damage pure red on it, save it as {gt_path}, and run again.")
        return

    valid = np.isfinite(diff)                                 # ignore pixels with no data
    gt = read_mask(gt_path, pred.shape) & valid
    pred = pred & valid
    hit, false_alarm, missed = (pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()

    print(f"\n{TEST.name} vs {gt_path.name}")
    total_iou = iou(pred, gt)
    print(f"  IoU       {total_iou:.3f}")
    print(f"  precision {hit / max(hit + false_alarm, 1):.3f}  (predicted pixels that are damage)")
    print(f"  recall    {hit / max(hit + missed, 1):.3f}  (damage pixels that were found)")

    # segments: connected blobs of prediction OR painted damage (8-connected)
    lab, n = ndimage.label(pred | gt, structure=np.ones((3, 3)))
    segments = []
    print("\n  segment  IoU    hit  false  missed  pixels")
    objs = sorted(enumerate(ndimage.find_objects(lab), 1), key=lambda o: o[1][1].start)
    for k, (lab_id, sl) in enumerate(objs, 1):          # numbered left to right
        m = lab == lab_id
        p, g = pred & m, gt & m
        segments.append((k, iou(p, g), sl))
        print(f"  S{k:<7} {segments[-1][1]:.3f} {(p & g).sum():5d} {(p & ~g).sum():6d} "
              f"{(~p & g).sum():7d} {m.sum():7d}")

    img = np.full(pred.shape + (3,), 0.92)
    img[~valid] = 0.6
    img[pred & gt] = (0.15, 0.65, 0.3)       # green = hit
    img[pred & ~gt] = (0.85, 0.15, 0.15)     # red = false alarm
    img[~pred & gt] = (0.2, 0.4, 0.85)       # blue = missed
    Z = 4                                    # zoom so the text is readable
    img = np.ascontiguousarray((img.repeat(Z, axis=0).repeat(Z, axis=1) * 255).astype(np.uint8))

    for k, seg_iou, (rows, cols) in segments:
        x0, y0, x1, y1 = cols.start * Z, rows.start * Z, cols.stop * Z - 1, rows.stop * Z - 1
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 0, 0), 1)
        _, h = cv2.getTextSize("0", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        above = y0 - h - 14                  # label above the box, below it if no room
        label_box(img, f"S{k} IoU {seg_iou:.2f}", x0 - 2, above if above >= 0 else y1 + 4)
    label_box(img, f"Total IoU {total_iou:.3f}", 4, 4, font_scale=0.6)

    overlay_path = RESULTS / f"{TEST.name}_iou.png"
    plt.imsave(overlay_path, img)
    print(f"\n  overlay -> {overlay_path}")


if __name__ == "__main__":
    main()
