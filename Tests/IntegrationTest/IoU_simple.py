"""IoU_simple: same results and images as IoU.py, with simpler math.

Put the scans in REFERENCES and TESTS below and press Run in VS Code.
Each test is compared with the reference at the same place in the list.
  1. No painted mask yet: saves <test>_guide.png. Paint the real damage PURE RED
     (255, 0, 0) on it in Paint and save it as the GT file below.
  2. Run again: prints the IoU (total and per segment) and saves <test>_iou.png
     (green = hit, red = false alarm, blue = missed). A segment is one blob of
     predicted-or-painted pixels; it gets a box with its own IoU on the image.

The math in one line:  IoU = hit / (hit + false alarm + missed)
ROI and thresholds come from DataBehandling.py (only imported, never changed).
"""
from pathlib import Path

import cv2                          # drawing boxes and text on the output image
import matplotlib.pyplot as plt     # reading/saving PNG images
import numpy as np                  # all the pixel math
from scipy import ndimage           # finding connected blobs (segments)

import DataBehandling as db         # reuse the exact same pipeline, so the prediction is identical

# ================================================================ SETTINGS
HERE = Path(__file__).parent                 # folder this script is in, so paths work from anywhere
# scans of the undamaged surface, one per test (1st reference goes with 1st test, etc.)
#REFERENCES = [HERE / "captures/RefMaj1", HERE / "captures/RefMaj2", HERE / "captures/RefMaj3", HERE / "captures/RefMaj4", HERE / "captures/RefMaj5", HERE / "captures/RefMaj6", HERE / "captures/RefMaj7", HERE / "captures/RefMaj8", HERE / "captures/RefMaj9", HERE / "captures/RefMaj10"]
REFERENCES = [HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", HERE / "captures/RefMin20", ]

# scans of the damaged surface to evaluate
#TESTS = [HERE / "captures/SegMaj1", HERE / "captures/SegMaj2", HERE / "captures/SegMaj3", HERE / "captures/SegMaj4", HERE / "captures/SegMaj5", HERE / "captures/SegMaj6", HERE / "captures/SegMaj7", HERE / "captures/SegMaj8", HERE / "captures/SegMaj9", HERE / "captures/SegMaj10"]
TESTS = [HERE / "captures/SegMin21", HERE / "captures/SegMin22", HERE / "captures/SegMin23", HERE / "captures/SegMin24", HERE / "captures/SegMin25", HERE / "captures/SegMin26", HERE / "captures/SegMin27", HERE / "captures/SegMin28", HERE / "captures/SegMin29", HERE / "captures/SegMin30"]

IOU = HERE / "IoU"
RESULTS = IOU / "Results"        # overlay is saved here (the guide goes in IOU)
GT = IOU / "Minor_gt.png"        # the painted mask
ZOOM = 4                         # output images are 4x the ROI so text is readable
# =========================================================================

# overlay colors as (R, G, B) from 0 to 1
GREEN, RED, BLUE = (0.15, 0.65, 0.3), (0.85, 0.15, 0.15), (0.2, 0.4, 0.85)


def read_mask(path, shape):
    """Painted image -> True/False per ROI pixel (red paint, or white on black)."""
    img = plt.imread(path)
    if img.dtype == np.uint8:                                 # JPGs load as 0-255, PNGs as 0-1: make both 0-1
        img = img / 255
    if img.ndim == 2:                                         # gray image -> RGB
        img = np.dstack([img, img, img])
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    gray = (r + g + b) / 3                                    # brightness, used for black/white masks

    # "red" = strongly red and much more red than green/blue, so the gray guide underneath is ignored
    red = (r > 0.6) & (r - g > 0.4) & (r - b > 0.4)
    if red.any():
        mask = red                                            # normal case: damage painted red
    elif ((gray > 0.12) & (gray < 0.88)).mean() < 0.02:     # almost only black and white
        mask = gray > 0.5                                     # white = damage
    else:
        # neither red paint nor a clean black/white image: stop instead of giving a wrong IoU
        raise SystemExit(f"{path.name}: no red paint found. Paint the damage pure red (255, 0, 0).")

    # the painted image is zoomed (e.g. 4x): each ROI pixel is a zoom x zoom block,
    # and it counts as damage if at least half of that block is painted
    zoom = mask.shape[0] // shape[0]
    if zoom == 0 or mask.shape != (shape[0] * zoom, shape[1] * zoom):
        # wrong size means the mask would not line up with the prediction
        raise SystemExit(f"{path.name} is {mask.shape[1]}x{mask.shape[0]} px, "
                         f"expected {shape[1]}x{shape[0]} or a whole zoom of it (e.g. 4x)")
    blocks = mask.reshape(shape[0], zoom, shape[1], zoom)    # cut the image into zoom x zoom blocks
    return blocks.mean(axis=(1, 3)) >= 0.5                    # share painted per block, half or more = damage


def count(pred, gt):
    """Pixel counts: hit (both), false alarm (only predicted), missed (only painted)."""
    return (pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()


def iou(hit, false_alarm, missed):
    # overlap / everything marked by either one (1 = perfect, 0 = no overlap);
    # max(..., 1) avoids dividing by zero when nothing is marked at all
    return hit / max(hit + false_alarm + missed, 1)


def zoom(img):
    # make every pixel a ZOOM x ZOOM block, so the image is bigger without blurring
    return img.repeat(ZOOM, axis=0).repeat(ZOOM, axis=1)


def label_box(img, text, x, y, font_scale=0.5):
    """White box with black text, top-left at (x, y), kept inside the image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, font, font_scale, 1)     # text size, so the box fits around it
    x = int(np.clip(x, 0, img.shape[1] - w - 6))                  # push the box back inside the image
    y = int(np.clip(y, 0, img.shape[0] - h - base - 6))           # if it would stick out of an edge
    cv2.rectangle(img, (x, y), (x + w + 6, y + h + base + 6), (255, 255, 255), -1)   # white fill
    cv2.rectangle(img, (x, y), (x + w + 6, y + h + base + 6), (0, 0, 0), 1)          # black border
    cv2.putText(img, text, (x + 3, y + h + 3), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)


def main(REFERENCE, TEST):                    # runs everything for one reference/test pair
    RESULTS.mkdir(exist_ok=True)              # make the output folder if it is missing

    # prediction, exactly as DataBehandling makes it
    diff = db.depth_difference(db.load_scan(REFERENCE), db.load_scan(TEST))   # depth change per pixel (mm)
    regions = db.find_regions(db.smooth(diff, db.SMOOTH_PX))                 # list of damage regions
    # merge all regions into one True/False image (all False if nothing was found)
    pred = np.any(regions, axis=0) if regions else np.zeros(diff.shape, bool)

    if not GT.exists():
        # no painted mask yet: make an image to paint on instead of computing an IoU
        # guide: gray depth (white = 1 mm deep, dark blue = no data)
        gray = np.clip(np.nan_to_num(diff) / 1.0, 0, 1)        # 0 mm = black, 1 mm or more = white
        guide = np.dstack([gray, gray, gray])
        guide[np.isnan(diff)] = (0.15, 0.15, 0.35)            # pixels without data in dark blue
        guide_path = IOU / f"{TEST.name}_guide.png"           # guide goes in the IoU folder
        plt.imsave(guide_path, zoom(guide))                   # zoomed, easier to paint on
        print(f"\nNo painted mask yet. Saved {guide_path}")
        print(f"Paint the damage pure red on it, save it as {GT}, and run again.")
        return

    valid = np.isfinite(diff)                                 # ignore pixels with no data
    gt = read_mask(GT, pred.shape) & valid
    pred = pred & valid

    # ---- whole image
    hit, false_alarm, missed = count(pred, gt)
    total_iou = iou(hit, false_alarm, missed)
    print(f"\n{TEST.name} vs {GT.name}")
    print(f"  IoU       {total_iou:.3f}")
    print(f"  precision {hit / max(hit + false_alarm, 1):.3f}  (predicted pixels that are damage)")
    print(f"  recall    {hit / max(hit + missed, 1):.3f}  (damage pixels that were found)")

    # ---- per segment: every blob of predicted-or-painted pixels (diagonals connect)
    # (using OR means a damage the prediction missed completely still gets its own segment, IoU 0)
    blobs, n = ndimage.label(pred | gt, structure=np.ones((3, 3)))   # each blob gets a number 1..n
    segments = []
    for blob_id in range(1, n + 1):
        inside = blobs == blob_id                                 # True only inside this blob
        rows, cols = np.nonzero(inside)                           # positions of its pixels
        box = (cols.min(), rows.min(), cols.max(), rows.max())   # left, top, right, bottom
        segments.append((box, inside))
    segments.sort(key=lambda s: s[0][0])                          # number them left to right

    seg_ious = []                                                 # kept to write on the image later
    print("\n  segment  IoU    hit  false  missed  pixels")
    for k, (box, inside) in enumerate(segments, 1):
        h, f, m = count(pred & inside, gt & inside)               # same counts, only inside this segment
        seg_ious.append(iou(h, f, m))
        print(f"  S{k:<7} {seg_ious[-1]:.3f} {h:5d} {f:6d} {m:7d} {inside.sum():7d}")

    # ---- overlay image
    img = np.full(pred.shape + (3,), 0.92)   # light gray background
    img[~valid] = 0.6                        # darker gray where there is no data
    img[pred & gt] = GREEN                   # hit
    img[pred & ~gt] = RED                    # false alarm
    img[~pred & gt] = BLUE                   # missed
    # cv2 draws on 0-255 integer images, so convert from 0-1 floats after zooming
    img = np.ascontiguousarray((zoom(img) * 255).astype(np.uint8))

    text_h = cv2.getTextSize("0", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][1]   # label text height
    for k, ((box, _), seg_iou) in enumerate(zip(segments, seg_ious), 1):
        left, top = box[0] * ZOOM, box[1] * ZOOM                  # box corners in zoomed pixels
        right, bottom = (box[2] + 1) * ZOOM - 1, (box[3] + 1) * ZOOM - 1   # +1 -1: include the whole last block
        # 2 px outside the segment so the box line doesn't cover any colored pixels
        cv2.rectangle(img, (left - 2, top - 2), (right + 2, bottom + 2), (0, 0, 0), 1)
        label_y = top - text_h - 14                               # above the box ...
        if label_y < 0:
            label_y = bottom + 4                                  # ... or below if no room
        label_box(img, f"S{k} IoU {seg_iou:.2f}", left - 2, label_y)
    label_box(img, f"Total IoU {total_iou:.3f}", 4, 4, font_scale=0.6)   # total in the top-left corner

    overlay_path = RESULTS / f"{TEST.name}_iou.png"
    plt.imsave(overlay_path, img)
    print(f"\n  overlay -> {overlay_path}")


if __name__ == "__main__":
    # only runs when the file is run directly, not when imported
    if len(REFERENCES) != len(TESTS):            # every test needs its own reference
        raise SystemExit(f"{len(REFERENCES)} references but {len(TESTS)} tests: the lists must be equally long")
    for reference, test in zip(REFERENCES, TESTS):   # take the pairs one at a time
        main(reference, test)
