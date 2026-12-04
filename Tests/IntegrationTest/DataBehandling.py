#!/usr/bin/env python3
"""Compare Helios ToF scans: Reference vs one or more Test scans inside the ROI.

No alignment: the same pixel is compared in both scans, so the part must not move.
  - Damage is split into connected regions (pixels deeper than NO_DAMAGE_MM; regions
    smaller than MIN_REGION_PX are ignored as noise).
  - Each region's depth = its REPORT_PERCENTILE percentile. The deepest pixels are usually
    edge pixels that read too deep (viewing angle, light bouncing off the wall); the
    percentile skips those.
  - Each region is classified on that depth; the scan gets the worst region's class.
For every test scan a PNG is saved in results/<test>_p<REPORT_PERCENTILE>.png:
difference | damage class.
Positive difference = Test surface farther from the camera (pit, material missing).
Negative difference = Test surface closer (raised, material added). Raised always counts
as no damage and is shown as 0.

Damage depth = difference perpendicular to the surface:
    No damage     category 0     depth <= NO_DAMAGE_MM
    Minor damage  category 1-3   depth <= MINOR_MAX_MM
    Major damage  category 4-5   depth >  MINOR_MAX_MM
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy import ndimage

# =========================================================================== SETTINGS
REFERENCE = Path(__file__).parent / "captures/RefTest10"
TESTS = [Path(__file__).parent / "captures/MinDmgTest10",Path(__file__).parent / "captures/NoDmgTest10",Path(__file__).parent / "captures/MaxDmgTest10"]
OUTPUT_DIR = Path(__file__).parent / "results"

FRAMES = slice(None)             # which frames to use (slice(None) = all frames)
ROI = [132, 480, 195, 285]       # [x_min, x_max, y_min, y_max] in sensor pixels (col, row)
SMOOTH_PX = 5                    # median filter on the difference before classifying (1 = off)
NO_DAMAGE_MM = 1.0
MINOR_MAX_MM = 5.0
REPORT_PERCENTILE = 92           # region depth = this percentile of its pixels
MIN_REGION_PX = 20               # smaller regions are ignored as noise
# ====================================================================================

CLASSES = ["No damage (cat. 0)", "Minor damage (cat. 1-3)", "Major damage (cat. 4-5)"]
PLY_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("pixel", "<u4")])


def read_ply(path):
    """One capture-script .ply -> (vertex array, image width)."""
    with open(path, "rb") as f:
        width = n = None
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            parts = line.split()
            if parts[:2] == ["comment", "width"]:
                width = int(parts[2])
            elif parts[:2] == ["element", "vertex"]:
                n = int(parts[2])
        return np.fromfile(f, dtype=PLY_DTYPE, count=n), width


def load_scan(folder):
    """Per-pixel median xyz (mm) over the chosen frames, ROI only. NaN = no data."""
    files = sorted(Path(folder).glob("frame_*.ply"))[FRAMES]
    if not files:
        raise SystemExit(f"No frame_*.ply files in {folder} for the chosen FRAMES")
    x0, x1, y0, y1 = ROI
    stack = np.full((len(files), y1 - y0 + 1, x1 - x0 + 1, 3), np.nan, np.float32)
    for k, path in enumerate(files):
        d, width = read_ply(path)
        row, col = np.divmod(d["pixel"].astype(np.int64), width)
        inside = (row >= y0) & (row <= y1) & (col >= x0) & (col <= x1)
        stack[k, row[inside] - y0, col[inside] - x0] = np.column_stack(
            (d["x"], d["y"], d["z"]))[inside]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN pixels are expected
        xyz = np.nanmedian(stack, axis=0)
    xyz[np.isnan(stack[..., 2]).mean(axis=0) > 0.5] = np.nan  # valid in < half the frames
    print(f"{folder}: {len(files)} frames, {np.isfinite(xyz[..., 2]).sum()} valid ROI pixels")
    return xyz


def cos_incidence(xyz, ray, step=2):
    """cos(angle between the surface normal and the camera ray) per pixel."""
    dx = np.full_like(xyz, np.nan)
    dy = np.full_like(xyz, np.nan)
    dx[:, step:-step] = xyz[:, 2 * step:] - xyz[:, :-2 * step]
    dy[step:-step] = xyz[2 * step:] - xyz[:-2 * step]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.clip(np.abs(np.sum(n * ray, axis=2)), 0, 1)


def depth_difference(xyz_ref, xyz_test):
    """Test - Reference (mm) at the same pixel, along the camera ray, made perpendicular
    to the surface with cos(incidence angle)."""
    ray = xyz_ref / np.linalg.norm(xyz_ref, axis=2, keepdims=True)
    return np.sum((xyz_test - xyz_ref) * ray, axis=2) * cos_incidence(xyz_ref, ray)


def smooth(img, size):
    """NaN-aware median filter (NaNs stay NaN)."""
    if size <= 1:
        return img
    out = ndimage.median_filter(np.nan_to_num(img), size=size)
    out[np.isnan(img)] = np.nan
    return out


def find_regions(depth):
    """Connected damage regions: pixels deeper than NO_DAMAGE_MM, regions smaller than
    MIN_REGION_PX ignored (noise / edge specks)."""
    lab, n = ndimage.label(np.nan_to_num(depth) > NO_DAMAGE_MM)
    return [m for m in (lab == i for i in range(1, n + 1)) if m.sum() >= MIN_REGION_PX]


def classify(value):
    """Depth (mm) -> class index 0 / 1 / 2."""
    return 0 if value <= NO_DAMAGE_MM else (1 if value <= MINOR_MAX_MM else 2)


def region_stats(depth, regions):
    """Per region: reported depth (REPORT_PERCENTILE of its pixels, mm), class and position."""
    x0, _, y0, _ = ROI
    rows = []
    for k, m in enumerate(regions, 1):
        d = float(np.percentile(depth[m], REPORT_PERCENTILE))
        rr, cc = np.nonzero(m)
        rows.append(dict(region=k, pixels=int(m.sum()),
                         cols=f"{cc.min() + x0}-{cc.max() + x0}", rows=f"{rr.min() + y0}-{rr.max() + y0}",
                         depth=d, cls=classify(d), mask=m, centre=(cc.mean() + x0, rr.mean() + y0)))
    return rows


def save_png(path, diff, stats, title):
    x0, x1, y0, y1 = ROI
    extent = [x0 - 0.5, x1 + 0.5, y1 + 0.5, y0 - 0.5]        # axes in sensor pixels
    lim = max(float(np.nanpercentile(diff, 98)), NO_DAMAGE_MM)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), constrained_layout=True)
    cm = plt.get_cmap("Reds").copy()
    cm.set_bad("lightgray")
    im = axes[0].imshow(diff, cmap=cm, vmin=0, vmax=lim, extent=extent,
                        interpolation="nearest")
    axes[0].set_title("Test - Reference (mm)   red = deeper   (raised set to 0)")
    fig.colorbar(im, ax=axes[0], shrink=0.9)

    # class map: every pixel of a region gets the region's class
    cls = np.full(diff.shape, -1, np.int8)
    cls[np.isfinite(diff)] = 0
    for s in stats:
        cls[s["mask"]] = s["cls"]
    colors = ["lightgray", "#d9f0d3", "#fdae61", "#d7191c"]
    axes[1].imshow(cls + 1, cmap=ListedColormap(colors), vmin=0, vmax=3, extent=extent,
                   interpolation="nearest")
    for s in stats:
        axes[1].annotate(f"#{s['region']}  p{REPORT_PERCENTILE} {s['depth']:.2f} mm", s["centre"],
                         ha="center", va="center", fontsize=8,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, lw=0))
    axes[1].set_title(f"Damage class per region (from region p{REPORT_PERCENTILE})")
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors],
                   ["No data"] + CLASSES, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    xyz_ref = load_scan(REFERENCE)
    for test_dir in TESTS:
        diff = depth_difference(xyz_ref, load_scan(test_dir))
        depth = smooth(diff, SMOOTH_PX)
        stats = region_stats(depth, find_regions(depth))
        diff = np.where(diff < 0, 0, diff)                    # raised = no damage: show as 0

        worst = max(stats, key=lambda s: s["depth"], default=None)
        verdict = CLASSES[worst["cls"]] if worst else CLASSES[0]
        reported = f"{worst['depth']:.2f} mm" if worst else "-"
        title = (f"{test_dir.name} vs {REFERENCE.name}:  {verdict}  |  "
                 f"depth (p{REPORT_PERCENTILE}) {reported}")
        print(f"  -> {title}")
        if stats:
            print(f"     {'#':>2} {'pixels':>6} {'cols':>9} {'rows':>9} "
                  f"{'p' + str(REPORT_PERCENTILE):>6}  class")
            for s in stats:
                print(f"     {s['region']:>2} {s['pixels']:>6} {s['cols']:>9} {s['rows']:>9} "
                      f"{s['depth']:>6.2f}  {CLASSES[s['cls']]}")
        else:
            print(f"     no region of >= {MIN_REGION_PX} px deeper than {NO_DAMAGE_MM} mm")
        save_png(OUTPUT_DIR / f"{test_dir.name}_p{REPORT_PERCENTILE}.png", diff, stats, title)


if __name__ == "__main__":
    main()
