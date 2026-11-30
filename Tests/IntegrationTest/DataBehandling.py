#!/usr/bin/env python3
"""Compare Helios ToF scans: Reference vs one or more Test scans inside the ROI.

For every test scan a PNG is saved in results/: difference | damage class.
Positive difference = Test surface farther from the camera (pit, material missing).
Negative difference = Test surface closer (raised, material added).

Damage depth = |difference| perpendicular to the surface:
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
from scipy.spatial import cKDTree

# =========================================================================== SETTINGS
REFERENCE = Path("captures/Reference4")
TESTS = [Path("captures/MaxDmg1")]
OUTPUT_DIR = Path(__file__).parent / "results"

FRAMES = slice(None)          # frame_0030 .. frame_0100  (slice(None) = all frames)
ROI = [132, 480, 195, 285]       # [x_min, x_max, y_min, y_max] in sensor pixels (col, row)
ALIGN = False                    # True = ICP-align Test to Reference first (object moved)
SMOOTH_PX = 3                   # median filter on the difference before classifying (1 = off)
NO_DAMAGE_MM = 1.0
MINOR_MAX_MM = 5.0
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


def normals(xyz, step=2):
    """Surface normals (towards the camera) and cos(incidence angle) per pixel."""
    dx = np.full_like(xyz, np.nan)
    dy = np.full_like(xyz, np.nan)
    dx[:, step:-step] = xyz[:, 2 * step:] - xyz[:, :-2 * step]
    dy[step:-step] = xyz[2 * step:] - xyz[:-2 * step]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n[np.sum(n * xyz, axis=2) > 0] *= -1                      # camera is at the origin
    ray = xyz / np.linalg.norm(xyz, axis=2, keepdims=True)
    return n, np.clip(-np.sum(n * ray, axis=2), 0, 1)


def rotation(rvec):
    """Rotation vector -> rotation matrix (Rodrigues)."""
    angle = np.linalg.norm(rvec)
    if angle < 1e-12:
        return np.eye(3)
    k = rvec / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def align_icp(src, dst, dst_n, iterations=100, max_corr_mm=20.0):
    """Robust point-to-plane ICP: (R, t) so that R @ src + t lies on dst.
    Points far off the surface (the damage) are left out, so only undamaged surface drives it."""
    tree = cKDTree(dst)
    R, t = np.eye(3), np.zeros(3)
    for _ in range(iterations):
        s = src @ R.T + t
        dist, idx = tree.query(s, distance_upper_bound=max_corr_mm)
        ok = np.isfinite(dist)
        s, n = s[ok], dst_n[idx[ok]]
        r = np.sum((s - dst[idx[ok]]) * n, axis=1)
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        keep = np.abs(r - np.median(r)) < max(2.5 * mad, 0.3)
        s, n, r = s[keep], n[keep], r[keep]
        L = float(np.mean(np.linalg.norm(s, axis=1)))         # scales rotation to mm
        A = np.hstack([np.cross(s, n) / L, n])
        H = A.T @ A
        x = np.linalg.solve(H + 1e-3 * np.trace(H) / 6 * np.eye(6), A.T @ -r)
        x[:3] /= L
        dR = rotation(x[:3])
        R, t = dR @ R, dR @ t + x[3:]
        if np.linalg.norm(x[:3]) < 1e-6 and np.linalg.norm(x[3:]) < 1e-3:
            break
    return R, t


def fit_projection(xyz):
    """Fit 3D point -> (col, row) in the ROI image from the measured points."""
    rows, cols = np.nonzero(np.isfinite(xyz[..., 2]))
    p = xyz[rows, cols]

    def terms(pts):
        a, b = pts[:, 0] / pts[:, 2], pts[:, 1] / pts[:, 2]
        return np.column_stack([np.ones_like(a), a, b, a * a, a * b, b * b,
                                a ** 3, a * a * b, a * b * b, b ** 3])
    T = terms(p)
    c_col = np.linalg.lstsq(T, cols, rcond=None)[0]
    c_row = np.linalg.lstsq(T, rows, rcond=None)[0]
    return lambda pts: (terms(pts) @ c_col, terms(pts) @ c_row)


def depth_difference(xyz_ref, xyz_test):
    """Align Test to Reference, return Test - Reference (mm) perpendicular to the surface."""
    n_ref, cos_inc = normals(xyz_ref)
    rows, cols = np.nonzero(np.isfinite(xyz_ref[..., 2]))
    p = xyz_ref[rows, cols]

    if not ALIGN:                                             # same pixel in both scans
        info = "no alignment"
        q = xyz_test[rows, cols]
    else:
        use = np.all(np.isfinite(n_ref), axis=2)
        src = xyz_test[np.isfinite(xyz_test[..., 2])]
        R, t = align_icp(src, xyz_ref[use], n_ref[use])
        angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        info = f"aligned: {np.linalg.norm(t):.2f} mm / {angle:.2f} deg"

        # Where does each reference surface point sit in the Test image? Compare along the ray.
        col_t, row_t = fit_projection(xyz_ref)((p - t) @ R)  # point in the Test frame
        q = np.column_stack([ndimage.map_coordinates(xyz_test[..., k], [row_t, col_t],
                                                     order=1, cval=np.nan) for k in range(3)])
        q = q @ R.T + t                                       # back in the Reference frame
    print(f"  {info}")

    ray = p / np.linalg.norm(p, axis=1, keepdims=True)
    diff = np.full(xyz_ref.shape[:2], np.nan, np.float32)
    diff[rows, cols] = np.sum((q - p) * ray, axis=1)
    return diff * cos_inc, info


def smooth(img, size):
    """NaN-aware median filter (NaNs stay NaN)."""
    if size <= 1:
        return img
    out = ndimage.median_filter(np.nan_to_num(img), size=size)
    out[np.isnan(img)] = np.nan
    return out


def save_png(path, diff, cls, title):
    x0, x1, y0, y1 = ROI
    extent = [x0 - 0.5, x1 + 0.5, y1 + 0.5, y0 - 0.5]        # axes in sensor pixels
    lim = max(float(np.nanpercentile(np.abs(diff), 98)), NO_DAMAGE_MM)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    cm = plt.get_cmap("RdBu_r").copy()
    cm.set_bad("lightgray")
    im = axes[0].imshow(diff, cmap=cm, vmin=-lim, vmax=lim, extent=extent,
                        interpolation="nearest")
    axes[0].set_title("Test - Reference (mm)   red = deeper, blue = raised")
    fig.colorbar(im, ax=axes[0], shrink=0.9)

    colors = ["lightgray", "#d9f0d3", "#fdae61", "#d7191c"]
    axes[1].imshow(cls + 1, cmap=ListedColormap(colors), vmin=0, vmax=3, extent=extent,
                   interpolation="nearest")
    axes[1].set_title("Damage class")
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors],
                   ["No data"] + CLASSES, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    xyz_ref = load_scan(REFERENCE)
    diffs = {}
    for test_dir in TESTS:
        xyz_test = load_scan(test_dir)
        diff, info = depth_difference(xyz_ref, xyz_test)

        depth = np.abs(smooth(diff, SMOOTH_PX))
        cls = np.full(diff.shape, -1, np.int8)                # -1 = no data
        cls[np.isfinite(depth)] = 0
        cls[depth > NO_DAMAGE_MM] = 1
        cls[depth > MINOR_MAX_MM] = 2
        max_depth = float(np.nanmax(depth))
        title = (f"{test_dir.name} vs {REFERENCE.name}:  {CLASSES[cls.max()]}  |  "
                 f"max depth {max_depth:.2f} mm  |  {info}")
        print(f"  -> {title}")
        save_png(OUTPUT_DIR / f"{test_dir.name}.png", diff, cls, title)
        diffs[test_dir.name] = diff
    return diffs


if __name__ == "__main__":
    diffs = main()