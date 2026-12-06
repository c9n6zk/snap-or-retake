"""Where the sheet's four corners are in every training photograph: the targets of the corner detector.

The course rectified each photograph to a flat A4 from its fiducial markers before the OCR read it (practices/001.md,
section 3); the markers are painted out of the released photographs. Page detection and rectification from the pixels
are allowed at prediction time, so src/sheet.py learns to find the corners. Its training targets come from here:

* for each training page, the sharpest photograph whose sheet outline a simple threshold-and-quadrilateral search
  finds cleanly (corners inside the frame, A4-like proportions) is the page's reference, with that outline;
* every other photograph of the page is registered to the reference (SIFT matches, RANSAC homography), and the
  reference outline mapped through it is the photograph's sheet.

The page identity (`page_id`) only pairs a photograph with its reference here; it never reaches a model. No test
photograph is read.

    python scripts/sheet_labels.py          # data/work/sheet/corners.csv, one row per registered photograph
    python scripts/sheet_labels.py --runs 5 --out corners_med.csv   # the median of five registrations, with their spread
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/raw")
OUT = Path("data/work/sheet")
MATCH_SIDE = 1024  # SIFT runs on a copy with this long side
N_FEATURES = 6000
MIN_INLIERS = 40


def order(pts: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left in the photograph."""
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    a = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])      # clockwise from the left in image coordinates
    p = pts[np.argsort(a)]                                    # starts at the top-left-ish corner
    k = int(np.argmin(p.sum(1)))
    return np.roll(p, -k, axis=0)


def find_sheet(bgr: np.ndarray) -> tuple[np.ndarray | None, float]:
    """The sheet's corners (full resolution) and how well a quadrilateral fits it (1 = exactly).

    Several thresholds of whiteness (value minus saturation) are tried; the largest component that a
    quadrilateral fits best wins. Unreliable on any single photograph (a white wall or table merges with
    the page), which is why only each page's cleanest case is used.
    """
    h, w = bgr.shape[:2]
    s = 640 / max(h, w)
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    white = cv2.GaussianBlur(np.clip(hsv[..., 2] - hsv[..., 1], 0, 255).astype(np.uint8), (5, 5), 0)
    otsu, _ = cv2.threshold(white, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    total = white.shape[0] * white.shape[1]
    best, best_fit = None, 0.0
    for t in [otsu] + list(np.percentile(white, [30, 40, 50, 60, 70, 80])):
        bw = cv2.morphologyEx((white > t).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if not 0.15 * total < area < 0.92 * total:
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        for eps in (0.01, 0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quad = approx.reshape(4, 2).astype(np.float32)
                qa = cv2.contourArea(quad)
                fit = min(area, qa) / max(area, qa)
                if fit > best_fit:
                    best, best_fit = quad, fit
                break
    return (None, 0.0) if best is None else (order(best / s), best_fit)


def sheet_ok(quad: np.ndarray, shape) -> bool:
    """Corners inside the photograph and side lengths that an upright A4 seen in perspective can have."""
    h, w = shape[:2]
    if (quad[:, 0] < 8).any() or (quad[:, 1] < 8).any() or (quad[:, 0] > w - 8).any() or (quad[:, 1] > h - 8).any():
        return False
    top, bottom = np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])
    left, right = np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])
    ratio = (left + right) / (top + bottom)
    return 1.25 < ratio < 1.6 and max(top, bottom) / min(top, bottom) < 1.25 and max(left, right) / min(left, right) < 1.25


def features(gray: np.ndarray, side: int = MATCH_SIDE) -> tuple[np.ndarray, np.ndarray]:
    """SIFT keypoints (full-resolution coordinates) and descriptors, found on a copy with this long side."""
    s = side / max(gray.shape)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    kp, desc = cv2.SIFT_create(nfeatures=N_FEATURES).detectAndCompute(small, None)
    return np.array([k.pt for k in kp], np.float32) / s, desc


def homography(pts, desc, ref_pts, ref_desc):
    """Photograph -> reference photograph, or (None, inliers) when the match is too weak."""
    if desc is None or len(desc) < MIN_INLIERS:
        return None, 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, ref_desc, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, len(good)
    h, mask = cv2.findHomography(pts[[m.queryIdx for m in good]], ref_pts[[m.trainIdx for m in good]], cv2.RANSAC, 6.0)
    inliers = int(mask.sum()) if mask is not None else 0
    return (h if inliers >= MIN_INLIERS else None), inliers


def _page_job(a):
    """All photographs of one page: the reference outline, mapped into each of them.

    With `robust`, the reference outline is the median, corner by corner, of every clean outline the
    threshold search finds among the page's photographs, each mapped into the reference photograph
    through its homography: one photograph's outline that is a little off no longer shifts the labels
    of every photograph of its page the same way.
    """
    page_id, ids, candidates, robust, side = a
    ref = None
    for i in candidates:
        bgr = cv2.imread(str(RAW / "train" / f"{i}.jpg"), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        if not 1.3 < h / w < 1.8:
            continue
        quad, fit = find_sheet(bgr)
        if quad is not None and fit > 0.97 and sheet_ok(quad, bgr.shape):
            ref = (i, quad, *features(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), side))
            break
    if ref is None:
        return page_id, None, [], 0
    ref_id, ref_quad, ref_pts, ref_desc = ref
    found, outlines = [], [ref_quad]
    for i in ids:
        bgr = cv2.imread(str(RAW / "train" / f"{i}.jpg"), cv2.IMREAD_COLOR)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hh, inl = homography(*features(g, side), ref_pts, ref_desc)
        if hh is None:
            continue
        found.append((i, g.shape, inl, hh))
        if robust and i != ref_id:
            quad, fit = find_sheet(bgr)
            if quad is not None and fit > 0.97 and sheet_ok(quad, bgr.shape):
                outlines.append(order(cv2.perspectiveTransform(quad.reshape(1, 4, 2).astype(np.float64), hh)[0]))
    if robust and len(outlines) >= 3:
        ref_quad = np.median(np.stack(outlines), axis=0).astype(np.float32)
    rows = []
    for i, shape, inl, hh in found:
        q = cv2.perspectiveTransform(ref_quad.reshape(1, 4, 2).astype(np.float64), np.linalg.inv(hh))[0]
        q = order(q)
        rows.append([i, shape[1], shape[0], inl, *(q / [shape[1], shape[0]]).ravel().tolist(), ref_id,
                     *hh.ravel().tolist()])
    return page_id, ref_id, rows, len(outlines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--candidates", type=int, default=20)
    p.add_argument("--robust", action="store_true", help="the reference outline as the median of the page's clean outlines")
    p.add_argument("--out", default="corners.csv")
    p.add_argument("--runs", type=int, default=1, help="registrations per photograph; the corners are their median")
    args = p.parse_args()
    df = pd.read_csv(RAW / "train.csv")
    jobs = []
    for page_id, g in df.groupby("page_id"):
        sharp = g[g.eval_ok == 1].sort_values("usability", ascending=False).image_id[: args.candidates]
        jobs.append((int(page_id), list(g.image_id), list(sharp), args.robust))
    cols = (["image_id", "width", "height", "inliers"] + [f"{a}{k}" for k in range(4) for a in "xy"]
            + ["ref_id"] + [f"h{k}" for k in range(9)])        # h: the photograph -> reference homography
    xy = [f"{a}{k}" for k in range(4) for a in "xy"]
    runs = []
    # each run finds the SIFT keypoints at another scale (1024 px, then 64 px steps around it): the same photograph
    # registered from different keypoints
    sides = [MATCH_SIDE + 64 * (k - args.runs // 2) for k in range(args.runs)]
    for side in sides:
        with Pool(args.workers) as pool:
            got = list(pool.imap_unordered(_page_job, [j + (side,) for j in jobs]))
        runs.append(pd.DataFrame([r for _, _, rs, _ in got for r in rs], columns=cols).set_index("image_id"))
    out = runs[0].copy()
    if args.runs > 1:
        # the page's corners lie outside the matched text, so a small change of the keypoints moves them (one
        # photograph in fourteen by more than 1 % of the side): the corners are the median over the runs, and `spread` (the largest
        # distance of a run's corner from the median, as a share of the side) says how far to trust them
        ids_all = sorted(set.intersection(*[set(r.index) for r in runs]))
        stack = np.stack([r.loc[ids_all, xy].to_numpy() for r in runs])
        med = np.median(stack, axis=0)
        out = out.loc[ids_all]
        out[xy] = med
        out["spread"] = np.abs(stack - med).max(axis=(0, 2))
        print(f"spread over {args.runs} runs: median {np.median(out.spread) * 100:.2f} %, "
              f"above 2 %: {(out.spread > 0.02).sum()} photographs")
    out = out.reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / args.out, index=False)
    refs = {pid: ref for pid, ref, _, _ in got}   # the last run's
    if args.robust:
        n = [k for _, ref, _, k in got if ref is not None]
        print(f"outlines per page for the median: median {int(np.median(n))}, min {min(n)}")
    missing = [pid for pid, ref in refs.items() if ref is None]
    print(f"{len(out)} of {len(df)} photographs have a sheet -> {OUT / args.out}; "
          f"{len(refs) - len(missing)} of {len(refs)} pages have a reference; without one: {missing}")


if __name__ == "__main__":
    main()
