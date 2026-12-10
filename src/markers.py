"""The sheet rectified from the painted-out markers: a fourth view, found without training anything.

The course's labelling pipeline rectified each photograph to a flat A4 with the four ArUco markers near the corners of
the sheet, and the markers were then painted out of the released photographs. The paint carries no sensor noise: in a
map of the local noise (the standard deviation of a high-pass of the photograph) each marker is a quiet square, on about
four photographs in five clearly enough to find. Marker detection and perspective rectification from the pixels are
allowed at prediction time (practices/README.md, section 2); only the markers' places are used, nothing that tells one
sheet from another.

For each photograph a corner detector's sheet (the prior) puts the noise map into the sheet's frame; near each of the
four places where the markers sit in that frame (LAYOUT) the quietest box is found, then a square is fitted to it, the
one whose noise is lowest against a thin band just outside it (the paint has a sharp edge). `ratio` is that noise ratio,
the worst of the four is the photograph's confidence. A photograph whose four ratios are all below `--threshold` is
warped by the homography that takes its four marker centres to LAYOUT, into the same 1024 x 1448 frame as the detectors'
sheets; any other photograph is left out of the cache, and src/predict.py and scripts/tta_val.py average it over the
views that hold it (row 83).

    python -m src.markers rectify --prior data/work/sheet2 --splits test --work data/work/sheet20
    python -m src.markers rectify --prior data/work/sheet11 --splits train --work data/work/sheet20   # row 83's validation:
                                                                    # the prior a detector that never saw fold 0
    python -m src.markers fit --prior data/work/sheet11 --frame data/work/sheet2   # LAYOUT, from the training photographs
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.sheet import A4, MARGIN, RAW

W, H = A4
MX, MY = MARGIN * W, MARGIN * H
DST = np.array([[MX, MY], [W - MX, MY], [W - MX, H - MY], [MX, H - MY]], np.float32)
# where the four markers sit in the detectors' sheet frame: the median of the confident detections on the training
# photographs in data/work/sheet2's frame (`fit`); top-left, top-right, bottom-right, bottom-left
LAYOUT = np.array([[127.89799499511719, 160.3994903564453], [894.2603759765625, 159.8141632080078],
                   [896.9091186523438, 1307.2154541015625], [124.37831115722656, 1308.2818603515625]], np.float32)
SEARCH = np.array([[113, 144], [911, 144], [911, 1304], [113, 1304]], np.float32)   # the search windows' centres
HALF, COARSE, BAND = 70, 51, 8
SIZES = np.arange(45, 106, 4)                # marker sizes tried, in the sheet frame's pixels
THRESHOLD = 0.8
CORNERS = [f"{a}{k}" for k in range(4) for a in "xy"]
MARKS = [f"m{a}{k}" for k in range(4) for a in "xy"]


def page_matrix(corners: np.ndarray, w: int, h: int) -> np.ndarray:
    """Photograph -> sheet frame for corners as fractions of width and height, ordered as src.sheet.rectify orders them."""
    q = corners.reshape(4, 2) * [w, h]
    horiz = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])
    vert = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
    if horiz > vert:
        q = np.roll(q, -1, axis=0)
    return cv2.getPerspectiveTransform(q.astype(np.float32), DST)


def noise_sd(im: np.ndarray, sigma: float = 1.5, win: int = 15) -> np.ndarray:
    """The local standard deviation of the photograph's high-pass: the sensor noise, which the paint lacks."""
    im = im.astype(np.float32)
    hp = im - cv2.GaussianBlur(im, (0, 0), sigma)
    return np.sqrt(np.maximum(cv2.blur(hp * hp, (win, win)), 0))


def _boxmean(I, V, cy, cx, h):
    Hh, Ww = I.shape[0] - 1, I.shape[1] - 1
    y0, y1 = np.clip(cy - h, 0, Hh), np.clip(cy + h + 1, 0, Hh)
    x0, x1 = np.clip(cx - h, 0, Ww), np.clip(cx + h + 1, 0, Ww)
    return I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0], V[y1, x1] - V[y0, x1] - V[y1, x0] + V[y0, x0]


def find(path: str, corners: np.ndarray) -> dict:
    """The four marker centres in the photograph (mx0, my0, ...), their sizes and noise ratios, from the prior corners."""
    cv2.setNumThreads(1)
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    m = page_matrix(np.asarray(corners, float), w, h)
    sd = cv2.warpPerspective(noise_sd(im), m, A4, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    valid = sd >= 0
    inside = np.zeros_like(valid)
    inside[int(MY) + 6:int(H - MY) - 6, int(MX) + 6:int(W - MX) - 6] = True
    valid &= inside
    med = np.median(sd[valid]) if valid.any() else 1.0
    s = np.where(valid, np.minimum(sd / max(med, 1e-6), 1.6), 0).astype(np.float64)   # text edges cannot fake a quiet square
    I, V = cv2.integral(s), cv2.integral(valid.astype(np.float64))
    out = {"w": w, "h": h}
    minv = np.linalg.inv(m)
    for k, (lx, ly) in enumerate(SEARCH):
        ys = np.arange(int(ly) - HALF, int(ly) + HALF + 1, 2)
        xs = np.arange(int(lx) - HALF, int(lx) + HALF + 1, 2)
        cy, cx = np.meshgrid(ys, xs, indexing="ij")
        si, ni = _boxmean(I, V, cy, cx, COARSE // 2)
        so, no = _boxmean(I, V, cy, cx, 3 * COARSE // 2)
        ok = (ni == COARSE ** 2) & (no > 0.6 * (3 * COARSE) ** 2)
        rc = np.where(ok, (si / np.maximum(ni, 1)) / np.maximum((so - si) / np.maximum(no - ni, 1), 1e-6), 9)
        j = np.unravel_index(np.argmin(rc), rc.shape)
        y0, x0 = cy[j], cx[j]
        best = (9.0, x0, y0, 0)
        fy, fx = np.meshgrid(np.arange(y0 - 20, y0 + 21), np.arange(x0 - 20, x0 + 21), indexing="ij")
        for S in SIZES:
            hS = S // 2
            si, ni = _boxmean(I, V, fy, fx, hS)
            so, no = _boxmean(I, V, fy, fx, hS + BAND)
            band_n = no - ni
            okf = (ni == S * S) & (band_n > 0.8 * ((S + 2 * BAND) ** 2 - S * S))
            rf = np.where(okf, (si / np.maximum(ni, 1)) / np.maximum((so - si) / np.maximum(band_n, 1), 1e-6), 9)
            jj = np.unravel_index(np.argmin(rf), rf.shape)
            if rf[jj] < best[0]:
                best = (float(rf[jj]), int(fx[jj]), int(fy[jj]), int(S))
        ratio, px, py, S = best
        q = cv2.perspectiveTransform(np.array([[[px, py]]], np.float32), minv)[0, 0]
        out.update({f"mx{k}": q[0], f"my{k}": q[1], f"sx{k}": px, f"sy{k}": py, f"size{k}": S, f"ratio{k}": ratio,
                    f"coarse{k}": float(rc[j])})
    return out


def _find(args):
    split, i, c = args
    return {"image_id": i, **find(str(RAW / split / f"{i}.jpg"), c)}


def rectify(img: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """The photograph warped so that its four marker centres land on LAYOUT."""
    hm = cv2.getPerspectiveTransform(np.asarray(marks, np.float32).reshape(4, 2), LAYOUT)
    return cv2.warpPerspective(img, hm, A4, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(128, 128, 128))


def detect(prior: Path, split: str) -> pd.DataFrame:
    pr = pd.read_csv(prior / f"pred_{split}.csv")
    jobs = [(split, r["image_id"], np.array([r[c] for c in CORNERS], float)) for r in pr.to_dict("records")]
    with ProcessPoolExecutor(12) as ex:
        return pd.DataFrame(list(ex.map(_find, jobs, chunksize=8)))


def cmd_rectify(a) -> None:
    from concurrent.futures import ThreadPoolExecutor
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "rectify.txt").write_text("markers\n")
    for split in a.splits:
        det = detect(Path(a.prior), split)
        det.to_csv(work / f"markers_{split}.csv", index=False)
        det = det.set_index("image_id")
        sure = det.index[det[[f"ratio{k}" for k in range(4)]].max(1) < a.threshold]
        dst = work / f"{split}_{A4[1]}"
        dst.mkdir(parents=True, exist_ok=True)

        def one(i):
            img = cv2.imread(str(RAW / split / f"{i}.jpg"))
            cv2.imwrite(str(dst / f"{i}.jpg"), rectify(img, det.loc[i, MARKS].to_numpy(np.float32)),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

        with ThreadPoolExecutor(12) as ex:
            list(ex.map(one, list(sure)))
        print(f"{split}: {len(sure)} of {len(det)} photographs rectified from their markers -> {dst}", flush=True)


def cmd_fit(a) -> None:
    det = detect(Path(a.prior), "train").set_index("image_id")
    frame = pd.read_csv(Path(a.frame) / "pred_train.csv").set_index("image_id")
    sure = det.index[det[[f"ratio{k}" for k in range(4)]].max(1) < 0.6]
    pts = np.array([cv2.perspectiveTransform(det.loc[i, MARKS].to_numpy(np.float32).reshape(1, 4, 2),
                                             page_matrix(frame.loc[i, CORNERS].to_numpy(float), det.at[i, "w"], det.at[i, "h"]))[0]
                    for i in sure])
    print(f"{len(sure)} photographs; LAYOUT = {np.median(pts, 0).astype(np.float32).tolist()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["rectify", "fit"])
    p.add_argument("--prior", default="data/work/sheet2", help="a detector's cache: its pred_<split>.csv corners place the search")
    p.add_argument("--frame", default="data/work/sheet2", help="fit: the sheet frame LAYOUT is measured in")
    p.add_argument("--work", default="data/work/sheet20")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--threshold", type=float, default=THRESHOLD, help="the largest of the four noise ratios a photograph may have")
    a = p.parse_args()
    {"rectify": cmd_rectify, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
