"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str, cache_size: int | None = None) -> Path:
    size = cache_size or cfg["data"]["cache_size"]
    return Path(cfg["data"]["work"]) / f"{split}_{size}" / f"{image_id}.jpg"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike.

    A photograph that is already no larger than `size` is copied byte for byte:
    re-encoding it would change the JPEG noise and blockiness that the network
    may read as part of the quality. (The released photographs have their long
    side at 2048 px, so a `cache_size` of 2048 is the originals themselves.)
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src)
    if max(im.size) <= size:
        im.close()
        shutil.copyfile(src, dst)
        return
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    im.save(dst, quality=95)


def canvas(size: int, aspect: float = 1.0) -> tuple[int, int]:
    """Height and width of what the network sees: a square of `size` (aspect 1, the reference),
    or an upright rectangle `size` high and `aspect` times that wide (0.75: the 3:4 of most phones)."""
    return size, int(round(size * aspect))


def flatten_light(img: np.ndarray) -> np.ndarray:
    """The smooth brightness of the page divided out, as the course's label chain did before the OCR (practices/001.md,
    section 3, step 4): a closing removes the ink, a blur leaves the gradient, the image is divided by it. At a
    quarter of the resolution for speed; the division is at full resolution, so no detail is lost."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    bg = cv2.GaussianBlur(bg, (0, 0), 4)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(img.astype(np.float32) / np.maximum(bg, 1) * 235, 0, 255).astype(np.uint8)


def letterbox(path: Path, size: int, aspect: float = 1.0, color: bool = False, jitter: float = 0.0,
              flatten: bool = False) -> np.ndarray:
    """The photograph as grey uint8 of shape canvas(size, aspect): scaled to fit, centred on mid-grey.
    With `color`, RGB uint8 of shape (height, width, 3) instead: the ImageNet networks were trained on
    colour, and the paper's tint, a yellow lamp or a blue shadow are information the grey copy drops.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it.

    On an upright canvas (aspect < 1) a landscape photograph is first turned by
    90 degrees, so that a 3:4 page fills the canvas instead of a quarter of a
    square being grey border: the same pixels buy a third more resolution. The
    label does not depend on which way the phone was held, because the OCR
    pipeline rectified the page before reading it (lab 1).
    """
    im = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if color:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    H, W = canvas(size, aspect)
    if W < H and im.shape[1] > im.shape[0]:
        im = np.ascontiguousarray(np.rot90(im))
    if flatten:                              # data.flatten: the label chain's illumination correction, at train and test
        im = flatten_light(im)
    if jitter > 0:
        # augmentation (train.perspective): each corner moved by up to `jitter` of the side, as a
        # corner detector that is a little off would place it; bicubic at the cache's full resolution,
        # before the area-averaging resize below: measured on 40 sheets, the Laplacian variance of the
        # result is 0.994 of the unwarped one's (bilinear: 0.724), so no blur is added to what the
        # label measures
        h, w = im.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = (src + np.random.uniform(-jitter, jitter, (4, 2)) * [w, h]).astype(np.float32)
        im = cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(GREY,) * 3 if color else GREY)
    return place(im, H, W, color)


def place(im: np.ndarray, H: int, W: int, color: bool = False) -> np.ndarray:
    """An image scaled to fit the H x W canvas (area averaging when shrinking) and centred on mid-grey: the last
    step of `letterbox`, also for an image made in memory (scripts/blur_pretext.py)."""
    h, w = im.shape[:2]
    s = min(H / h, W / w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    out = np.full((H, W, 3) if color else (H, W), GREY, np.uint8)
    top, left = (H - h) // 2, (W - w) // 2
    out[top:top + h, left:left + w] = im
    return out


def tiles(path: Path, n: int, size: int, color: bool = False, random: bool = False, margin: float = 0.1,
          flip: bool = False) -> np.ndarray:
    """`n` windows of `size` x `size` pixels cut from the photograph at its native resolution, as
    uint8 (n, size, size) (or (n, size, size, 3) in colour): the fine blur and noise that a page
    scaled to 768 px no longer shows. The windows come from the middle of the photograph (a
    `margin` of its height and width left out on every side, where the page's surroundings
    usually are): at random places for training, on a regular grid for prediction, so that two
    predictions of one photograph are the same. A photograph smaller than the window is padded
    with grey. `flip` mirrors every window left-right (the training augmentation).
    """
    im = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if color:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    pad = [(0, max(0, size - h)), (0, max(0, size - w))] + [(0, 0)] * (im.ndim - 2)
    if pad[0][1] or pad[1][1]:
        im = np.pad(im, pad, constant_values=GREY)
        h, w = im.shape[:2]
    y0, y1 = int(h * margin), max(int(h * margin), h - size - int(h * margin))
    x0, x1 = int(w * margin), max(int(w * margin), w - size - int(w * margin))
    if random:
        ys = np.random.randint(y0, y1 + 1, size=n)
        xs = np.random.randint(x0, x1 + 1, size=n)
    else:
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        grid = [(int(y), int(x)) for y in np.linspace(y0, y1, rows) for x in np.linspace(x0, x1, cols)]
        ys, xs = zip(*grid[:n], strict=False)
    out = np.stack([im[y:y + size, x:x + size] for y, x in zip(ys, xs, strict=True)])
    return out[:, :, ::-1] if flip else out


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, height, width) in [0, 1].

    With `tiles` ((n, size, path of the native-resolution cache)), each item is a dict instead:
    "global", the letterboxed page as above, and "tiles", n windows of the page at native
    resolution as (n, 1, size, size), cut by `tiles()`.

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation);
    with `flip_vertical` also top-bottom with probability 1/2 (both flips
    together: the page turned by 180 degrees), and with `crop_min` below 1 a
    random window of the canvas, each side between `crop_min` and the whole,
    is kept at a random place on grey, the rest cut off. All of these move
    pixels; none of them changes a pixel's value. Nothing else: brightness,
    contrast and blur are what the label measures, so changing them would
    make a training example with the wrong label.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16, aspect: float = 1.0, flip_vertical: bool = False,
                 crop_min: float = 1.0, weights=None, color: bool = False, tiles=None, aux=None,
                 perspective: float = 0.0, flatten: bool = False, alt_paths=None):
        self.paths = list(paths)
        # data.views (training only): the same photograph from other rectification caches (other corner detectors),
        # one of them or the main one drawn at random each time: the corner detector's error as an augmentation
        self.alt_paths = None if not alt_paths else [list(p) for p in alt_paths]
        # model.aux side targets per photograph, (n, 3): standardised size, language, family index; NaN where
        # unknown (pseudo-labelled test photographs). With them each item has a fourth element.
        self.aux = None if aux is None else np.asarray(aux, np.float32)
        self.color = color
        self.tiles = tiles                      # None, or (n, size, [native-resolution path per photograph])
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        # a weight per photograph for the loss: 1 for a real training row, less for a
        # pseudo-labelled test photograph (src/loss.py); None means all 1
        self.weights = None if weights is None else np.asarray(weights, np.float32)
        self.size, self.aspect, self.augment, self.max_shift = size, aspect, augment, max_shift
        self.flip_vertical, self.crop_min = flip_vertical, crop_min
        self.perspective = perspective          # train.perspective: corners moved by up to this share of the side
        self.flatten = flatten                  # data.flatten: the smooth brightness divided out (flatten_light)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        path = self.paths[i]
        if self.augment and self.alt_paths:
            k = np.random.randint(len(self.alt_paths) + 1)
            path = path if k == 0 else self.alt_paths[k - 1][i]
        x = letterbox(path, self.size, self.aspect, self.color,
                      jitter=self.perspective if self.augment else 0.0, flatten=self.flatten)
        if self.augment:                        # the same moves on (H, W) and on (H, W, 3)
            H, W = canvas(self.size, self.aspect)
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            if self.flip_vertical and np.random.rand() < 0.5:
                x = x[::-1, :]
            if self.crop_min < 1.0:
                h, w = (int(round(n * np.random.uniform(self.crop_min, 1.0))) for n in (H, W))
                top, left = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
                out = np.full(x.shape, GREY, np.uint8)
                oy, ox = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
                out[oy:oy + h, ox:ox + w] = x[top:top + h, left:left + w]
                x = out
            s = self.max_shift
            if s:
                pad = np.pad(x, [(s, s), (s, s)] + [(0, 0)] * (x.ndim - 2), constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + H, dx:dx + W]
        x = np.ascontiguousarray(x)
        x = torch.from_numpy(x.transpose(2, 0, 1) if x.ndim == 3 else x[None]).float().div_(255)
        if self.tiles is not None:
            n, size, native = self.tiles
            t = tiles(native[i], n, size, self.color, random=self.augment,
                      flip=bool(self.augment and np.random.rand() < 0.5))
            t = np.ascontiguousarray(t)
            t = torch.from_numpy(t.transpose(0, 3, 1, 2) if t.ndim == 4 else t[:, None]).float().div_(255)
            x = {"global": x, "tiles": t}
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        w = torch.tensor(self.weights[i]) if self.weights is not None else torch.tensor(1.0)
        if self.aux is not None:
            return x, y, w, torch.from_numpy(self.aux[i])
        return x, y, w


def photos(cfg: dict, split: str, image_ids, targets=None, augment: bool = False,
           weights=None, aux=None) -> Photos:
    """The photographs of `image_ids` as the config's network sees them: from the config's resize
    cache, at its image size and canvas, augmented as it says. The one way train.py, predict.py
    and the checks build a dataset, so that they can never prepare an image differently.
    `split` may also be a list with one entry per photograph ("train" or "test")."""
    d, t = cfg["data"], cfg["train"]
    splits = [split] * len(image_ids) if isinstance(split, str) else list(split)
    pairs = list(zip(splits, image_ids, strict=True))
    tl = None
    if d.get("tiles"):                      # data.tiles: {n: 4, size: 384, cache_size: 2048}
        tl = (int(d["tiles"]["n"]), int(d["tiles"]["size"]),
              [cache_path(cfg, s, i, d["tiles"].get("cache_size", 2048)) for s, i in pairs])
    alt = None
    if augment and d.get("views"):          # data.views: other rectification caches, drawn at random while training
        alt = [[cache_path({**cfg, "data": {**d, "work": v}}, s, i) for s, i in pairs] for v in d["views"]]
    return Photos([cache_path(cfg, s, i) for s, i in pairs], targets,
                  size=d["image_size"], augment=augment, max_shift=t["max_shift"],
                  aspect=d.get("aspect", 1.0), flip_vertical=t.get("flip_vertical", False),
                  crop_min=t.get("crop_min", 1.0), weights=weights, color=d.get("color", False), tiles=tl, aux=aux,
                  perspective=t.get("perspective", 0.0), flatten=d.get("flatten", False), alt_paths=alt)


def to_device(x, dev: torch.device):
    """A batch to the device: a tensor, or the dict of tensors of a two-view model."""
    if isinstance(x, dict):
        return {k: v.to(dev, non_blocking=True) for k, v in x.items()}
    return x.to(dev, non_blocking=True)


def mirror(x, dims):
    """The left-right (or top-bottom) mirror of a batch, tensor or dict, for test-time augmentation."""
    if isinstance(x, dict):
        return {k: v.flip(dims) for k, v in x.items()}
    return x.flip(dims)


def pseudo_table(cfg: dict, fold: str) -> pd.DataFrame | None:
    """Test photographs with predicted labels to train on as well (semi-supervised learning on the
    unlabelled test images, allowed by the rules while training), or None.

    `data.pseudo` names a submission file (image_id, usability); `{fold}` in the name becomes the
    fold being trained, so that fold k learns only from labels predicted by models that never saw
    fold k's validation photographs, and the out-of-fold score stays honest. `data.pseudo_weight`
    (default 1) is each pseudo-labelled photograph's weight in the loss against a real one.
    """
    pattern = cfg["data"].get("pseudo")
    if not pattern:
        return None
    df = pd.read_csv(pattern.format(fold=fold))[["image_id", TARGET]]
    df["weight"] = float(cfg["data"].get("pseudo_weight", 1.0))
    return df


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
