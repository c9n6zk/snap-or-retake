"""The four folds of a config on Modal's GPUs, one GPU per fold, all at once; steered from the laptop.

    .venv/bin/modal run --detach kaggle/modal_app.py --config configs/<name>.yaml --out models/<name> [--folds 0,1,2,3|all]
    .venv/bin/modal volume get snap-data runs/<name> models/      # the results, once the run is done

The data comes from the Modal volume `snap-data`, uploaded once: raw/train.csv and raw/sample_submission.csv, and the
sheets already rectified on the laptop (work/sheet2/{train,test}_1448, src/sheet.py), so no GPU time goes on preparing
them. The code is the committed repository (git HEAD), packed when the run starts. Each fold trains in its own container
(`train_fold`); when the four are done, `finish` scores them with the config's test-time augmentation and writes the
test predictions. Everything lands in the volume under runs/<name>/ (checkpoints, *_val.csv, logs, tta/, submissions/,
cost.json with the GPU time). A hard `timeout` per container keeps a stuck run from spending the free credits.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
GPU_PRICE = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "A100": 2.10, "A100-80GB": 2.50, "H100": 3.95}  # $/h, Modal 2026
CPU, MEMORY = 3.0, 12288          # cores and MiB per fold container: the data loader, not more
FOLD_TIMEOUT = 2 * 3600           # seconds: a fold that takes longer is cut off, whatever it costs
GPU = "L4"                        # 24 GB, bfloat16, about twice a T4; change here for another type (GPU_PRICE)


def _code_dir() -> str:
    """The committed code (git HEAD), unpacked into a temporary folder that the image mounts."""
    d = tempfile.mkdtemp(prefix="snap-code-")
    subprocess.run(f"git -C '{REPO}' archive HEAD src configs scripts kaggle requirements.txt | tar -x -C '{d}'",
                   shell=True, check=True)
    return d


app = modal.App("snap-or-retake")
volume = modal.Volume.from_name("snap-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "timm==1.0.20", "huggingface_hub==0.36.2",
                 "opencv-python-headless==4.10.0.84", "numpy==1.26.4", "pandas==2.2.3", "scipy==1.14.1",
                 "scikit-learn==1.5.2", "pillow==10.4.0", "pyyaml==6.0.2", "wandb==0.18.3")
    .env({"PYTHONPATH": "/root/repo", "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled",
          "TORCH_HOME": "/vol/cache/torch", "HF_HOME": "/vol/cache/hf"})
)
if modal.is_local():
    image = image.add_local_dir(_code_dir(), "/root/repo")


def _setup() -> None:
    """The repository's data/ pointing at the volume, as the code expects it."""
    os.chdir("/root/repo")
    os.makedirs("data/work", exist_ok=True)
    links = [("data/raw", "/vol/raw")] + [(f"data/work/{d}", f"/vol/work/{d}") for d in sorted(os.listdir("/vol/work"))
                                          if d.startswith("sheet")]     # sheet2 (bilinear), sheet4 (bicubic, data.rectify)
    for link, target in links:
        if not os.path.lexists(link):
            os.symlink(target, link)


def _sh(cmd: str) -> str:
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-2000:], flush=True)
    if r.returncode:
        raise RuntimeError(f"{cmd} failed with code {r.returncode}")
    return r.stdout


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, volumes={"/vol": volume}, timeout=FOLD_TIMEOUT)
def train_fold(config: str, out: str, fold: str) -> dict:
    """One fold (or "all") of a config on one GPU; its checkpoint, *_val.csv and log into the volume."""
    _setup()
    dst = f"/vol/runs/{Path(out).name}"
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    log = _sh(f"python -m src.train --fold {fold} --config {config} --out {dst} 2>&1")
    open(f"{dst}/fold{fold}.log", "w").write(log)
    volume.commit()
    return {"fold": fold, "seconds": time.time() - t0,
            "result": [l for l in log.splitlines() if "validation RMSE" in l or "->" in l][-2:]}


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEMORY, volumes={"/vol": volume}, timeout=3600)
def finish(config: str, out: str, folds: str) -> dict:
    """The out-of-fold score with and without TTA, and the test predictions (per fold and their mean)."""
    import yaml
    _setup()
    volume.reload()
    name, dst = Path(out).name, f"/vol/runs/{Path(out).name}"
    tta = yaml.safe_load(open(config)).get("predict", {}).get("tta", "none")
    t0 = time.time()
    os.makedirs(f"{dst}/submissions", exist_ok=True)
    report = {}
    if folds == "all":
        ck = next(Path(dst).glob("*_foldall_*.pt"))
        _sh(f"python -m src.predict {ck} --tta {tta} --out {dst}/submissions/{name}_all.csv")
    elif sorted(folds.split(",")) == ["0", "1", "2", "3"]:
        report["oof"] = _sh(f"python scripts/oof.py {dst}").strip().splitlines()[-1]
        if tta != "none":
            _sh(f"python scripts/tta_val.py {dst} --tta {tta} --out {dst}/tta")
            report["oof_tta"] = _sh(f"python scripts/oof.py {dst}/tta").strip().splitlines()[-1]
        _sh(f"python -m src.predict {dst}/*_fold?_*.pt --tta {tta} --out {dst}/submissions/{name}_tta.csv")
        for ck in sorted(Path(dst).glob("*_fold?_*.pt")):
            k = str(ck).split("_fold")[1][0]
            _sh(f"python -m src.predict {ck} --tta {tta} --out {dst}/submissions/{name}_fold{k}.csv")
    report["finish_seconds"] = time.time() - t0
    volume.commit()
    return report


@app.function(image=image, volumes={"/vol": volume}, timeout=4 * 3600)
def orchestrate(config: str, out: str, folds: str) -> dict:
    """The folds in parallel, then `finish`, then the cost; remote, so the laptop need not stay connected."""
    ks = ["all"] if folds == "all" else folds.split(",")
    results = list(train_fold.map([config] * len(ks), [out] * len(ks), ks, return_exceptions=True))
    ok = [r for r in results if isinstance(r, dict)]
    report = {"config": config, "gpu": GPU, "folds": [r if isinstance(r, dict) else repr(r) for r in results]}
    if len(ok) == len(ks):
        try:
            report.update(finish.remote(config, out, folds))
        except Exception as e:                # the cost is still recorded
            report["finish_error"] = repr(e)
    gpu_h = (sum(r["seconds"] for r in ok) + report.get("finish_seconds", 0)) / 3600
    report["gpu_hours"] = round(gpu_h, 2)
    report["cost_usd"] = round(gpu_h * (GPU_PRICE[GPU] + CPU * 0.0473 + MEMORY / 1024 * 0.0080), 2)
    dst = f"/vol/runs/{Path(out).name}"
    os.makedirs(dst, exist_ok=True)
    json.dump(report, open(f"{dst}/cost.json", "w"), indent=1)
    volume.commit()
    return report


@app.local_entrypoint()
def main(config: str, out: str, folds: str = "0,1,2,3"):
    print(json.dumps(orchestrate.remote(config, out, folds), indent=1))
