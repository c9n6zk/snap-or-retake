"""The four folds of one config on a Kaggle GPU kernel, two folds at a time on the two T4s.

Pushed by kaggle/push.sh, which fills in JOB below, uploads this repository's committed code (no
data) as a new version of a private Kaggle dataset, and starts this file as a private script kernel.
The kernel expects under /kaggle/input: the competition (test/, sample_submission.csv), the course's
training dataset (train.csv, train/), the code dataset, and, optionally, a dataset holding
torchvision's ImageNet weights (hub/checkpoints/*.pth), so that no download is needed. The results
(the four *_val.csv, logs and checkpoints, the out-of-fold RMSE) land in /kaggle/working/out, for
`kaggle kernels output`.
"""
import atexit
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

JOB = {"config": "configs/convnext_tiny_768_rect.yaml", "out": "models/convnext_tiny_768_rect",
       "folds": [0, 1, 2, 3], "num_workers": 2}   # <- written by kaggle/push.sh

WORK = Path("/kaggle/working")
REPO = WORK / "repo"


@atexit.register
def leave_only_out() -> None:
    """Whatever happens, only out/ stays in /kaggle/working: kernels output fetches all of it,
    and the repository copy with its resized photographs and the weights cache is a gigabyte."""
    dst = WORK / "out"
    dst.mkdir(exist_ok=True)
    for f in WORK.glob("fold*.log"):
        shutil.copy(f, dst)
        f.unlink()
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.rmtree(WORK / ".cache", ignore_errors=True)


def find(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"{name} not found under /kaggle/input: is that input attached?"
    return hits[0]


def sh(cmd: str, **env) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, env={**ENV, **env})


# 1. the code: the committed repository, from the code dataset (Kaggle usually unpacks the zip itself)
hits = sorted(glob.glob("/kaggle/input/**/src/train.py", recursive=True))
if hits:
    shutil.copytree(Path(hits[0]).parent.parent, REPO, dirs_exist_ok=True)
else:
    shutil.unpack_archive(find("code.zip"), REPO)
os.chdir(REPO)
ENV = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled",
       "TORCH_HOME": str(WORK / ".cache" / "torch")}

# 2. the data, linked where the code expects it
train_csv, sample = find("train.csv"), find("sample_submission.csv")
links = {"train.csv": train_csv, "train": os.path.join(os.path.dirname(train_csv), "train"),
         "sample_submission.csv": sample, "test": os.path.join(os.path.dirname(sample), "test")}
os.makedirs("data/raw", exist_ok=True)
for name, src in links.items():
    assert os.path.exists(src), src
    if not os.path.lexists(f"data/raw/{name}"):
        os.symlink(src, f"data/raw/{name}")
print({k: (len(os.listdir(v)) if os.path.isdir(v) else v) for k, v in links.items()}, flush=True)

# 3. ImageNet weights from an attached dataset, if there is one (otherwise torchvision downloads them)
checkpoints = WORK / ".cache" / "torch" / "hub" / "checkpoints"
checkpoints.mkdir(parents=True, exist_ok=True)
for p in glob.glob("/kaggle/input/**/*.pth", recursive=True):
    shutil.copy(p, checkpoints)
print("weights on hand:", sorted(p.name for p in checkpoints.iterdir()), flush=True)

# 4. the config for this machine: fewer loader workers, two runs share four CPU cores
cfg = yaml.safe_load(open(JOB["config"], encoding="utf-8"))
cfg["train"]["num_workers"] = JOB.get("num_workers", 2)
if str(cfg["model"].get("name", "")).startswith("timm/"):   # the version the laptop runs (requirements.txt)
    subprocess.run("pip install -q timm==1.0.20", shell=True, check=True)
config = Path(JOB["config"]).with_name(Path(JOB["config"]).stem + "_kaggle.yaml")
yaml.safe_dump(cfg, open(config, "w", encoding="utf-8"), sort_keys=False)
if cfg["data"].get("sheet"):                                # the corner detector, from the weights dataset
    os.makedirs(os.path.dirname(cfg["data"]["sheet"]), exist_ok=True)
    shutil.copy(find(os.path.basename(cfg["data"]["sheet"])), cfg["data"]["sheet"])
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh(f"python -m src.prepare --config {config}")
sh(f"python scripts/sanity.py --config {config} --n {cfg['train']['batch_size'] // int(cfg['train'].get('accumulate', 1))}")

# 5. the folds, as many at a time as there are GPUs
gpus = max(1, len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines()))
pending, running, out = list(JOB["folds"]), {}, JOB["out"]
started = time.time()
while pending or running:
    busy = {gpu for _, gpu in running.values()}
    while pending and len(running) < gpus:
        gpu = next(g for g in range(gpus) if g not in busy)
        k = pending.pop(0)
        log = open(WORK / f"fold{k}.log", "w")
        proc = subprocess.Popen(f"python -m src.train --fold {k} --config {config} --out {out}", shell=True,
                                env={**ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}, stdout=log, stderr=subprocess.STDOUT)
        running[k] = (proc, gpu)
        busy.add(gpu)
        print(f"fold {k} started on GPU {gpu} at {time.time() - started:.0f} s", flush=True)
    time.sleep(30)
    for k, (proc, gpu) in list(running.items()):
        if proc.poll() is not None:
            del running[k]
            tail = open(WORK / f"fold{k}.log").read().splitlines()[-25:]
            print(f"fold {k} finished with code {proc.returncode} at {time.time() - started:.0f} s\n  " + "\n  ".join(tail), flush=True)
            if proc.returncode:
                sys.exit(f"fold {k} failed")

# 6. the out-of-fold RMSE, the same with the config's test-time augmentation, the test predictions
dst = WORK / "out"
dst.mkdir(exist_ok=True)
name = Path(out).name
tta = cfg.get("predict", {}).get("tta", "none")
if JOB["folds"] == ["all"]:
    # the final model of a recipe: trained on every photograph, nothing left to validate on; its
    # test predictions (with the config's TTA) are what gets submitted
    ck = next(Path(out).glob("*_foldall_*.pt"))
    sh(f"python -m src.predict {ck} --tta {tta} --out submissions/{name}_all.csv")
    (dst / "submissions").mkdir(exist_ok=True)
    shutil.copy(f"submissions/{name}_all.csv", dst / "submissions")
if sorted(JOB["folds"]) == [0, 1, 2, 3]:
    sh(f"python scripts/oof.py {out}")
    sh(f"python -m src.predict {out}/*_fold?_*.pt --tta none --out submissions/{name}.csv")
    if tta != "none":
        sh(f"python scripts/tta_val.py {out} --tta {tta} --out {out}_tta")
        sh(f"python scripts/oof.py {out}_tta")
        sh(f"python -m src.predict {out}/*_fold?_*.pt --tta {tta} --out submissions/{name}_tta.csv")
        (dst / "tta").mkdir(exist_ok=True)
        for f in Path(f"{out}_tta").glob("*_val.csv"):
            shutil.copy(f, dst / "tta")
    # each fold model's own test predictions (with TTA): the honest source of a next
    # pseudo-label round, since fold k's model never saw fold k's photographs
    for ck in sorted(Path(out).glob("*_fold?_*.pt")):
        k = str(ck).split("_fold")[1][0]
        sh(f"python -m src.predict {ck} --tta {tta} --out submissions/{name}_fold{k}.csv")
    (dst / "submissions").mkdir(exist_ok=True)
    for f in Path("submissions").glob(f"{name}*.csv"):
        shutil.copy(f, dst / "submissions")

# 7. everything worth downloading into out/ (leave_only_out removes the rest at exit)
for f in list(Path(out).glob("*")) + [config]:
    shutil.copy(f, dst)
os.chdir(WORK)
print("done:", sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file()), flush=True)
