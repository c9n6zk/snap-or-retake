"""A config's folds on a Lightning AI Studio (one GPU per fold, in parallel), steered from the laptop; the Modal
runner's twin (kaggle/modal_app.py) for when the Modal credits are spent.

    uv run --with lightning-sdk==2026.12.2 lightning login                      # once, in a browser
    uv run --with lightning-sdk==2026.12.2 python kaggle/lightning_run.py setup    # once: data up, ~1 GB
    uv run --with lightning-sdk==2026.12.2 python kaggle/lightning_run.py run --config configs/<n>.yaml --out models/<n> \
        [--folds 0,1,2,3|all] [--machine L4_X_4]
    uv run --with lightning-sdk==2026.12.2 python kaggle/lightning_run.py status --out models/<n>
    uv run --with lightning-sdk==2026.12.2 python kaggle/lightning_run.py fetch --out models/<n>
    uv run --with lightning-sdk==2026.12.2 python kaggle/lightning_run.py stop

The Studio's own disk (/teamspace/studios/this_studio) keeps the data between runs: raw/train.csv,
raw/sample_submission.csv and the sheets rectified on the laptop (work/sheet2/{train,test}_1448, src/sheet.py), so
no GPU time goes on preparing them. The code is the committed repository (git HEAD), sent with each run. The folds
train at once, fold k on GPU k (a machine with as many GPUs as folds, e.g. L4_X_4), then the out-of-fold score, the
TTA and the test predictions as in modal_app.py's `finish`; everything lands in runs/<name>/ on the Studio. When the
script ends, the Studio stops itself, so an idle machine never spends the credits; `stop` does it from here too.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from lightning_sdk import Machine, Studio

REPO = Path(__file__).resolve().parent.parent
HOME = "/teamspace/studios/this_studio"
PIP = ("timm==1.0.20 huggingface_hub==0.36.2 opencv-python-headless==4.10.0.84 pandas scipy scikit-learn "
       "pillow pyyaml wandb==0.18.3")


def studio(args) -> Studio:
    return Studio(args.studio, teamspace=args.teamspace, create_ok=True)


def ensure_running(s: Studio, machine: str, interruptible: bool) -> None:
    want = getattr(Machine, machine)
    if str(s.status).lower().endswith("running") and s.machine == want:
        return
    if str(s.status).lower().endswith("running"):
        print(f"switching the Studio to {machine} ...", flush=True)
        s.switch_machine(want, interruptible=interruptible)
    else:
        print(f"starting the Studio on {machine} (interruptible={interruptible}) ...", flush=True)
        s.start(want, interruptible=interruptible)


def setup(args) -> None:
    """The data, once: a tar of the rectified sheets and the two tables, unpacked on the Studio's disk."""
    s = studio(args)
    ensure_running(s, "CPU", False)                # uploads land on the disk; no GPU needed for it
    with tempfile.TemporaryDirectory() as d:
        tar = Path(d) / "data.tar"
        with tarfile.open(tar, "w") as t:
            for p in ("data/raw/train.csv", "data/raw/sample_submission.csv",
                      "data/work/sheet2/train_1448", "data/work/sheet2/test_1448"):
                t.add(REPO / p, arcname=p)
        print(f"uploading {tar.stat().st_size / 2**20:.0f} MiB ...", flush=True)
        s.upload_file(str(tar), "data.tar")           # relative to the Studio's content root (HOME)
    out, code = s.run_with_exit_code(f"cd {HOME} && tar -xf data.tar && rm data.tar && "
                                     f"ls data/work/sheet2/train_1448 | wc -l && ls data/work/sheet2/test_1448 | wc -l && "
                                     f"pip install -q {PIP} && python -c 'import torch, timm; print(torch.__version__, "
                                     f"timm.__version__)'")
    print(out)
    s.stop()
    sys.exit(code)


def run(args) -> None:
    """The committed code up, the folds started in the background on their GPUs; returns at once."""
    name = Path(args.out).name
    folds = ["all"] if args.folds == "all" else args.folds.split(",")
    s = studio(args)
    ensure_running(s, args.machine, args.interruptible)
    with tempfile.TemporaryDirectory() as d:
        tar = Path(d) / "code.tar"
        subprocess.run(f"git -C '{REPO}' archive -o '{tar}' HEAD src configs scripts kaggle requirements.txt",
                       shell=True, check=True)
        s.upload_file(str(tar), "code.tar", progress_bar=False)
    tta = "hflip"
    dst = f"{HOME}/runs/{name}"
    lines = [
        "set -u",
        f"rm -rf {HOME}/repo && mkdir -p {HOME}/repo {dst} && tar -xf {HOME}/code.tar -C {HOME}/repo",
        f"cd {HOME}/repo && mkdir -p data/work && ln -sfn {HOME}/data/raw data/raw && "
        f"ln -sfn {HOME}/data/work/sheet2 data/work/sheet2",
        "export PYTHONPATH=. PYTHONUNBUFFERED=1 WANDB_MODE=disabled",
        f"python -c 'import timm' 2>/dev/null || pip install -q {PIP}",
        "start=$(date +%s)",
    ]
    for i, k in enumerate(folds):
        lines.append(f"CUDA_VISIBLE_DEVICES={i % max(1, args.gpus)} python -m src.train --fold {k} --config {args.config} "
                     f"--out {dst} > {dst}/fold{k}.log 2>&1 &")
        if args.gpus <= 1 or (i + 1) % args.gpus == 0:
            lines.append("wait")
    lines.append("wait")
    if folds == ["all"]:
        lines.append(f"python -m src.predict {dst}/*_foldall_*.pt --tta {tta} --out {dst}/{name}_all.csv > {dst}/finish.log 2>&1")
    elif sorted(folds) == ["0", "1", "2", "3"]:
        lines += [f"mkdir -p {dst}/submissions",
                  f"(python scripts/oof.py {dst} && python scripts/tta_val.py {dst} --tta {tta} --out {dst}/tta && "
                  f"python scripts/oof.py {dst}/tta && "
                  f"python -m src.predict {dst}/*_fold?_*.pt --tta {tta} --out {dst}/submissions/{name}_tta.csv && "
                  f"for c in {dst}/*_fold?_*.pt; do k=${{c##*_fold}}; k=${{k:0:1}}; "
                  f"python -m src.predict $c --tta {tta} --out {dst}/submissions/{name}_fold$k.csv; done) "
                  f"> {dst}/finish.log 2>&1"]
    lines += [f"echo \"seconds $(( $(date +%s) - start )) machine {args.machine}\" > {dst}/DONE",
              "python -c 'from lightning_sdk import Studio; Studio().stop()'"]
    script = "\n".join(lines) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(script)
    s.upload_file(f.name, f"run_{name}.sh", progress_bar=False)
    out, code = s.run_and_detach(f"nohup bash {HOME}/run_{name}.sh > {HOME}/run_{name}.log 2>&1 &", timeout=10)
    print(f"started {name} on {args.machine}: folds {','.join(folds)}; the Studio stops itself when done")


def status(args) -> None:
    name = Path(args.out).name
    s = studio(args)
    print("studio:", s.status, s.machine)
    if str(s.status).lower().endswith("running"):
        print(s.run(f"cd {HOME}/runs/{name} 2>/dev/null && ls; tail -n 3 fold*.log 2>/dev/null | grep -E 'epoch|RMSE|Error' ; "
                    f"cat DONE 2>/dev/null; tail -n 5 {HOME}/run_{name}.log"))


def fetch(args) -> None:
    """runs/<name> from the Studio's disk into models/<name> (checkpoints, *_val.csv, tta/, submissions/)."""
    name = Path(args.out).name
    s = studio(args)
    if not str(s.status).lower().endswith("running"):
        s.start(Machine.CPU)                      # the disk is readable from the cheapest machine
    s.download_folder(f"runs/{name}", str(REPO / args.out))
    s.stop()
    print(f"fetched into {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["setup", "run", "status", "fetch", "stop"])
    ap.add_argument("--config")
    ap.add_argument("--out")
    ap.add_argument("--folds", default="0,1,2,3")
    ap.add_argument("--machine", default="L4_X_4", help="lightning_sdk.Machine name: L4, L4_X_4, A100, ...")
    ap.add_argument("--gpus", type=int, default=None, help="GPUs on the machine (default: from its name)")
    ap.add_argument("--interruptible", action="store_true", help="cheaper, but the run may be cut off")
    ap.add_argument("--studio", default="snap")
    ap.add_argument("--teamspace", default=None, help="default: the user's default teamspace")
    args = ap.parse_args()
    if args.gpus is None:
        args.gpus = int(args.machine.split("_X_")[1]) if "_X_" in args.machine else 1
    if args.cmd == "stop":
        studio(args).stop()
        return
    {"setup": setup, "run": run, "status": status, "fetch": fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
