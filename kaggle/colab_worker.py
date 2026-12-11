"""A Google Colab GPU as a third worker beside Kaggle's two, steered from the laptop through private Kaggle datasets.

Started once in a Colab notebook (kaggle/colab_worker.ipynb), it downloads the inputs, then loops: it reads the job list
from the private dataset <user>/snap-colab-queue (jobs.json, written by kaggle/colab_queue.sh), runs the first job it
has not done yet, and after every fold uploads the job's results (checkpoints, *_val.csv, logs, status.json) as a new
version of the private dataset <user>/snap-colab-<job id>, so that a session cut off midway loses one fold at most.
With nothing to do it waits, and stops after `IDLE_HOURS` without a job.

A job is {"id": "...", "config": "configs/<name>.yaml", "out": "models/<name>", "folds": "0,1,2,3" | "all"}; the code
is the latest version of <user>/snap-code (kaggle/push.sh uploads it), the same as a Kaggle kernel would run.
Credentials: the Colab secrets KAGGLE_USERNAME and KAGGLE_KEY (a Kaggle API key), set by the notebook.
"""
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import yaml

USER = os.environ["KAGGLE_USERNAME"]
INPUT = Path("/content/input")
WORK = Path("/content/work")
REPO = WORK / "repo"
STATE = WORK / "done.json"
IDLE_HOURS = 3.0
INPUTS = {"snap-train": f"{USER}/snap-train", "snap-weights": f"{USER}/snap-weights", "snap-sheet": f"{USER}/snap-sheet"}


def sh(cmd: str, cwd=None, check: bool = True, env=None) -> int:
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, cwd=cwd, check=check, env=env).returncode


def find(name: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"{name} not found under {INPUT}"
    return hits[0]


def download_inputs() -> None:
    """The competition and the private datasets, once per session."""
    INPUT.mkdir(parents=True, exist_ok=True)
    if not (INPUT / "competition").exists():
        sh(f"kaggle competitions download -c snap-or-retake -p {INPUT}/competition -q")
        sh(f"cd {INPUT}/competition && unzip -o -q '*.zip' && rm -f *.zip")
    for local, slug in INPUTS.items():
        if not (INPUT / local).exists():
            sh(f"kaggle datasets download {slug} -p {INPUT}/{local} --unzip -q", check=False)


def prebuilt(cfg: dict) -> None:
    """data.prebuilt: the rectified cache comes ready as the private dataset <user>/<name> (train_1448/, test_1448/,
    folders or the zips Kaggle keeps them as); linked to data.work, its photographs counted against the tables."""
    name = cfg["data"]["prebuilt"]
    local = INPUT / name
    for attempt in range(30):                  # a fresh upload can still be processing on Kaggle's side
        if not any(local.glob("**/train_1448*")):
            shutil.rmtree(local, ignore_errors=True)
            sh(f"kaggle datasets download {USER}/{name} -p {local} --unzip -q", check=False)
        for z in list(local.glob("**/*_1448.zip")):
            shutil.unpack_archive(str(z), str(z.with_suffix("")))
            z.unlink()
        if any(local.glob("**/train_1448")) and any(local.glob("**/test_1448")):
            break
        print(f"   {name} not ready yet; again in a minute", flush=True)
        time.sleep(60)
    work = Path(cfg["data"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):              # the folder that holds the sheets themselves, however nested
        held = [d for d in local.glob(f"**/{split}_1448") if d.is_dir() and any(d.glob("*.jpg"))]
        assert held, f"{name}: no {split}_1448 folder with sheets in it"
        if not (work / f"{split}_1448").exists():
            (work / f"{split}_1448").symlink_to(held[0].resolve())
    root = local
    import pandas as pd
    for split, table in (("train", find("train.csv")), ("test", find("sample_submission.csv"))):
        ids = pd.read_csv(table)["image_id"]
        missing = [i for i in ids if not (work / f"{split}_1448" / f"{i}.jpg").exists()]
        # a missing sheet would otherwise be made by src.prepare from the plain photograph: stop instead
        assert not missing, f"{name}: {len(missing)} {split} sheets missing, e.g. {missing[0]}"
    print(f"   {name}: every training and test sheet in place ({work} -> {root})", flush=True)


def fetch_code() -> None:
    """The latest committed code, as kaggle/push.sh uploaded it."""
    shutil.rmtree(REPO, ignore_errors=True)
    tmp = WORK / "code"
    shutil.rmtree(tmp, ignore_errors=True)
    sh(f"kaggle datasets download {USER}/snap-code -p {tmp} --unzip -q")
    zips = glob.glob(f"{tmp}/**/code.zip", recursive=True)
    if zips:
        shutil.unpack_archive(zips[0], REPO)
    else:
        shutil.copytree(Path(glob.glob(f"{tmp}/**/src/train.py", recursive=True)[0]).parent.parent, REPO)


def jobs() -> list[dict]:
    q = WORK / "queue"
    shutil.rmtree(q, ignore_errors=True)
    if sh(f"kaggle datasets download {USER}/snap-colab-queue -p {q} --unzip -q", check=False):
        return []
    f = glob.glob(f"{q}/**/jobs.json", recursive=True)
    return json.load(open(f[0])) if f else []


def train_fold(cmd: str, log: Path, env: dict, fold, i: int, n: int, epochs: int, t0: float) -> int:
    """One fold's training, its output into `log`, and a progress line per epoch in the notebook:
    fold i/n, epoch e/epochs, the validation RMSE, the time so far and an estimate of what is left."""
    bar = lambda done, total, w=24: "#" * int(w * done / total) + "-" * (w - int(w * done / total))
    start = time.time()
    print(f"\n----- fold {fold} ({i + 1}/{n}) started {time.strftime('%H:%M:%S')} -----", flush=True)
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            f.write(line)
            w = line.split()
            if len(w) >= 2 and w[0] == "epoch" and w[1].isdigit():
                e = int(w[1])
                per_epoch = (time.time() - start) / e
                left = per_epoch * (epochs - e) + per_epoch * epochs * (n - i - 1)
                val = line.split("val_rmse")[-1].strip() if "val_rmse" in line else "-"
                print(f"[{bar(i * epochs + e, n * epochs)}] fold {i + 1}/{n} epoch {e:2d}/{epochs}  val {val}  "
                      f"{(time.time() - t0) / 60:5.1f} min so far, about {left / 60:5.1f} min left", flush=True)
            elif "validation RMSE" in line or "Error" in line or "Traceback" in line:
                print("   " + line.rstrip(), flush=True)
        return proc.wait()


def upload(job: dict, out: Path, status: dict) -> None:
    """The job's results so far as a new version of <user>/snap-colab-<id> (created on the first upload)."""
    slug = "snap-colab-" + job["id"]
    json.dump(status, open(out / "status.json", "w"), indent=1)
    json.dump({"title": slug, "id": f"{USER}/{slug}", "licenses": [{"name": "CC0-1.0"}]},
              open(out / "dataset-metadata.json", "w"))
    exists = sh(f"kaggle datasets files {USER}/{slug} > /dev/null 2>&1", check=False) == 0
    cmd = (f"kaggle datasets version -p {out} -m '{status['stage']}' --dir-mode zip -q" if exists
           else f"kaggle datasets create -p {out} --dir-mode zip -q")
    for attempt in range(3):
        if sh(cmd, check=False) == 0:
            return
        time.sleep(60)


def run(job: dict) -> None:
    fetch_code()
    os.chdir(REPO)
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled",
           "TORCH_HOME": str(WORK / ".cache" / "torch")}
    os.makedirs("data/raw", exist_ok=True)
    train_csv, sample = find("train.csv"), find("sample_submission.csv")
    for name, src in {"train.csv": train_csv, "train": os.path.join(os.path.dirname(train_csv), "train"),
                      "sample_submission.csv": sample, "test": os.path.join(os.path.dirname(sample), "test")}.items():
        if not os.path.lexists(f"data/raw/{name}"):
            os.symlink(src, f"data/raw/{name}")
    ck = WORK / ".cache" / "torch" / "hub" / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    for p in glob.glob(f"{INPUT}/**/*.pth", recursive=True):
        shutil.copy(p, ck)
    cfg = yaml.safe_load(open(job["config"], encoding="utf-8"))
    cfg["train"]["num_workers"] = 2
    if str(cfg["model"].get("name", "")).startswith("timm/"):
        sh("pip install -q timm==1.0.20")
    if cfg["data"].get("sheet"):
        os.makedirs(os.path.dirname(cfg["data"]["sheet"]), exist_ok=True)
        shutil.copy(find(os.path.basename(cfg["data"]["sheet"])), cfg["data"]["sheet"])
    config = Path(job["config"]).with_name(Path(job["config"]).stem + "_colab.yaml")
    yaml.safe_dump(cfg, open(config, "w", encoding="utf-8"), sort_keys=False)
    out_dir, name = job["out"], Path(job["out"]).name
    upload_dir = WORK / "upload" / job["id"]
    shutil.rmtree(upload_dir, ignore_errors=True)
    upload_dir.mkdir(parents=True)
    status = {"job": job, "stage": "started", "folds_done": [], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    upload(job, upload_dir, status)
    if cfg["data"].get("prebuilt"):
        prebuilt(cfg)                           # ready-made cache: nothing to rectify or resize
    else:
        sh(f"python -m src.prepare --config {config}", env=env)
    n = cfg["train"]["batch_size"] // int(cfg["train"].get("accumulate", 1))
    sh(f"python scripts/sanity.py --config {config} --n {n}", env=env)
    folds = ["all"] if job["folds"] == "all" else [int(k) for k in str(job["folds"]).split(",")]
    tta = cfg.get("predict", {}).get("tta", "none")
    t0 = time.time()
    print(f"\n===== job {job['id']}: {job['config']}, folds {job['folds']} =====", flush=True)
    for i, k in enumerate(folds):
        log = upload_dir / f"fold{k}.log"
        rc = train_fold(f"python -m src.train --fold {k} --config {config} --out {out_dir}", log, env, k, i, len(folds),
                        int(cfg["train"]["epochs"]), t0)
        for f in Path(out_dir).glob("*"):
            shutil.copy(f, upload_dir)
        status.update(stage=f"fold {k} finished with code {rc}", time=time.strftime("%Y-%m-%d %H:%M:%S"))
        if rc == 0:
            status["folds_done"].append(k)
        upload(job, upload_dir, status)
        print(f"   uploaded: {status['stage']} ({time.strftime('%H:%M:%S')})", flush=True)
        if rc:
            raise SystemExit(f"fold {k} failed")
    subs = upload_dir / "submissions"
    subs.mkdir(exist_ok=True)
    if folds == ["all"]:
        ckpt = next(Path(out_dir).glob("*_foldall_*.pt"))
        sh(f"python -m src.predict {ckpt} --tta {tta} --out {subs}/{name}_all.csv", env=env)
    elif sorted(folds) == [0, 1, 2, 3]:
        sh(f"python scripts/oof.py {out_dir} | tee {upload_dir}/oof.txt", env=env)
        if tta != "none":
            sh(f"python scripts/tta_val.py {out_dir} --tta {tta} --out {out_dir}_tta", env=env)
            sh(f"python scripts/oof.py {out_dir}_tta | tee {upload_dir}/oof_tta.txt", env=env)
            (upload_dir / "tta").mkdir(exist_ok=True)
            for f in Path(f"{out_dir}_tta").glob("*_val.csv"):
                shutil.copy(f, upload_dir / "tta")
        sh(f"python -m src.predict {out_dir}/*_fold?_*.pt --tta {tta} --out {subs}/{name}_tta.csv", env=env)
        for ck in sorted(Path(out_dir).glob("*_fold?_*.pt")):
            k = str(ck).split("_fold")[1][0]
            sh(f"python -m src.predict {ck} --tta {tta} --out {subs}/{name}_fold{k}.csv", env=env)
    status.update(stage="done", time=time.strftime("%Y-%m-%d %H:%M:%S"))
    upload(job, upload_dir, status)
    print(f"===== job {job['id']} done in {(time.time() - t0) / 60:.0f} min; results in {USER}/snap-colab-{job['id']} =====",
          flush=True)


def main() -> None:
    import torch
    if not torch.cuda.is_available():         # Colab hands out a CPU-only runtime when the GPU quota is used up
        print("no GPU in this runtime (Colab's usage limit?): stopping, so that no job trains on the CPU for days",
              flush=True)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    # Colab's image has torch, torchvision, opencv, pandas and PyYAML; the rest of what the code imports
    sh("pip install -q wandb==0.18.3 timm==1.0.20 huggingface_hub==0.36.2", check=False)
    download_inputs()
    done = json.load(open(STATE)) if STATE.exists() else []
    idle_since = time.time()
    while True:
        todo = [j for j in jobs() if j["id"] not in done]
        if not todo:
            print(f"{time.strftime('%H:%M:%S')} no new job in {USER}/snap-colab-queue; waiting (stops after "
                  f"{IDLE_HOURS:.0f} h idle)", flush=True)
            if time.time() - idle_since > IDLE_HOURS * 3600:
                print("nothing to do for", IDLE_HOURS, "hours: stopping", flush=True)
                return
            time.sleep(300)
            continue
        job = todo[0]
        print("=== job", job, flush=True)
        try:
            run(job)
        except (Exception, SystemExit) as e:  # a failed job is recorded and skipped, not retried forever
            print("job failed:", repr(e), flush=True)
        os.chdir(WORK)
        done.append(job["id"])
        json.dump(done, open(STATE, "w"))
        idle_since = time.time()


if __name__ == "__main__":
    main()
