"""Package and launch the extra level-1 jobs on Kaggle kernels (private), and
collect their results.

  uv run python scripts/kaggle_jobs.py dataset          # create/update private dataset with code + features
  uv run python scripts/kaggle_jobs.py push nn gbm ...  # push (= start) kernels
  uv run python scripts/kaggle_jobs.py status
  uv run python scripts/kaggle_jobs.py collect nn ...   # download outputs, merge into artifacts/, submit
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOBS_DIR = ROOT / "kaggle_jobs"
USER = "zaintamer"
DS = f"{USER}/otto-stack-inputs"
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
GPU_JOBS = {"nn", "gbm", "nn2", "seq", "stk", "slimA", "slimB", "slimD"}
STACK_JOBS = {"seq", "stk", "slimA", "slimB", "slimC", "slimD", "slimE"}     # level-2/3 jobs from src/project/stack_jobs.py
DS_L1 = f"{USER}/otto-stack-l1"   # out-of-fold + test predictions of the level-1 models
SUFFIX = "-v2"   # fresh kernel slugs: the first GPU kernels got stuck in the queue

KERNEL = r'''
import glob, os, shutil, sys, traceback
inp = [d for d in glob.glob("/kaggle/input/*")]
print("inputs:", inp)
IN = os.path.dirname(glob.glob("/kaggle/input/**/fold_ids.npy", recursive=True)[0])
COMP = os.path.dirname([f for f in glob.glob("/kaggle/input/**/train.csv*", recursive=True) if "otto-group" in f][0])
print("IN:", IN, "COMP:", COMP, os.listdir(COMP))
W = "/kaggle/working"
os.makedirs(f"{W}/project", exist_ok=True); os.makedirs(f"{W}/artifacts", exist_ok=True)
for f in ["common.py", "features.py", "l1_extra.py"]:
    shutil.copy(f"{IN}/{f}", f"{W}/project/{f}")
open(f"{W}/project/__init__.py", "w").close()
for f in ["fold_ids.npy", "tsne_maps.npy", "knn_dist_feats.npz", "knn_dist_tfidf.npz", "knn_dist_tsne.npz"]:
    shutil.copy(f"{IN}/{f}", f"{W}/artifacts/{f}")
os.environ.update(OTTO_ROOT=W, OTTO_DATA=COMP, OTTO_ART=f"{W}/artifacts", OTTO_SUB=f"{W}/subs")
sys.path.insert(0, W)
from project.common import load_data, feature_view, run_cv
from project.l1_extra import jobs, FAMILY
_, _, X, y, Xt, _ = load_data()
for name, view, model, note in jobs()["__JOB__"]:
    try:
        A, At = feature_view(view, X, Xt)
        run_cv(name, model, A, y, At, family=FAMILY[name[0]], note=note)
    except Exception:
        traceback.print_exc()
        print("FAILED", name, flush=True)
for f in ["fold_ids.npy", "tsne_maps.npy", "knn_dist_feats.npz", "knn_dist_tfidf.npz", "knn_dist_tsne.npz"]:
    os.remove(f"{W}/artifacts/{f}")
shutil.rmtree(f"{W}/project")
print("JOB DONE")
'''


KERNEL_STACK = r'''
import glob, os, shutil, sys, traceback
W = "/kaggle/working"
IN = os.path.dirname(glob.glob("/kaggle/input/**/fold_ids.npy", recursive=True)[0])
L1 = os.path.dirname(glob.glob("/kaggle/input/**/X5_xgb_tuned_T_oof.npy", recursive=True)[0])
COMP = os.path.dirname([f for f in glob.glob("/kaggle/input/**/train.csv*", recursive=True) if "otto-group" in f][0])
os.makedirs(f"{W}/project", exist_ok=True); os.makedirs(f"{W}/artifacts", exist_ok=True)
for f in ["common.py", "features.py", "stacking.py", "stack_jobs.py"]:
    shutil.copy(f"{IN}/{f}", f"{W}/project/{f}")
open(f"{W}/project/__init__.py", "w").close()
copied = []
for src in glob.glob(f"{IN}/*.np[yz]") + glob.glob(f"{L1}/*.npy"):
    dst = f"{W}/artifacts/{os.path.basename(src)}"; shutil.copy(src, dst); copied.append(dst)
os.environ.update(OTTO_ROOT=W, OTTO_DATA=COMP, OTTO_ART=f"{W}/artifacts", OTTO_SUB=f"{W}/subs",
                  OTTO_XGB_DEVICE="cuda" if shutil.which("nvidia-smi") else "cpu")
print("xgb device:", os.environ["OTTO_XGB_DEVICE"])
sys.path.insert(0, W)
from project.stack_jobs import JOBS
try:
    JOBS["__JOB__"]()
except Exception:
    traceback.print_exc()
for f in copied:
    os.remove(f)
shutil.rmtree(f"{W}/project")
print("JOB DONE")
'''


def dataset_l1():
    """Private dataset with the OOF/test predictions of the level-1 models the stack jobs need."""
    sys.path.insert(0, str(ROOT / "src"))
    from project.stack_jobs import ALL_L1
    d = JOBS_DIR / "dataset_l1"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for n in ALL_L1:
        for part in ("oof", "test"):
            shutil.copy(ROOT / "artifacts" / f"{n}_{part}.npy", d / f"{n}_{part}.npy")
    (d / "dataset-metadata.json").write_text(json.dumps(dict(title="otto-stack-l1", id=DS_L1, licenses=[dict(name="CC0-1.0")])))
    if run("datasets", "status", DS_L1).returncode == 0:
        run("datasets", "version", "-p", str(d), "-m", "update")
    else:
        run("datasets", "create", "-p", str(d))


def run(*args):
    out = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    print((out.stdout + out.stderr).strip())
    return out


def dataset():
    d = JOBS_DIR / "dataset"
    d.mkdir(parents=True, exist_ok=True)
    for f in ["common.py", "features.py", "l1_extra.py", "stacking.py", "stack_jobs.py"]:
        shutil.copy(ROOT / "src" / "project" / f, d / f)
    for f in ["fold_ids.npy", "tsne_maps.npy", "knn_dist_feats.npz", "knn_dist_tfidf.npz", "knn_dist_tsne.npz",
              "kmeans_feats.npz"]:
        shutil.copy(ROOT / "artifacts" / f, d / f)
    meta = dict(title="otto-stack-inputs", id=DS, licenses=[dict(name="CC0-1.0")])
    (d / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = run("datasets", "status", DS).returncode == 0
    if exists:
        run("datasets", "version", "-p", str(d), "-m", "update")
    else:
        run("datasets", "create", "-p", str(d))          # private by default


def push(job):
    d = JOBS_DIR / job
    d.mkdir(parents=True, exist_ok=True)
    (d / "script.py").write_text((KERNEL_STACK if job in STACK_JOBS else KERNEL).replace("__JOB__", job))
    meta = dict(id=f"{USER}/otto-l1-{job}{SUFFIX}", title=f"otto-l1-{job}{SUFFIX}", code_file="script.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=job in GPU_JOBS, enable_internet=False,
                dataset_sources=[DS] + ([DS_L1] if job in STACK_JOBS else []),
                competition_sources=["otto-group-product-classification-challenge"])
    if job in GPU_JOBS:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    run("kernels", "push", "-p", str(d))


def status(jobs):
    for j in jobs:
        run("kernels", "status", f"{USER}/otto-l1-{j}{SUFFIX}")


def collect(job, submit=True):
    """Download a finished kernel's artifacts and merge them into the local ones."""
    sys.path.insert(0, str(ROOT / "src"))
    from project.common import ART_DIR, RESULTS_CSV, kaggle_submit, make_submission

    out = JOBS_DIR / job / "output"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    run("kernels", "output", f"{USER}/otto-l1-{job}{SUFFIX}", "-p", str(out))
    files = list(out.rglob("*"))
    res = [f for f in files if f.name == "results.csv"]
    if not res:
        print("no results.csv in output of", job)
        return
    new = pd.read_csv(res[0])
    for f in files:
        if f.suffix in (".npy", ".json") and f.name != "fold_ids.npy":
            shutil.copy(f, ART_DIR / f.name)
    old = pd.read_csv(RESULTS_CSV)
    pd.concat([old[~old.name.isin(new.name)], new], ignore_index=True).to_csv(RESULTS_CSV, index=False)
    print(new.to_string(index=False))
    if submit:
        import numpy as np
        for _, r in new.iterrows():
            kaggle_submit(make_submission(np.load(ART_DIR / f"{r['name']}_test.npy"), r["name"]),
                          f"{r['name']} | {r['note']} | CV {r['cv_logloss']:.5f}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "dataset":
        dataset()
    elif cmd == "dataset_l1":
        dataset_l1()
    elif cmd == "push":
        for j in args:
            push(j)
    elif cmd == "status":
        status(args)
    elif cmd == "collect":
        for j in [a for a in args if not a.startswith("--")]:
            collect(j, submit="--no-submit" not in args)
