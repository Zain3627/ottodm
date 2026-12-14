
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
    JOBS["slimE"]()
except Exception:
    traceback.print_exc()
for f in copied:
    os.remove(f)
shutil.rmtree(f"{W}/project")
print("JOB DONE")
