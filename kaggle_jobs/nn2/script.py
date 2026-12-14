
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
for name, view, model, note in jobs()["nn2"]:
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
