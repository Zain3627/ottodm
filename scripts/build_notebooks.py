"""Generate notebooks/02_tsne_features.ipynb and notebooks/03_single_models.ipynb.

Cells tagged '# SETUP' or '# FAMILY: <name>' are also executed by
scripts/run_family.py, so the code in the notebook IS the code that trains
and submits the models.
"""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def build(cells, path):
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                   "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(cells):
        lines = [l + "\n" for l in src.strip("\n").split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        cell = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i}", "metadata": {}, "source": lines}
        if kind != "md":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    path.write_text(json.dumps(nb, indent=1))
    print("wrote", path, len(cells), "cells")


# =====================================================================
# 02 - t-SNE feature maps
# =====================================================================
C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md("""
# 02 · t-SNE feature maps (preprocessing)

EDA (notebook 01) showed that **t-SNE separates the classes far better than PCA**: products of the same class form "islands".
So we use t-SNE as a **feature-engineering step from the very beginning**. Each t-SNE map gives every product 2 coordinates (x, y), and these become new input features for all model families.

**Why many maps, not one?**
- **Perplexity** is roughly the number of neighbours t-SNE tries to keep together.
  - A small perplexity (5) captures very *local* structure: tiny, tight clusters.
  - A large one (100) captures more *global* structure: big regions.
- The **input view** changes what "similar" means. log counts, TF-IDF (which up-weights rare features) and Anscombe counts all give different neighbourhoods.
- **Exaggeration** > 1 pulls clusters apart and gives a more global layout.

We build **8 maps, giving 16 new features**:

| map | input view | perplexity | note |
|---|---|---|---|
| log_p5 | log(1+x) | 5 | very local |
| log_p15 | log(1+x) | 15 | |
| log_p30 | log(1+x) | 30 | standard |
| log_p100 | log(1+x) | 100 | global |
| tfidf_p15 | TF-IDF | 15 | |
| tfidf_p50 | TF-IDF | 50 | |
| ansc_p30 | Anscombe, standardised | 30 | |
| ansc_p30_ex2 | Anscombe, standardised | 30 | exaggeration 2 → more global |

**No leakage:** t-SNE never sees the labels. We embed **train and test together** (206,246 products), so both live in the same map. We use `openTSNE`, which is FFT-accelerated and multithreaded; each map takes 2–10 minutes and is cached in `artifacts/`.
""")
code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

from project.common import load_data, SEED
from project.features import tsne_maps, TSNE_SPECS, tsne_names

train, test, X, y, X_test, test_ids = load_data()
T_tr, T_te = tsne_maps()          # computed once (~35 min), then loaded from cache
print("t-SNE features:", T_tr.shape, T_te.shape)
pd.DataFrame(T_tr[:5], columns=tsne_names()).round(2)
""")
md("## The 8 maps (train products, coloured by class)")
code("""
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for j, (ax, (name, view, perp, ex)) in enumerate(zip(axes.ravel(), TSNE_SPECS)):
    ax.scatter(T_tr[:, 2*j], T_tr[:, 2*j+1], c=y, cmap="tab10", s=0.15, alpha=0.5, rasterized=True)
    ax.set_title(f"{name}  (view={view}, perplexity={perp}{', exag='+str(ex) if ex else ''})", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(c / 9), label=f"Class_{c+1}") for c in range(9)]
fig.legend(handles=handles, loc="lower center", ncol=9, fontsize=9, markerscale=1.5)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.show()
""")
md("""
**Observations:**
- **Small perplexity (p5):** many small fragments.
- **Large perplexity (p100):** fewer, larger regions.
- **TF-IDF maps:** arrange the classes differently from the log maps, so they carry *different* information.
- **Every map:** classes 2, 3 and 4 still overlap. That remains the hard part of this problem.
""")
md("""
## How useful is each map on its own?
A quick test: a 25-nearest-neighbour classifier that sees **only the 2 coordinates of one map**, with 3-fold accuracy on 20k training products. For comparison, always predicting the most common class gives 26% accuracy.
""")
code("""
rng = np.random.RandomState(SEED); s = rng.choice(len(y), 20000, replace=False)
rows = []
for j, (name, view, perp, ex) in enumerate(TSNE_SPECS):
    acc = cross_val_score(KNeighborsClassifier(25), T_tr[s, 2*j:2*j+2], y[s], cv=3).mean()
    rows.append(dict(map=name, view=view, perplexity=perp, knn_accuracy_2_features=round(acc, 4)))
acc_all = cross_val_score(KNeighborsClassifier(25), T_tr[s], y[s], cv=3).mean()
rows.append(dict(map="ALL 8 maps (16 features)", view="-", perplexity="-", knn_accuracy_2_features=round(acc_all, 4)))
pd.DataFrame(rows)
""")
md("""
Each map alone reaches **74–76% accuracy from just 2 numbers**, against 26% for the majority-class baseline. Larger perplexity is slightly better here: log_p100 is the best at 76.4%.\nPutting all 16 coordinates into a plain KNN gives no further gain (75.6%), because the maps overlap a lot. Tree models and neural nets can combine them better, as notebook 03 shows.
The best 2 coordinates already carry most of the information that took 93 raw features.

How we use the maps in notebook 03:
- **"+T"** means the 16 t-SNE features are appended to the original features.
- **"T only"** means a model sees just the 16 t-SNE features.
""")
build(C, NB_DIR / "02_tsne_features.ipynb")


# =====================================================================
# 03 - single models: 5 families x >= 5 settings, curves, submissions
# =====================================================================
C = []
md("""
# 03 · Single models: 5 families × ≥ 5 settings each

Every family below is trained with **at least 5 different settings** (hyper-parameters and/or feature sets), going from simple to complex.
For every run we report:
- **5-fold CV log loss:** an honest estimate computed on out-of-fold (OOF) predictions; lower is better.
- **Training curves:** log loss on the training data (dashed) and the validation fold (solid) as the model grows (rounds, epochs, trees or k). These show under- and over-fitting.
- **Kaggle public and private scores:** **every run was submitted.**

| # | Family | What it is | Curve |
|---|---|---|---|
| 1 | **KNN** | classify by the most similar products | validation log loss vs *k* |
| 2 | **XGBoost** | boosted decision trees (GPU) | log loss vs boosting round |
| 3 | **Random Forest** | many independent deep trees, averaged | log loss vs number of trees |
| 4 | **5th model** | best of a quick screen of LightGBM, CatBoost, ExtraTrees and LogReg | log loss vs round |
| 5 | **MLP** | neural network, made more complex step by step | train/valid loss per epoch |

**Feature sets** (from notebooks 01 and 02):

| name | meaning |
|---|---|
| raw | the 93 original counts (trees don't need scaling) |
| log_std | log(1+x), then standardised |
| ansc_std | Anscombe 2·sqrt(x+3/8), then standardised |
| tfidf | TF-IDF weighting of the counts |
| raw_tfidf | raw + TF-IDF (186 features) |
| **…_T** | **+ the 16 t-SNE features** from notebook 02 |
| T_std | **only** the 16 t-SNE features |

**Protocol.** All runs use the **same 5 stratified folds**, so their OOF predictions can be compared and combined later. Every run is cached in `artifacts/`. To keep memory low on a 15 GB laptop, each family was trained in its own process with `scripts/run_family.py <family>`, which runs exactly the cells of this notebook. Re-running the notebook reloads the cached results.
""")
code("""
# SETUP
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import log_loss, accuracy_score, confusion_matrix

from project.common import (load_data, feature_view, run_cv, knn_model, xgb_model, rf_model,
                            lgbm_model, catboost_model, logreg_model, mlp_model, folds, ll,
                            plot_curves, results_table, kaggle_scores, load_curves, ART_DIR, SEED)

SUBMIT = False      # scripts/run_family.py sets this to True -> every new run is uploaded to Kaggle
sns.set_theme(style="whitegrid")
train, test, X, y, X_test, test_ids = load_data()
_views = {}
def V(name):
    \"\"\"Feature set by name (cached in memory).\"\"\"
    if name not in _views:
        _views[name] = feature_view(name, X, X_test)
    return _views[name]
""")

# ---------------- KNN
md("""
## Family 1 · k-Nearest Neighbours (KNN)
**Idea:** find the *k* training products closest to a new product and use their class mix as the probabilities. Each neighbour is weighted by 1/distance.

| run | feature set | k | distance | why |
|---|---|---|---|---|
| K1 | log_std | 8 | Euclidean | few neighbours: sharp but noisy |
| K2 | log_std | 32 | Euclidean | |
| K3 | log_std | 128 | Euclidean | many neighbours: smooth |
| K4 | TF-IDF | 64 | **cosine** | compares feature *profiles*, ignoring size |
| K5 | **t-SNE only (16)** | 64 | Euclidean | neighbours on the t-SNE maps |
| K6 | log_std **+ t-SNE** | 64 | Euclidean | both |

**Training curve:** KNN has no iterative training, so its "curve" is the **validation curve**: log loss as a function of *k*, computed from one neighbour search of up to 256 neighbours.
""")
code("""
# FAMILY: KNN
knn_runs = [
    ("K1_knn8_log",       "log_std",   knn_model(k=8),                     "k=8, euclid, log_std"),
    ("K2_knn32_log",      "log_std",   knn_model(k=32),                    "k=32, euclid, log_std"),
    ("K3_knn128_log",     "log_std",   knn_model(k=128),                   "k=128, euclid, log_std"),
    ("K4_knn64_tfidf_cos","tfidf",     knn_model(k=64, metric="cosine"),   "k=64, cosine, tfidf"),
    ("K5_knn64_tsne",     "T_std",     knn_model(k=64),                    "k=64, euclid, t-SNE maps only"),
    ("K6_knn64_log_T",    "log_std_T", knn_model(k=64),                    "k=64, euclid, log_std + t-SNE"),
]
for name, view, model, note in knn_runs:
    run_cv(name, model, V(view)[0], y, V(view)[1], family="KNN", note=note, submit=SUBMIT)
""")
code("""
plot_curves([r[0] for r in knn_runs], "KNN: validation log loss vs k (mean ± std over 5 folds)", ylim=(0.4, 2.0))
""")

# ---------------- XGBoost
md("""
## Family 2 · XGBoost (gradient-boosted trees, GPU)
**Idea:** add small decision trees one after another, each correcting the errors of the previous ones.
The number of trees is chosen by **early stopping on an inner 10% of the training fold**; the model is then **refitted on the whole training fold** with that number of rounds scaled up by 1/0.9. The validation fold is only *watched* to draw the curve.

| run | features | settings |
|---|---|---|
| X1 | raw | near-default: depth 6, learning rate 0.1 |
| X2 | raw | **shallow** trees: depth 4 |
| X3 | raw | **tuned**: depth 9, lr 0.05, 45% of columns per tree, min_child_weight 4, gamma 0.5, L2 = 2 |
| X4 | raw + TF-IDF | tuned |
| X5 | raw **+ t-SNE** | tuned |
| X6 | raw + TF-IDF **+ t-SNE** | tuned |
""")
code("""
# FAMILY: XGBoost
xgb_tuned = dict(eta=0.05, max_depth=9, min_child_weight=4, subsample=0.85,
                 colsample_bytree=0.45, colsample_bylevel=0.8, gamma=0.5, reg_lambda=2)
xgb_runs = [
    ("X1_xgb_default",       "raw",         xgb_model(dict(eta=0.1, max_depth=6)), "raw, eta .1, depth 6"),
    ("X2_xgb_shallow",       "raw",         xgb_model(dict(eta=0.1, max_depth=4)), "raw, eta .1, depth 4"),
    ("X3_xgb_tuned",         "raw",         xgb_model(xgb_tuned),                   "raw, tuned depth 9"),
    ("X4_xgb_tuned_tfidf",   "raw_tfidf",   xgb_model(xgb_tuned),                   "raw+tfidf, tuned"),
    ("X5_xgb_tuned_T",       "raw_T",       xgb_model(xgb_tuned),                   "raw+tSNE, tuned"),
    ("X6_xgb_tuned_tfidf_T", "raw_tfidf_T", xgb_model(xgb_tuned),                   "raw+tfidf+tSNE, tuned"),
]
for name, view, model, note in xgb_runs:
    run_cv(name, model, V(view)[0], y, V(view)[1], family="XGBoost", note=note, submit=SUBMIT)
""")
code("""
plot_curves([r[0] for r in xgb_runs], "XGBoost: train (dashed) vs validation (solid) log loss per round", ylim=(0.2, 1.0))
""")
md("""
**Reading the curves:**
- The **training loss keeps falling** while the **validation loss flattens** and then slowly rises. The gap between them is over-fitting.
- **Early stopping** (dotted line) picks the number of rounds near the validation minimum.
- **Deeper trees (X3)** reach a lower validation loss than shallow ones (X2), but also over-fit faster.
""")

# ---------------- Random forest
md("""
## Family 3 · Random Forest
**Idea:** grow many deep trees, each on a random bootstrap sample and with random feature subsets, then average their votes.
Raw forest probabilities are poorly **calibrated**: trees often vote 100% for one class, which log loss punishes hard.
**Isotonic calibration** learns a correction curve on held-out parts of the training fold (3-fold `CalibratedClassifierCV`).

| run | features | trees | max_features | min_samples_leaf | calibrated |
|---|---|---|---|---|---|
| R1 | raw | 100 | sqrt (≈10) | 1 | no |
| R2 | raw | 300 | 0.3 (≈28) | 2 | no |
| R3 | raw | 300 | 0.3 | 2 | **yes** |
| R4 | raw **+ t-SNE** | 300 | 0.3 | 2 | yes |
| R5 | raw + TF-IDF **+ t-SNE** | 300 | 0.3 | 2 | yes |

**Training curve:** log loss as trees are added to the forest, on the training data (5k sample) and on the validation fold.
""")
code("""
# FAMILY: RandomForest
rf_runs = [
    ("R1_rf100_default",      "raw",         rf_model(100),                                            "100 trees, sqrt, leaf 1"),
    ("R2_rf300_mf03",         "raw",         rf_model(300, max_features=0.3, min_samples_leaf=2),       "300 trees, mf .3, leaf 2"),
    ("R3_rf300_calibrated",   "raw",         rf_model(300, max_features=0.3, min_samples_leaf=2, calibrate=True), "R2 + isotonic"),
    ("R4_rf300_cal_T",        "raw_T",       rf_model(300, max_features=0.3, min_samples_leaf=2, calibrate=True), "R3 on raw+tSNE"),
    ("R5_rf300_cal_tfidf_T",  "raw_tfidf_T", rf_model(300, max_features=0.3, min_samples_leaf=2, calibrate=True), "R3 on raw+tfidf+tSNE"),
]
for name, view, model, note in rf_runs:
    run_cv(name, model, V(view)[0], y, V(view)[1], family="RandomForest", note=note, submit=SUBMIT)
""")
code("""
plot_curves([r[0] for r in rf_runs], "Random Forest: log loss vs number of trees", ylim=(0.0, 1.2))
""")

# ---------------- 5th model
md("""
## Family 4 · Finding the best fifth model
We screened four candidates on **one fold** with the same features (raw counts; log_std for LogReg) and kept the best. The candidates are:
- **LightGBM:** boosting with *leaf-wise* tree growth (different from XGBoost's level-wise growth), on CPU.
- **CatBoost:** boosting with *symmetric (oblivious)* trees and ordered boosting, on GPU.
- **ExtraTrees:** like Random Forest, but with random split thresholds; isotonic-calibrated.
- **Logistic Regression:** a linear model.
""")
code("""
# FAMILY: Screen
import time, os
screen_path = ART_DIR / "screen_5th_model.csv"
if screen_path.exists():
    screen = pd.read_csv(screen_path)
else:
    tr, va = folds(y)[0]
    cands = [("LightGBM", "raw", lgbm_model()), ("CatBoost", "raw", catboost_model()),
             ("ExtraTrees (calibrated)", "raw", rf_model(300, max_features=0.3, min_samples_leaf=2, calibrate=True, extra=True)),
             ("Logistic Regression", "log_std", logreg_model(C=0.5))]
    rows = []
    for nm, view, f in cands:
        A = V(view)[0]; t0 = time.time()
        p, _, _ = f(A[tr], y[tr], A[va], y[va], A[:10])
        rows.append(dict(model=nm, fold1_logloss=round(ll(y[va], p), 5), seconds=round(time.time() - t0)))
        print(rows[-1], flush=True)
    screen = pd.DataFrame(rows).sort_values("fold1_logloss")
    screen.to_csv(screen_path, index=False)
screen
""")
md("""
**Result of the screen: LightGBM wins.** It has the lowest fold-1 log loss (0.472) and is also the fastest (24 s).
ExtraTrees and CatBoost come close, and Logistic Regression is far behind, because the problem is strongly non-linear.

### Family 4 · LightGBM
LightGBM is gradient boosting like XGBoost, but it grows trees **leaf-wise**: it always splits the leaf with the biggest gain, so the trees are deep and unbalanced. It also bins features into histograms, which makes it fast.
Rounds are chosen by early stopping on an inner 10% of the training fold, then the model is refitted on the whole fold.

| run | features | settings |
|---|---|---|
| G1 | raw | default: 31 leaves, learning rate 0.05 |
| G2 | raw | **bigger trees**: 127 leaves |
| G3 | raw | **tuned**: 63 leaves, lr 0.03, 40% of features per tree, L2 = 2, min 10 samples per leaf |
| G4 | raw + TF-IDF | tuned |
| G5 | raw **+ t-SNE** | tuned |
| G6 | raw + TF-IDF **+ t-SNE** | tuned |
""")
code("""
# FAMILY: LightGBM
lgb_tuned = dict(learning_rate=0.03, num_leaves=63, feature_fraction=0.4, bagging_fraction=0.8,
                 bagging_freq=1, lambda_l2=2, min_child_samples=10)
lgb_runs = [
    ("G1_lgbm_default",       "raw",         lgbm_model(),                                    "raw, 31 leaves, lr .05"),
    ("G2_lgbm_127leaves",     "raw",         lgbm_model(dict(num_leaves=127)),                "raw, 127 leaves"),
    ("G3_lgbm_tuned",         "raw",         lgbm_model(lgb_tuned),                           "raw, tuned"),
    ("G4_lgbm_tuned_tfidf",   "raw_tfidf",   lgbm_model(lgb_tuned),                           "raw+tfidf, tuned"),
    ("G5_lgbm_tuned_T",       "raw_T",       lgbm_model(lgb_tuned),                           "raw+tSNE, tuned"),
    ("G6_lgbm_tuned_tfidf_T", "raw_tfidf_T", lgbm_model(lgb_tuned),                           "raw+tfidf+tSNE, tuned"),
]
for name, view, model, note in lgb_runs:
    run_cv(name, model, V(view)[0], y, V(view)[1], family="LightGBM", note=note, submit=SUBMIT)
""")
code("""
plot_curves([r[0] for r in lgb_runs], "LightGBM: train (dashed) vs validation (solid) log loss per round", ylim=(0.2, 1.0))
""")

# ---------------- MLP
md("""
## Family 5 · Neural network (MLP), made more complex step by step
Every network uses PReLU activations and is trained with AdamW and a one-cycle learning-rate schedule for a **fixed** number of epochs, with no early stopping on the validation fold.

| run | architecture | features | regularisation | trained nets | parameters |
|---|---|---|---|---|---|
| M1 | 1 hidden layer: 256 | log_std | dropout 0.3 | 1 | ~27 k |
| M2 | 2 layers: 512-512 | ansc_std | batch-norm, dropout 0.3 | 1 | ~0.3 M |
| M3 | 3 layers: 1024-512-256 | ansc_std | BN, dropout 0.5/0.4/0.3, input dropout 0.15 | 1 | ~0.7 M |
| M4 | 4 layers: 2048-1024-512-256 | ansc_std **+ t-SNE** | BN, dropout 0.5/0.5/0.4/0.3 | 1 | ~2.9 M |
| M5 | **residual MLP**: width 768, 4 residual blocks (9 linear layers) | ansc_std **+ t-SNE** | BN, dropout 0.3 per block | **3 (bagged)** | ~4.8 M per net |

**Residual blocks** add the block's input back to its output (x + f(x)). This makes much deeper networks trainable.
M5 is **more complex than the network used before** (1024-512-256, 0.7 M parameters), both per net and in total.

**Training curve:** training loss (dashed; computed *with* dropout on, so it can be higher than validation) and validation log loss after every epoch.
""")
code("""
# FAMILY: MLP
mlp_runs = [
    ("M1_mlp_1x256",        "log_std",    mlp_model(hidden=(256,), dropout=(0.3,), input_dropout=0.0, batchnorm=False, epochs=25), "1x256, log_std"),
    ("M2_mlp_2x512",        "ansc_std",   mlp_model(hidden=(512, 512), dropout=(0.3, 0.3), input_dropout=0.1, epochs=30), "512-512 BN, ansc"),
    ("M3_mlp_3layer",       "ansc_std",   mlp_model(hidden=(1024, 512, 256), dropout=(0.5, 0.4, 0.3), input_dropout=0.15, epochs=40), "1024-512-256, ansc"),
    ("M4_mlp_4layer_T",     "ansc_std_T", mlp_model(hidden=(2048, 1024, 512, 256), dropout=(0.5, 0.5, 0.4, 0.3), input_dropout=0.15, epochs=40), "2048-1024-512-256, ansc+tSNE"),
    ("M5_resmlp_T_bag3",    "ansc_std_T", mlp_model(residual_blocks=4, width=768, block_dropout=0.3, input_dropout=0.15, epochs=40, lr=1e-3, n_bags=3), "residual 4x768, ansc+tSNE, bag 3"),
]
for name, view, model, note in mlp_runs:
    run_cv(name, model, V(view)[0], y, V(view)[1], family="MLP", note=note, submit=SUBMIT)
""")
code("""
plot_curves([r[0] for r in mlp_runs], "MLP: train (dashed) vs validation (solid) loss per epoch", ylim=(0.3, 0.8))
print("parameters per net:", {n: load_curves(n)[0]["n_params"] for n, *_ in mlp_runs})
""")

# ---------------- Comparison
md("""
## Comparison of all single models
### Scores (CV and Kaggle)
""")
code("""
FAMS = ["KNN", "XGBoost", "RandomForest", "LightGBM", "MLP"]
res = results_table(FAMS)
try:
    res = res.merge(kaggle_scores(), on="name", how="left")
except Exception as e:
    print("could not reach Kaggle:", e)
res["accuracy"] = [accuracy_score(y, np.load(ART_DIR / f"{n}_oof.npy").argmax(1)) for n in res.name]
res.round(5)
""".replace('"LightGBM"', '"LightGBM"'))
code("""
pal = dict(zip(FAMS, ["#2ca02c", "#1f77b4", "#8c564b", "#ff7f0e", "#d62728"]))
r = res.sort_values("cv_logloss", ascending=False)
fig, ax = plt.subplots(figsize=(10, 0.32 * len(r) + 1.5))
bars = ax.barh(r.name, r.cv_logloss, color=[pal[f] for f in r.family])
ax.bar_label(bars, fmt="%.4f", fontsize=7, padding=2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=f) for f, c in pal.items()], loc="lower right")
ax.set_xlabel("5-fold CV log loss (lower is better)"); ax.set_title("All single-model runs")
ax.set_xlim(0, min(r.cv_logloss.max(), 2.5) * 1.1)
plt.tight_layout(); plt.show()
""")
md("### Did the t-SNE features help?\nFor each family we compare the same model with and without the t-SNE features.")
code("""
pairs = [("KNN", "K3_knn128_log", "K6_knn64_log_T"), ("XGBoost", "X3_xgb_tuned", "X5_xgb_tuned_T"),
         ("XGBoost", "X4_xgb_tuned_tfidf", "X6_xgb_tuned_tfidf_T"), ("RandomForest", "R3_rf300_calibrated", "R4_rf300_cal_T"),
         ("MLP", "M3_mlp_3layer", "M4_mlp_4layer_T")] + [("LightGBM", "G3_lgbm_tuned", "G5_lgbm_tuned_T"), ("LightGBM", "G4_lgbm_tuned_tfidf", "G6_lgbm_tuned_tfidf_T")]
cv = res.set_index("name").cv_logloss
pd.DataFrame([dict(family=f, without=a, cv_without=cv[a], with_tsne=b, cv_with=cv[b], gain=round(cv[a] - cv[b], 5))
              for f, a, b in pairs if a in cv and b in cv])
""")
md("### Confusion matrices: best run of each family\nRow-normalised, so each row shows where the products of a true class end up.")
code("""
best = res.sort_values("cv_logloss").groupby("family").head(1).set_index("family").loc[[f for f in FAMS if f in set(res.family)]]
fig, axes = plt.subplots(1, len(best), figsize=(4.3 * len(best), 4.2))
for ax, (fam, r) in zip(np.atleast_1d(axes), best.iterrows()):
    cm = confusion_matrix(y, np.load(ART_DIR / f"{r['name']}_oof.npy").argmax(1), normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 6},
                xticklabels=range(1, 10), yticklabels=range(1, 10))
    ax.set_title(f"{fam}: {r['name']}\\nCV {r['cv_logloss']:.4f}", fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("true")
plt.tight_layout(); plt.show()
""")
md("""
## How different are the models? (diversity analysis)
An ensemble only gains when its members make **different mistakes**. We measure diversity in three ways:
1. **Correlation of P(true class)** between runs. High correlation means the runs are right and wrong on the same products.
2. **Disagreement rate:** the % of products where two models predict a different top class.
3. **Hierarchical clustering** of the runs, using 1 − correlation as the distance. Runs in different branches are the best partners for a vote.
""")
code("""
names = res.name.tolist()
p_true = pd.DataFrame({n: np.load(ART_DIR / f"{n}_oof.npy")[np.arange(len(y)), y] for n in names})
corr = p_true.corr()
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr, cmap="viridis", ax=ax, annot=True, fmt=".2f", annot_kws={"size": 5}, vmin=0.3, vmax=1)
ax.set_title("Correlation of OOF P(true class) between all runs")
plt.tight_layout(); plt.show()
""")
code("""
bn = best.name.tolist()
am = {n: np.load(ART_DIR / f"{n}_oof.npy").argmax(1) for n in bn}
dis = pd.DataFrame([[np.mean(am[a] != am[b]) * 100 for b in bn] for a in bn],
                   index=[f"{f}\\n{n}" for f, n in zip(best.index, bn)], columns=best.index)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(dis, annot=True, fmt=".1f", cmap="magma_r", ax=ax)
ax.set_title("Disagreement (% of products with different top class): best run per family")
plt.tight_layout(); plt.show()
""")
code("""
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
D = squareform(np.clip(1 - corr.values, 0, None), checks=False)
fig, ax = plt.subplots(figsize=(13, 5))
dendrogram(linkage(D, "average"), labels=corr.index.tolist(), leaf_rotation=90, ax=ax,
           link_color_func=lambda k: "gray")
for lbl in ax.get_xmajorticklabels():
    lbl.set_color(pal[res.set_index("name").family[lbl.get_text()]])
ax.set_ylabel("1 - correlation"); ax.set_title("Which runs make similar mistakes? (labels coloured by family)")
plt.tight_layout(); plt.show()
""")
md("### Per-class log loss of the best run in each family\nThis shows which classes each family handles well or badly.")
code("""
pc = pd.DataFrame({fam: [log_loss(y[y == c], np.clip(np.load(ART_DIR / f"{r['name']}_oof.npy")[y == c], 1e-15, 1), labels=range(9))
                         for c in range(9)] for fam, r in best.iterrows()}, index=[f"Class_{c+1}" for c in range(9)]).T
fig, ax = plt.subplots(figsize=(11, 3.8))
sns.heatmap(pc, annot=True, fmt=".2f", cmap="rocket_r", ax=ax)
ax.set_title("Per-class log loss (lower is better), best run per family")
plt.tight_layout(); plt.show()
""")
md("""
## Conclusions from the single-model study

**1. Best single models**

| rank | run | CV log loss | Kaggle public | Kaggle private |
|---|---|---|---|---|
| 1 | X5 XGBoost tuned + t-SNE | 0.4274 | 0.4116 | **0.4133** |
| 2 | G5 LightGBM tuned + t-SNE | 0.4295 | 0.4130 | 0.4150 |
| 3 | X6 XGBoost tuned + TF-IDF + t-SNE | 0.4298 | 0.4146 | 0.4151 |
| best MLP | M5 residual MLP + t-SNE, bag 3 | 0.4514 | 0.4331 | 0.4386 |
| best RF | R4 calibrated RF + t-SNE | 0.4559 | 0.4435 | 0.4466 |
| best KNN | K5 KNN on t-SNE maps only | 0.6094 | 0.7008 | 0.7214 |

**2. The t-SNE features help every family.** The CV gain from adding them was:
- Random Forest: −0.052
- KNN: −0.045
- XGBoost: −0.029
- LightGBM: −0.023
- MLP: −0.005

They help tree models and KNN most, because the 2-D coordinates summarise each product's neighbourhood in a form that a single split or a distance can use directly.
Adding TF-IDF on top of t-SNE did **not** help any family.

**3. Complexity helps, up to a point.**
- **Tuning:** gives about 0.01 for XGBoost and LightGBM.
- **Calibration:** gives about 0.05 for Random Forest (R2 → R3), because raw forests are over-confident.
- **MLP:** going from 1 to 2 layers gives a large gain. Going from 2 to 4 plain layers gives almost none, because the deeper nets over-fit sooner (see the train/valid gap in the curves). The residual architecture with bagging (M5, 4.8 M parameters per net) is clearly the best MLP.
- **KNN:** the number of neighbours *k* must be large enough (≥ 32) to avoid 0-probabilities. KNN scores clearly worse on Kaggle than in CV. A likely reason is that test products are, on average, a little further from their training neighbours than training products are from each other, so KNN's confident probabilities transfer badly.

**4. Diversity: what to combine in the champion vote.**
- **XGBoost and LightGBM are near-twins.** Their best runs disagree on only 3.5% of products, and the dendrogram puts all the t-SNE tree models in one tight branch.
- **The MLP and KNN make the most different mistakes**, disagreeing with the tree models on 9–13% of products.
- **The per-class table shows complementary strengths.** The MLP is best on Class 1 and Class 5, while the boosted trees are best on Classes 3 and 4. All families struggle with Classes 1, 3, 4 and 7.

So a good champion should take **one strong tree model (X5 or G5) + the MLP (M5) + the calibrated forest (R4) + a KNN (K5)**, one from each branch of the dendrogram, rather than many runs from the same family.
""")

build(C, NB_DIR / "03_single_models.ipynb")
