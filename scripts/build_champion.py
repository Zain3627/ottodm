"""Generate notebooks/04_champion_A5.ipynb: the champion model (A5_blend), end to end."""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def build(cells, path):
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(cells):
        lines = [l + "\n" for l in src.strip("\n").split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        cell = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i}", "metadata": {}, "source": lines}
        if kind != "md":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    path.write_text(json.dumps(nb, indent=1))
    print("wrote", path, len(cells), "cells")

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md("""
# 04 · Champion model: **A5_blend**
**Otto Group Product Classification. Kaggle late submission: private LB 0.38929, public LB 0.38705**
(5-fold CV log loss 0.40263)

This notebook rebuilds the champion model from start to finish and **writes the submission CSV**.
Every stage caches its out-of-fold (OOF) and test predictions in `artifacts/`.
- **If the cache is present**, each cell just loads its result and the whole notebook runs in a few minutes.
- **If a cache file is missing**, that stage is retrained with exactly the settings used for the submission. That can take hours on a laptop; the slowest stages were run on Kaggle T4 GPUs.

## Architecture
```
 Level 0  FEATURES      raw counts (93) · log / Anscombe / TF-IDF views · 8 t-SNE maps (16)
                        · distance to nearest neighbours of each class in log, TF-IDF and t-SNE space (81)
                        · row stats (2)
 Level 1a KNN LAYER     6 KNN models on transformed data (log, TF-IDF, t-SNE, KNN-distance space)
 Level 1b EXPERTS       6 models, chosen for complementary per-class strengths:
                        X5 XGBoost · G5 LightGBM · SB2 XGBoost(+KNN layer) · N6 MLP x40 · SB5 MLP(+KNN layer) · M5 residual MLP
 Level 2a MLP GATE      learns, per product, how much to trust each expert (context = t-SNE + KNN distances)
 Level 2b STACKERS      XGBoost (5 seeds) and Logistic Regression on [experts + 2 KNNs + gate + context]
 Level 3  BLEND         0.405 * XGB-stacker + 0.595 * LogReg-stacker   ->  submission
```
**Why this design?** Each choice comes from an earlier experiment (notebook 03 and the stacking experiments):
- **Neighbourhood information drives the gains.** KNN-distance features improved the stack by about 0.011 on the leaderboard.
- **Only "honest" experts are used.** These are models whose CV agrees with the leaderboard. Some neighbour-based models look too good in CV, and a gate would over-trust them.
- **The experts are chosen for diversity.** Each wins on different classes: trees on Classes 2, 4, 8 and 9; MLPs on Classes 1, 6 and 7.
- **A gate plus two simple stackers.** The XGB and LogReg stackers make different errors, so the blend beats each one.
""")

md("## 0. Setup")
code("""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import log_loss, accuracy_score, confusion_matrix
from sklearn.neighbors import NearestNeighbors

from project.common import (ART_DIR, SUB_DIR, N_CLASSES, load_data, feature_view, run_cv, ll, knn_model,
                            xgb_model, lgbm_model, mlp_model, make_submission, t_log, t_standard, t_tfidf)
from project.features import tsne_maps
from project.stack_jobs import gate, final_models
from project.stacking import blend, fit_blend

sns.set_theme(style="whitegrid")
train, test, X, y, X_test, test_ids = load_data()
print("train", X.shape, " test", X_test.shape)
""")

# ------------------------------------------------------------------ features
md("""
## 1. Level 0: features
### 1.1 t-SNE maps
There are 8 two-dimensional t-SNE embeddings of **all train + test products**, built from different views of the data (log, TF-IDF, Anscombe) and perplexities 5 to 100.
t-SNE does not use labels, so embedding train and test together leaks nothing. Notebook 02 explains the maps in detail.
""")
code("""
T_tr, T_te = tsne_maps()          # cached in artifacts/tsne_maps.npy (about 35 min to compute from scratch)
print("t-SNE features:", T_tr.shape)
""")
md("""
### 1.2 Distance to each class (KNN distances)
For each of the 9 classes, we measure 3 distances: to the **nearest** product of that class, and the mean distance to its **2** and **4** nearest products of that class. That gives 27 features per space, and we use 3 spaces (log-standardised counts, TF-IDF and t-SNE), so **81 features** in total.

Training products are measured **leave-one-out**: a product never counts as its own neighbour.
""")
code("""
def class_distance_features(A, At, path):
    \"\"\"27 features: distance to the 1st / mean of 2 / mean of 4 nearest neighbours of each class.\"\"\"
    if path.exists():
        d = np.load(path); return d["tr"], d["te"]
    D, Dt = np.zeros((len(y), 27), np.float32), np.zeros((len(At), 27), np.float32)
    for c in range(N_CLASSES):
        nn = NearestNeighbors(n_neighbors=5, algorithm="brute", n_jobs=6).fit(A[y == c])
        d, _ = nn.kneighbors(A)
        own = y == c
        d[own] = np.c_[d[own, 1:], d[own, -1:]]             # leave-one-out for products of class c
        dt = np.vstack([nn.kneighbors(At[s:s + 20000], 4)[0] for s in range(0, len(At), 20000)])
        for dd, out in [(d[:, :4], D), (dt, Dt)]:
            out[:, 3*c], out[:, 3*c+1], out[:, 3*c+2] = dd[:, 0], dd[:, :2].mean(1), dd[:, :4].mean(1)
    np.savez(path, tr=D, te=Dt)
    return D, Dt

spaces = {"log":   (t_standard(*t_log(X, X_test)), ART_DIR / "knn_dist_feats.npz"),
          "tfidf": (t_tfidf(X, X_test),             ART_DIR / "knn_dist_tfidf.npz"),
          "tsne":  ((T_tr, T_te),                   ART_DIR / "knn_dist_tsne.npz")}
for name, ((A, At), path) in spaces.items():
    D, _ = class_distance_features(A, At, path)
    print(f"{name:6s} space: 'closest class' rule alone is {accuracy_score(y, D[:, 0::3].argmin(1)):.1%} accurate")
""")

# ------------------------------------------------------------------ KNN layer
md("""
## 2. Level 1a: KNN layer
These are KNN classifiers on the **transformed** data, each giving out-of-fold class probabilities, all on the same 5 folds.
Two of them, **Q5** and **Q7**, go straight into the final stackers. The others feed the expert models SB2 and SB5 as extra features.

| model | data | k | used by |
|---|---|---|---|
| Q2 | log, standardised | 4 | SB2, SB5 |
| K2 | log, standardised | 32 | SB2, SB5 |
| K4 | TF-IDF, cosine distance | 64 | SB2, SB5 |
| Q3 | t-SNE | 16 | SB2, SB5 |
| **Q5** | t-SNE | 256 | SB2, SB5, **stackers** |
| **Q7** | KNN-distance features | 64 | **stackers** |
""")
code("""
knn_layer = [
    ("Q2_knn4_log",        "log_std", knn_model(k=4, k_curve_max=64)),
    ("K2_knn32_log",       "log_std", knn_model(k=32)),
    ("K4_knn64_tfidf_cos", "tfidf",   knn_model(k=64, metric="cosine")),
    ("Q3_knn16_T",         "T_std",   knn_model(k=16, k_curve_max=128)),
    ("Q5_knn256_T",        "T_std",   knn_model(k=256)),
    ("Q7_knn64_knnfeat",   "knn|std", knn_model(k=64, k_curve_max=128)),
]
rows = []
for name, view, model in knn_layer:
    A, At = feature_view(view, X, X_test)
    _, _, s = run_cv(name, model, A, y, At, family="KNN layer", note=view, verbose=False)
    rows.append(dict(model=name, view=view, cv_logloss=round(s, 4)))
pd.DataFrame(rows)
""")

# ------------------------------------------------------------------ experts
md("""
## 3. Level 1b: the six experts
Each expert is a strong single model, and each one was submitted to Kaggle on its own. They were chosen because they **complement each other**: each family is best on different classes.

| expert | algorithm | input | key settings |
|---|---|---|---|
| **X5** | XGBoost (GPU) | raw + t-SNE | depth 9, lr 0.05, 45% columns per tree, early stopping then refit |
| **G5** | LightGBM | raw + t-SNE | 63 leaves, lr 0.03, 40% features, bagging 0.8 |
| **SB2** | XGBoost | raw + KNN-layer probabilities + KNN distances + t-SNE | same as X5 |
| **N6** | MLP 512-512 | Anscombe + KNN distances (standardised) | dropout 0.3, 30 epochs, **average of 40 nets** |
| **SB5** | MLP 512-512 | log + KNN layer + KNN distances + t-SNE | dropout 0.3, 30 epochs, average of 5 nets |
| **M5** | residual MLP (4 blocks x 768) | Anscombe + t-SNE | BN, dropout 0.3, 40 epochs, average of 3 nets |
""")
code("""
xgb_tuned = dict(eta=0.05, max_depth=9, min_child_weight=4, subsample=0.85, colsample_bytree=0.45,
                 colsample_bylevel=0.8, gamma=0.5, reg_lambda=2)
lgb_tuned = dict(learning_rate=0.03, num_leaves=63, feature_fraction=0.4, bagging_fraction=0.8,
                 bagging_freq=1, lambda_l2=2, min_child_samples=10)
experts = [
    ("X5_xgb_tuned_T",              "raw_T",                lambda: xgb_model(xgb_tuned)),
    ("G5_lgbm_tuned_T",             "raw_T",                lambda: lgbm_model(lgb_tuned)),
    ("SB2_xgb_raw_K_T",             "raw+kprob+knn3+T",     lambda: xgb_model(xgb_tuned)),
    ("N6_mlp512x2_ansc_knn3_bag40", "ansc_std+knn3|std",    lambda: mlp_model(hidden=(512, 512), dropout=(0.3, 0.3),
                                                                              input_dropout=0.1, epochs=30, n_bags=40)),
    ("SB5_mlp_log_K_T",             "log+kprob+knn3+T|std", lambda: mlp_model(hidden=(512, 512), dropout=(0.3, 0.3),
                                                                              input_dropout=0.1, epochs=30, n_bags=5)),
    ("M5_resmlp_T_bag3",            "ansc_std_T",           lambda: mlp_model(residual_blocks=4, width=768, block_dropout=0.3,
                                                                              input_dropout=0.15, epochs=40, lr=1e-3, n_bags=3)),
]
EXPERTS = [e[0] for e in experts]
kaggle_private = {"X5_xgb_tuned_T": 0.41330, "G5_lgbm_tuned_T": 0.41497, "SB2_xgb_raw_K_T": 0.41441,
                  "N6_mlp512x2_ansc_knn3_bag40": 0.41281, "SB5_mlp_log_K_T": 0.41418, "M5_resmlp_T_bag3": 0.43864}
rows = []
for name, view, make in experts:
    A, At = feature_view(view, X, X_test)
    oof, _, s = run_cv(name, make(), A, y, At, family="Expert", note=view, verbose=False)
    rows.append(dict(expert=name, input=view, cv_logloss=round(s, 4), accuracy=round(accuracy_score(y, oof.argmax(1)), 4),
                     kaggle_private=kaggle_private[name]))
pd.DataFrame(rows)
""")
md("### Each expert's strength by class\nThis is the per-class log loss of each expert; lower is better, and the best expert for each class is in **bold** colour. The experts win on different classes, which is what makes a gate useful.")
code("""
pc = pd.DataFrame({n: [log_loss(y[y == c], np.clip(np.load(ART_DIR / f"{n}_oof.npy")[y == c], 1e-15, 1), labels=range(9))
                       for c in range(9)] for n in EXPERTS}, index=[f"Class_{c+1}" for c in range(9)]).T
fig, ax = plt.subplots(figsize=(12, 3.8))
sns.heatmap(pc, annot=True, fmt=".3f", cmap="rocket_r", ax=ax, cbar_kws={"label": "log loss"})
for j in range(9):
    i = pc.iloc[:, j].values.argmin(); ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="cyan", lw=2.5))
ax.set_title("Per-class log loss of the six experts (cyan box = best expert for that class)")
plt.tight_layout(); plt.show()
""")
code("""
am = {n: np.load(ART_DIR / f"{n}_oof.npy").argmax(1) for n in EXPERTS}
dis = pd.DataFrame([[100 * np.mean(am[a] != am[b]) for b in EXPERTS] for a in EXPERTS],
                   index=[n.split('_')[0] for n in EXPERTS], columns=[n.split('_')[0] for n in EXPERTS])
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(dis, annot=True, fmt=".1f", cmap="magma_r", ax=ax)
ax.set_title("Disagreement between experts (% of products with a different top class)")
plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------ gate
md("""
## 4. Level 2a: MLP gate
A small neural network, the **gate**, reads each product's **context** and outputs one weight per expert (a softmax over the 6 experts). The context is the 16 t-SNE coordinates, the 81 KNN distances and 2 row stats, plus the experts' log-probabilities.
Its prediction is the **weighted mixture of the experts' probabilities**, so it learns *which expert to trust in which region of the data*.

- Architecture: context → Linear(128) → BatchNorm → PReLU → Dropout 0.3 → Linear(6) → softmax weights.
- The output layer starts at zero, so training begins from a plain average of the experts.
- Training: log loss, AdamW with a one-cycle schedule, 25 epochs, **average of 5 nets**, same 5 folds.
""")
code("""
gate("A5_gate", EXPERTS, y)        # cached: artifacts/A5_gate_*.npy
""")

# ------------------------------------------------------------------ stackers + blend
md("""
## 5. Level 2b and 3: two stackers and the final blend
Both stackers see the same inputs: **6 experts + the 2 KNNs (Q5, Q7) + the gate**, each as 9 probabilities, plus the context (KNN distances, t-SNE, row stats). That is 171 columns.
- **XGBoost stacker:** depth 5, lr 0.04, 35% of columns per tree, gamma 0.5, λ 3, averaged over **5 seeds**.
- **Logistic-regression stacker:** on log-probabilities and the context, standardised, C = 0.02.
- **Blend:** arithmetic weights fitted to minimise the OOF log loss.
""")
code("""
final_models("A5", EXPERTS + ["Q5_knn256_T", "Q7_knn64_knnfeat", "A5_gate"], y)
""")

# ------------------------------------------------------------------ results
md("## 6. Results")
code("""
O = lambda n: np.load(ART_DIR / f"{n}_oof.npy")
Te = lambda n: np.load(ART_DIR / f"{n}_test.npy")
s, kind, w = fit_blend(y, [O("A5_xgb"), O("A5_lr")], kinds=("arith",))
print(f"blend weights: XGB stacker {w[0]:.3f}, LogReg stacker {w[1]:.3f}   ->   CV log loss {s:.5f}")
champ_oof = blend([O("A5_xgb"), O("A5_lr")], w, kind)
champ_test = blend([Te("A5_xgb"), Te("A5_lr")], w, kind)

stages = pd.DataFrame([
    ("best expert alone (N6 MLP x40)", ll(y, O("N6_mlp512x2_ansc_knn3_bag40")), 0.41281),
    ("plain average of the 6 experts", ll(y, np.mean([O(n) for n in EXPERTS], 0)), None),
    ("MLP gate over the 6 experts", ll(y, O("A5_gate")), None),
    ("XGB stacker", ll(y, O("A5_xgb")), None),
    ("LogReg stacker", ll(y, O("A5_lr")), None),
    ("CHAMPION: blend of the two stackers", ll(y, champ_oof), 0.38929),
], columns=["stage", "cv_logloss", "kaggle_private"]).round(5)
stages
""")
code("""
fig, ax = plt.subplots(figsize=(10, 3.8))
r = stages.iloc[::-1]
bars = ax.barh(r.stage, r.cv_logloss, color=["#d62728"] + ["#1f77b4"] * (len(r) - 1))
ax.bar_label(bars, fmt="%.4f", padding=3)
ax.set_xlim(0.38, r.cv_logloss.max() * 1.02); ax.set_xlabel("5-fold CV log loss (lower is better)")
ax.set_title("From a single expert to the champion")
plt.tight_layout(); plt.show()
""")
md("### Leaderboard comparison (Kaggle late submissions)")
code("""
pd.DataFrame([
    ("1st place of the competition (2015)", "33 L1 models, 3 levels", None, 0.38243),
    ("K_seq_blend (our largest stack)", "21 L1 models + gate", 0.40419, 0.38811),
    ("T14 (XGB stack)", "17 L1 models", 0.40479, 0.38821),
    ("**A5_blend (champion)**", "8 L1 models + gate", 0.40263, 0.38929),
    ("best single model (N6)", "1 model", 0.42532, 0.41281),
], columns=["model", "size", "cv_logloss", "kaggle_private"])
""")
md("### Errors of the champion")
code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
cm = confusion_matrix(y, champ_oof.argmax(1), normalize="true")
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=axes[0], annot_kws={"size": 7},
            xticklabels=range(1, 10), yticklabels=range(1, 10))
axes[0].set_title(f"Confusion matrix (row-normalised), accuracy {accuracy_score(y, champ_oof.argmax(1)):.3f}")
axes[0].set_xlabel("predicted"); axes[0].set_ylabel("true")
pcl = [log_loss(y[y == c], np.clip(champ_oof[y == c], 1e-15, 1), labels=range(9)) for c in range(9)]
share = [(-np.log(np.clip(champ_oof[y == c, c], 1e-15, 1))).sum() for c in range(9)]
axes[1].bar([f"C{c+1}" for c in range(9)], np.array(share) / sum(share), color="indianred")
for i, v in enumerate(pcl): axes[1].text(i, share[i] / sum(share) + 0.005, f"{v:.2f}", ha="center", fontsize=8)
axes[1].set_title("Share of total log loss by true class (labels = mean loss)")
plt.tight_layout(); plt.show()
""")
md("Most of the remaining error is in **Classes 2, 3 and 4**, a group of very similar products. Every model, and every combination of models, confuses them.")

# ------------------------------------------------------------------ submission
md("## 7. Write the submission file")
code("""
path = make_submission(champ_test, "champion_A5", test_ids)
sub = pd.read_csv(path)
print("rows sum to 1:", np.allclose(sub.iloc[:, 1:].sum(axis=1), 1, atol=1e-4))
ref = SUB_DIR / "to_submit_v2" / "01_A5_blend.csv"
if ref.exists():
    diff = np.abs(pd.read_csv(ref).iloc[:, 1:].values - sub.iloc[:, 1:].values).max()
    print(f"max difference to the file submitted to Kaggle (01_A5_blend.csv): {diff:.2e}")
sub.head()
""")
md("""
**Submit with:**
```bash
kaggle competitions submit -c otto-group-product-classification-challenge -f submissions/champion_A5.csv -m "A5_blend champion"
```
""")

build(C, NB_DIR / "04_champion_A5.ipynb")
