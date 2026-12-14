"""Level-2 stacking experiments. Usage:
    uv run python scripts/stack_exp.py S1 S2 ...   [--no-submit] [--l1 POOL]
Each experiment is cached in artifacts/ and logged in artifacts/results.csv
(family 'Stack-L2'); with submission enabled it is uploaded to Kaggle.
"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")

from project.common import ART_DIR, load_data, mlp_model, results_table, run_cv, xgb_model, logreg_model
from project.stacking import gated_matrix, gated_model, l2_matrix

SUBMIT = "--no-submit" not in sys.argv
_, _, X, y, Xt, _ = load_data()

FAMS = ["KNN", "XGBoost", "RandomForest", "LightGBM", "MLP"]
ALL = results_table(FAMS).name.tolist()                     # 28 single models
BEST5 = ["X5_xgb_tuned_T", "G5_lgbm_tuned_T", "M5_resmlp_T_bag3", "R4_rf300_cal_T", "K5_knn64_tsne"]
EXTRA = [n for n in results_table().name if n.startswith(("N", "Y", "Q", "E", "H"))]  # new L1 from Kaggle kernels
POOLS = {"all": ALL, "best5": BEST5, "all+": ALL + EXTRA}

L2_XGB = dict(eta=0.04, max_depth=5, min_child_weight=6, subsample=0.8, colsample_bytree=0.35, gamma=0.5, reg_lambda=3)


def exp(name, pool):
    names = POOLS[pool]
    tag = f"{pool}({len(names)})"
    if name == "S1":     # simplest: multinomial logistic regression on log-probabilities
        A, At = l2_matrix(names, prob="log", standardize=True)
        return run_cv(f"S1_lr_{pool}", logreg_model(C=0.05), A, y, At, family="Stack-L2",
                      note=f"LogReg on log-probs of {tag}", submit=SUBMIT)
    if name == "S2":     # XGBoost on probabilities only
        A, At = l2_matrix(names)
        return run_cv(f"S2_xgb_probs_{pool}", xgb_model(L2_XGB), A, y, At, family="Stack-L2",
                      note=f"XGB on probs of {tag}", submit=SUBMIT)
    if name == "S3":     # XGBoost on probabilities + context features
        A, At = l2_matrix(names, ctx_kinds=("tsne", "knn", "log"))
        return run_cv(f"S3_xgb_ctx_{pool}", xgb_model(L2_XGB), A, y, At, family="Stack-L2",
                      note=f"XGB on probs of {tag} + tSNE + knn-dist + log", submit=SUBMIT)
    if name == "S4":     # MLP on log-probabilities + context
        A, At = l2_matrix(names, ctx_kinds=("tsne", "knn", "log"), prob="log", standardize=True)
        return run_cv(f"S4_mlp_ctx_{pool}", mlp_model(hidden=(512, 256), dropout=(0.5, 0.3), input_dropout=0.2,
                                                       epochs=25, lr=1e-3, n_bags=5),
                      A, y, At, family="Stack-L2", note=f"MLP on log-probs of {tag} + ctx", submit=SUBMIT)
    if name in ("S5", "S6", "S7"):   # gated mixture of experts
        A, At, n_ctx = gated_matrix(names, ctx_kinds=("tsne", "knn", "log"))
        kw = dict(S5=dict(), S6=dict(per_class=True), S7=dict(per_class=True, residual=True))[name]
        label = dict(S5="gate", S6="gate_perclass", S7="gate_perclass_resid")[name]
        return run_cv(f"{name}_{label}_{pool}", gated_model(n_ctx, len(names), hidden=(256,), **kw), A, y, At,
                      family="Stack-L2", note=f"gated MoE {label} over {tag}", submit=SUBMIT)
    raise ValueError(name)


if __name__ == "__main__":
    pool = sys.argv[sys.argv.index("--l1") + 1] if "--l1" in sys.argv else "all"
    for e in [a for a in sys.argv[1:] if a.startswith("S")]:
        exp(e, pool)
