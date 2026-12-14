"""SIMPLE stack experiments (few level-1 models, KNN-based features).
Usage: uv run python scripts/simple_stack.py T1 T2 ... [--no-submit]

Level-1 'core'  : X5 (XGBoost + t-SNE) and M5 (residual MLP)  -> 2 models
KNN block       : KNN class probabilities at k = 2..1024 on raw counts (10 cheap models,
                  one neighbour search)
KNN distances   : distance to nearest neighbours of each class in log, TF-IDF and
                  t-SNE space (81 features)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

from project.common import load_data, mlp_model, run_cv, t_standard, xgb_model
from project.stacking import context, l1_probs

SUBMIT = "--no-submit" not in sys.argv
_, _, X, y, Xt, _ = load_data()

CORE = ["X5_xgb_tuned_T", "M5_resmlp_T_bag3"]
KNN10 = [f"KR{k}_raw" for k in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]]
DIST = ("knn", "knn_tfidf", "knn_tsne")
L2_XGB = dict(eta=0.04, max_depth=5, min_child_weight=6, subsample=0.8, colsample_bytree=0.35, gamma=0.5, reg_lambda=3)

EXPS = {
    #  name : (level-1 models, context features, note)
    "T1": (CORE, (), "XGB+MLP probs only"),
    "T2": (CORE + KNN10, (), "XGB+MLP + 10 multi-scale KNN"),
    "T3": (CORE + KNN10, DIST + ("tsne", "stats"), "XGB+MLP + 10 KNN + knn-dist(3 spaces) + tSNE + row stats"),
    "T4": (CORE, DIST + ("tsne", "stats"), "XGB+MLP + knn-dist(3 spaces) + tSNE + row stats (no KNN probs)"),
    "T5": (CORE + KNN10, DIST + ("tsne", "stats", "log"), "T3 + log raw features"),
    "T6": (["X5_xgb_tuned_T"] + KNN10, DIST + ("tsne", "stats"), "XGB only + KNN block + dists"),
    "T7": (CORE + ["G5_lgbm_tuned_T", "E6_et_cal_T_knn"] + KNN10, DIST + ("tsne", "stats"), "T3 + LightGBM + ExtraTrees"),
    "T8": (CORE + ["Q5_knn256_T", "Q7_knn64_knnfeat"], DIST + ("tsne", "stats"), "T4 + 2 best KNNs (tSNE k=256, knn-feat k=64)"),
    "T9": (["Z1_xgb_raw_T_knn3", "Z2_mlp_log_T_knn3_bag3"], DIST + ("tsne", "stats"), "dist-aware XGB+MLP + dists"),
    "T10": (CORE + ["Z1_xgb_raw_T_knn3", "Z2_mlp_log_T_knn3_bag3"], DIST + ("tsne", "stats"), "X5+M5+Z1+Z2 + dists"),
    "T11": (CORE + KNN10 + ["Q5_knn256_T", "Q7_knn64_knnfeat"], DIST + ("tsne", "stats"),
            "XGB+MLP + KNN family (10 scales raw + tSNE k=256 + knn-feat k=64) + dists"),
    "T12": (CORE + ["G5_lgbm_tuned_T", "E6_et_cal_T_knn"] + KNN10 + ["Q5_knn256_T", "Q7_knn64_knnfeat"], DIST + ("tsne", "stats"),
            "T7 + 2 best KNNs"),
    "T13": (CORE + KNN10 + ["Q5_knn256_T", "Q7_knn64_knnfeat"], DIST + ("tsne", "stats", "kmeans"),
            "T11 + k-means distance features"),
    "T14": (CORE + ["G5_lgbm_tuned_T", "E6_et_cal_T_knn"] + KNN10 + ["Q5_knn256_T", "Q7_knn64_knnfeat", "N6_mlp512x2_ansc_knn3_bag40"],
            DIST + ("tsne", "stats"), "T12 + N6 (MLP bag40 with knn-dist)"),
    "T15": (CORE + ["G5_lgbm_tuned_T", "E6_et_cal_T_knn"] + KNN10 + ["Q5_knn256_T", "Q7_knn64_knnfeat", "N6_mlp512x2_ansc_knn3_bag40",
             "N7_mlp512x2_log_knn3T_bag20"], DIST + ("tsne", "stats"), "T14 + N7 (second bagged MLP with knn-dist)"),
}


def design(names, ctx, log_probs=False):
    P, Pt = l1_probs(names)
    if log_probs:
        P, Pt = np.log(P), np.log(Pt)
    C, Ct = context(ctx)
    return (np.hstack([P.reshape(len(P), -1), C]).astype(np.float32),
            np.hstack([Pt.reshape(len(Pt), -1), Ct]).astype(np.float32))


def bagged_xgb(params, seeds=(42, 1, 2, 3, 4)):
    """Average of level-2 XGBoosts with different random seeds (bagging)."""
    fs = [xgb_model(dict(params, seed=s)) for s in seeds]

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        outs = [f(Xtr, ytr, Xva, yva, Xte) for f in fs]
        return (sum(o[0] for o in outs) / len(outs), sum(o[1] for o in outs) / len(outs), outs[0][2])

    return fit_predict


def run(e, model="xgb"):
    names, ctx, note = EXPS[e]
    if model == "bag":
        A, At = design(names, ctx)
        return run_cv(f"{e}_xgbbag5", bagged_xgb(L2_XGB), A, y, At, family="SimpleStack",
                      note=f"L2 XGB bagged x5 seeds: {note} [{len(names)} L1 models]", submit=SUBMIT)
    if model == "lr":     # linear stacker: logistic regression on log-probs + context (standardised)
        from sklearn.linear_model import LogisticRegression
        from project.common import sk_model
        A, At = t_standard(*design(names, ctx, log_probs=True))
        return run_cv(f"{e}_lr", sk_model(lambda: LogisticRegression(C=0.02, max_iter=3000)), A, y, At,
                      family="SimpleStack", note=f"L2 LogReg: {note} [{len(names)} L1 models]", submit=SUBMIT)
    if model == "et":     # calibrated ExtraTrees stacker (3rd component of the 1st-place top layer)
        from project.common import rf_model
        A, At = design(names, ctx)
        return run_cv(f"{e}_et", rf_model(300, max_features=0.3, min_samples_leaf=3, calibrate=True, extra=True),
                      A, y, At, family="SimpleStack", note=f"L2 ExtraTrees calibrated: {note} [{len(names)} L1 models]",
                      submit=SUBMIT)
    if model == "xgb":
        A, At = design(names, ctx)
        return run_cv(f"{e}_xgb", xgb_model(L2_XGB), A, y, At, family="SimpleStack",
                      note=f"L2 XGB: {note} [{len(names)} L1 models]", submit=SUBMIT)
    A, At = t_standard(*design(names, ctx, log_probs=True))
    return run_cv(f"{e}_mlp", mlp_model(hidden=(512, 256), dropout=(0.5, 0.3), input_dropout=0.2, epochs=25,
                                        lr=1e-3, n_bags=5),
                  A, y, At, family="SimpleStack", note=f"L2 MLP: {note} [{len(names)} L1 models]", submit=SUBMIT)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a.startswith("T"):
            e, _, m = a.partition(":")
            run(e, m or "xgb")
