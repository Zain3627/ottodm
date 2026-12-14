"""Sequential pipeline (user design):

Stage A  KNN layer: KNNs on TRANSFORMED data (log, TF-IDF, t-SNE) + distance-to-class
         features in those spaces. Already computed out-of-fold (K2, Q2, K4, Q3, Q5,
         knn_dist_*), exposed as feature components 'kprob' (45) and 'knn3' (81).
Stage B  expert layer: ORIGINAL counts + Stage-A outputs (+ t-SNE in variants) ->
         XGBoost, LightGBM, calibrated ExtraTrees, MLP.
Stage C  MLP gate over the Stage-B experts (context = t-SNE + KNN distances).
Stage D  XGBoost / LogReg on [experts + gate output + context], then a small blend.

Usage:  uv run python scripts/seq_pipeline.py B-gpu | B-cpu | C | D
"""
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

from project.common import (ART_DIR, feature_view, lgbm_model, load_data, mlp_model, rf_model, run_cv,
                            sk_model, t_standard, xgb_model)
from project.stacking import blend, context, fit_blend, gated_model, l1_probs

_, _, X, y, Xt, _ = load_data()
XGB_T = dict(eta=0.05, max_depth=9, min_child_weight=4, subsample=0.85, colsample_bytree=0.45,
             colsample_bylevel=0.8, gamma=0.5, reg_lambda=2)
LGB_T = dict(learning_rate=0.03, num_leaves=63, feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=2, min_child_samples=10, num_threads=8)
FAM = "Seq"


def V(view):
    return feature_view(view, X, Xt)


STAGE_B = {
    # name: (feature view, model factory, note, device)
    "SB1_xgb_raw_K": ("raw+kprob+knn3", lambda: xgb_model(XGB_T), "XGB on raw + Stage-A KNN probs + KNN dists", "gpu"),
    "SB2_xgb_raw_K_T": ("raw+kprob+knn3+T", lambda: xgb_model(XGB_T), "XGB on raw + Stage-A + tSNE", "gpu"),
    "SB5_mlp_log_K_T": ("log+kprob+knn3+T|std", lambda: mlp_model(hidden=(512, 512), dropout=(0.3, 0.3),
                                                                  input_dropout=0.1, epochs=30, n_bags=5),
                        "MLP 512-512 on log + Stage-A + tSNE, bag 5", "gpu"),
    "SB3_lgbm_raw_K_T": ("raw+kprob+knn3+T", lambda: lgbm_model(LGB_T), "LightGBM on raw + Stage-A + tSNE", "cpu"),
    "SB4_et_raw_K_T": ("raw+kprob+knn3+T", lambda: rf_model(300, max_features=0.3, min_samples_leaf=2,
                                                            calibrate=True, extra=True, n_jobs=4),
                       "ExtraTrees calibrated on raw + Stage-A + tSNE", "cpu"),
}
EXPERT_SETS = {
    # v1: the Stage-B experts (one per algorithm, all on raw + KNN layer + tSNE)
    "v1": ["SB2_xgb_raw_K_T", "SB3_lgbm_raw_K_T", "SB4_et_raw_K_T", "SB5_mlp_log_K_T"],
    # v2: experts CHOSEN BY PER-CLASS COMPLEMENTARITY: Z1 best on C2/C4/C8/C9, Z2 best on C1/C6/C7,
    #     E6 best on C3, B2 = a differently-built MLP, SB3 = LightGBM
    "v2": ["Z1_xgb_raw_T_knn3", "Z2_mlp_log_T_knn3_bag3", "E6_et_cal_T_knn", "B2_mlp512x2_logT_bag15", "SB3_lgbm_raw_K_T"],
    # v3: v2 + the most different model (KNN on tSNE)
    "v3": ["Z1_xgb_raw_T_knn3", "Z2_mlp_log_T_knn3_bag3", "E6_et_cal_T_knn", "B2_mlp512x2_logT_bag15", "SB3_lgbm_raw_K_T",
           "Q5_knn256_T"],
    # v4: only "honest" experts (normal CV->Kaggle offset ~0.010-0.027); drops Z1/E6/KNN whose OOF is
    #     over-optimistic (offset 0.002/0.004/-0.026) so the gate would over-trust them
    "v4": ["SB2_xgb_raw_K_T", "SB3_lgbm_raw_K_T", "SB5_mlp_log_K_T", "Z2_mlp_log_T_knn3_bag3", "N4_resmlp_ansc_knnT_bag5"],
}
EXPERTS = EXPERT_SETS["v1"]
CTX = ("tsne", "knn", "knn_tfidf", "knn_tsne", "stats")


def stage_b(device):
    for name, (view, make, note, dev) in STAGE_B.items():
        if dev == device:
            A, At = V(view)
            run_cv(name, make(), A, y, At, family=FAM, note=f"Stage B: {note}", submit=True)


def gate_inputs(experts):
    P, Pt = l1_probs(experts)
    C, Ct = t_standard(*context(CTX))
    A = np.hstack([C, np.log(P).reshape(len(P), -1)]).astype(np.float32)
    At = np.hstack([Ct, np.log(Pt).reshape(len(Pt), -1)]).astype(np.float32)
    return A, At, C.shape[1]


def stage_c(tag="v1"):
    experts = EXPERT_SETS[tag]
    A, At, n_ctx = gate_inputs(experts)
    variants = {
        "SC1_gate": dict(),
        "SC2_gate_perclass": dict(per_class=True),
        "SC3_gate_resid": dict(residual=True),
        "SC4_gate_ctx_only": dict(gate_sees_probs=False),
    }
    for name, kw in variants.items():
        name = name if tag == "v1" else f"{name}_{tag}"
        run_cv(name, gated_model(n_ctx, len(experts), hidden=(128,), dropout=0.3, epochs=25, n_bags=3, **kw),
               A, y, At, family=FAM, note=f"Stage C: MLP gate over {tag} ({len(experts)} experts) {kw or ''}", submit=True)


def stage_d(tag="v1", gate=None):
    from sklearn.linear_model import LogisticRegression
    gate = gate or ("SC1_gate" if tag == "v1" else f"SC1_gate_{tag}")
    sfx = "" if tag == "v1" else f"_{tag}"
    names = EXPERT_SETS[tag] + [gate]
    P, Pt = l1_probs(names)
    C, Ct = context(CTX)
    A = np.hstack([P.reshape(len(P), -1), C]).astype(np.float32)
    At = np.hstack([Pt.reshape(len(Pt), -1), Ct]).astype(np.float32)
    l2 = dict(eta=0.04, max_depth=5, min_child_weight=6, subsample=0.8, colsample_bytree=0.35, gamma=0.5, reg_lambda=3)
    seeds = (42, 1, 2)
    fs = [xgb_model(dict(l2, seed=s)) for s in seeds]

    def bag(Xtr, ytr, Xva, yva, Xte):
        o = [f(Xtr, ytr, Xva, yva, Xte) for f in fs]
        return sum(a[0] for a in o) / len(o), sum(a[1] for a in o) / len(o), o[0][2]

    run_cv(f"SD1_xgb{sfx}", bag, A, y, At, family=FAM, note=f"Stage D: XGB (3 seeds) on experts + {gate} + ctx", submit=True)
    Al, Alt = t_standard(np.hstack([np.log(P).reshape(len(P), -1), C]), np.hstack([np.log(Pt).reshape(len(Pt), -1), Ct]))
    run_cv(f"SD2_lr{sfx}", sk_model(lambda: LogisticRegression(C=0.02, max_iter=3000)), Al, y, Alt, family=FAM,
           note=f"Stage D: LogReg on experts + {gate} + ctx", submit=True)
    from project.common import kaggle_submit, make_submission
    O = lambda n: np.load(ART_DIR / f"{n}_oof.npy")
    T = lambda n: np.load(ART_DIR / f"{n}_test.npy")
    final = [f"SD1_xgb{sfx}", f"SD2_lr{sfx}", gate]
    s, kind, w = fit_blend(y, [O(n) for n in final])
    print("final blend", dict(zip(final, w.round(3))), kind, round(s, 5), flush=True)
    kaggle_submit(make_submission(blend([T(n) for n in final], w, kind), f"SEQ_final{sfx}"),
                  f"SEQ final {kind} blend {dict(zip(final, w.round(3)))} CV {s:.5f}")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "B-gpu":
        stage_b("gpu")
    elif step == "B-cpu":
        stage_b("cpu")
    elif step == "C":
        stage_c(sys.argv[2] if len(sys.argv) > 2 else "v1")
    elif step == "D":
        stage_d(sys.argv[2] if len(sys.argv) > 2 else "v1")
