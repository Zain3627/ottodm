"""Level-2/3 stacking jobs that run on Kaggle kernels (GPU) - see scripts/kaggle_jobs.py.

Architecture (user design + lessons from the leaderboard):
  Stage A  KNN layer        : KNN family probabilities + distance-to-class (log/TF-IDF/t-SNE)  [inputs]
  Stage B  experts          : 'honest' experts only (normal CV->Kaggle offset), built on raw + KNN layer
  Stage C  MLP gate         : learns per product how much to trust each expert (context = t-SNE + KNN distances)
  Stage D  final models     : XGBoost (bagged seeds) + LogReg on [experts + gate + KNN family + context]
  Stage E  blend            : weights fitted on out-of-fold predictions

Every model writes OOF + test predictions and a row in results.csv; blends are logged with add_result().
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from project.common import ART_DIR, RESULTS_CSV, ll, load_data, run_cv, sk_model, t_standard, xgb_model
from project.stacking import blend, context, fit_blend, gated_model, l1_probs

CORE = ["X5_xgb_tuned_T", "M5_resmlp_T_bag3"]
KNN_FAMILY = [f"KR{k}_raw" for k in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)] + ["Q5_knn256_T", "Q7_knn64_knnfeat"]
T12_L1 = CORE + ["G5_lgbm_tuned_T", "E6_et_cal_T_knn"] + KNN_FAMILY            # best stack so far (0.38893)
HONEST = ["SB2_xgb_raw_K_T", "SB3_lgbm_raw_K_T", "SB5_mlp_log_K_T", "N6_mlp512x2_ansc_knn3_bag40"]
GATE_EXPERTS = HONEST + CORE
CTX = ("knn", "knn_tfidf", "knn_tsne", "tsne", "stats")
L2 = dict(eta=0.04, max_depth=5, min_child_weight=6, subsample=0.8, colsample_bytree=0.35, gamma=0.5, reg_lambda=3)
FAM = "Stack-K"

ALL_L1 = sorted(set(T12_L1 + HONEST + GATE_EXPERTS))


def design(names, ctx=CTX, log=False):
    P, Pt = l1_probs(names)
    if log:
        P, Pt = np.log(P), np.log(Pt)
    C, Ct = context(ctx)
    A = np.hstack([P.reshape(len(P), -1), C]).astype(np.float32)
    At = np.hstack([Pt.reshape(len(Pt), -1), Ct]).astype(np.float32)
    return A, At


def bagged_xgb(params=L2, seeds=(42, 1, 2, 3, 4)):
    fs = [xgb_model(dict(params, seed=s)) for s in seeds]

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        o = [f(Xtr, ytr, Xva, yva, Xte) for f in fs]
        return sum(a[0] for a in o) / len(o), sum(a[1] for a in o) / len(o), o[0][2]

    return fit_predict


def add_result(name, oof, te, note, y):
    np.save(ART_DIR / f"{name}_oof.npy", oof.astype(np.float32))
    np.save(ART_DIR / f"{name}_test.npy", te.astype(np.float32))
    row = pd.DataFrame([dict(name=name, family=FAM, cv_logloss=round(ll(y, oof), 5), minutes=0, note=note)])
    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        row = pd.concat([old[old.name != name], row], ignore_index=True)
    row.to_csv(RESULTS_CSV, index=False)
    print(f"{name}: CV log loss = {ll(y, oof):.5f}  ({note})", flush=True)


def gate(name, experts, y, **kw):
    P, Pt = l1_probs(experts)
    C, Ct = t_standard(*context(CTX))
    A = np.hstack([C, np.log(P).reshape(len(P), -1)]).astype(np.float32)
    At = np.hstack([Ct, np.log(Pt).reshape(len(Pt), -1)]).astype(np.float32)
    return run_cv(name, gated_model(C.shape[1], len(experts), hidden=(128,), dropout=0.3, epochs=25, n_bags=5, **kw),
                  A, y, At, family=FAM, note=f"Stage C gate over {len(experts)} honest experts {kw}")


def final_models(prefix, l1, y, seeds=(42, 1, 2, 3, 4)):
    from sklearn.linear_model import LogisticRegression
    A, At = design(l1)
    run_cv(f"{prefix}_xgb", bagged_xgb(seeds=seeds), A, y, At, family=FAM,
           note=f"L2 XGB x{len(seeds)} seeds on {len(l1)} inputs + ctx")
    Al, Alt = t_standard(*design(l1, log=True))
    run_cv(f"{prefix}_lr", sk_model(lambda: LogisticRegression(C=0.02, max_iter=3000)), Al, y, Alt, family=FAM,
           note=f"L2 LogReg on {len(l1)} inputs + ctx")
    O = lambda n: np.load(ART_DIR / f"{n}_oof.npy")
    T = lambda n: np.load(ART_DIR / f"{n}_test.npy")
    parts = [f"{prefix}_xgb", f"{prefix}_lr"]
    s, kind, w = fit_blend(y, [O(n) for n in parts], kinds=("arith",))
    add_result(f"{prefix}_blend", blend([O(n) for n in parts], w, kind), blend([T(n) for n in parts], w, kind),
               f"blend {dict(zip(parts, w.round(3)))}", y)


def job_seq():
    """User's sequential design: honest experts -> MLP gate -> XGB/LogReg on [experts + gate + KNN layer]."""
    _, _, X, y, Xt, _ = load_data()
    gate("K_gate", GATE_EXPERTS, y)
    gate("K_gate_resid", GATE_EXPERTS, y, residual=True)
    final_models("K_seq", T12_L1 + HONEST + ["K_gate_resid"], y)
    final_models("K_seq_min", CORE + ["SB5_mlp_log_K_T", "N6_mlp512x2_ansc_knn3_bag40", "K_gate_resid"] + KNN_FAMILY, y)


def job_stk():
    """Comparison: the T12 stack enriched with the honest experts (no gate), more seeds; and a minimal version."""
    _, _, X, y, Xt, _ = load_data()
    final_models("K_stk", T12_L1 + HONEST, y)
    A, At = design(T12_L1 + HONEST)
    run_cv("K_stk_xgb10", bagged_xgb(seeds=tuple(range(10))), A, y, At, family=FAM,
           note="L2 XGB x10 seeds on T12 + honest experts + ctx")
    final_models("K_min", CORE + ["N6_mlp512x2_ansc_knn3_bag40", "SB5_mlp_log_K_T"] + KNN_FAMILY, y)


JOBS = {"seq": job_seq, "stk": job_stk}


# ---------------------------------------------------------------------------------------------
# Architecture A: slim gate-into-stack (5 experts + 2 KNNs + MLP gate -> XGB + LogReg -> blend)
# ---------------------------------------------------------------------------------------------
SLIM_EXPERTS = ["X5_xgb_tuned_T", "G5_lgbm_tuned_T", "SB2_xgb_raw_K_T", "N6_mlp512x2_ansc_knn3_bag40", "SB5_mlp_log_K_T"]
SLIM_KNN = ["Q5_knn256_T", "Q7_knn64_knnfeat"]


def job_slimA():
    """A1 (with plain gate) and A2 (no gate)."""
    _, _, X, y, Xt, _ = load_data()
    gate("A_gate", SLIM_EXPERTS, y)
    final_models("A1", SLIM_EXPERTS + SLIM_KNN + ["A_gate"], y)
    final_models("A2", SLIM_EXPERTS + SLIM_KNN, y)


def job_slimB():
    """A3 (gate with learned residual correction)."""
    _, _, X, y, Xt, _ = load_data()
    gate("A_gate_resid", SLIM_EXPERTS, y, residual=True)
    final_models("A3", SLIM_EXPERTS + SLIM_KNN + ["A_gate_resid"], y)


def job_slimC():
    """A4: slim experts + KNNs + BOTH gates (plain and residual) as level-2 inputs."""
    _, _, X, y, Xt, _ = load_data()
    gate("A_gate", SLIM_EXPERTS, y)
    gate("A_gate_resid", SLIM_EXPERTS, y, residual=True)
    final_models("A4", SLIM_EXPERTS + SLIM_KNN + ["A_gate", "A_gate_resid"], y)


def job_slimD():
    """A5: six experts (slim five + M5 residual MLP) -> plain gate -> XGB + LogReg."""
    _, _, X, y, Xt, _ = load_data()
    experts = SLIM_EXPERTS + ["M5_resmlp_T_bag3"]
    gate("A5_gate", experts, y)
    final_models("A5", experts + SLIM_KNN + ["A5_gate"], y)


JOBS.update(slimA=job_slimA, slimB=job_slimB, slimC=job_slimC, slimD=job_slimD, slimE=job_slimD)  # slimE = A5 on CPU


# ---------------------------------------------------------------------------------------------
# Very simple design: KNN layer -> MANAGER (MLP gate reading only KNN info) -> 3 best single
# models -> ONE final XGBoost.
# ---------------------------------------------------------------------------------------------
MGR_KNN = ["Q5_knn256_T", "Q7_knn64_knnfeat"]


def manager(name, experts, y):
    """MLP manager: context = KNN distances (3 spaces) + 2 best KNN probabilities + t-SNE + row stats.
    It routes on the KNN information only (gate_sees_probs=False)."""
    P, Pt = l1_probs(experts)
    K, Kt = l1_probs(MGR_KNN)
    C, Ct = context(CTX)
    C, Ct = t_standard(np.hstack([C, K.reshape(len(K), -1)]), np.hstack([Ct, Kt.reshape(len(Kt), -1)]))
    A = np.hstack([C, np.log(P).reshape(len(P), -1)]).astype(np.float32)
    At = np.hstack([Ct, np.log(Pt).reshape(len(Pt), -1)]).astype(np.float32)
    return run_cv(name, gated_model(C.shape[1], len(experts), hidden=(128,), dropout=0.3, epochs=25, n_bags=5,
                                    gate_sees_probs=False),
                  A, y, At, family=FAM, note=f"manager (KNN-informed router) over {experts}")


def simple_final(tag, experts, y):
    manager(f"{tag}_manager", experts, y)
    A, At = design(experts + [f"{tag}_manager"] + MGR_KNN)
    run_cv(f"{tag}_final", bagged_xgb(), A, y, At, family=FAM,
           note=f"final XGB x5 on {experts} + manager + KNN layer")


def job_mgr1():
    _, _, X, y, Xt, _ = load_data()
    simple_final("B1", ["X5_xgb_tuned_T", "G5_lgbm_tuned_T", "N6_mlp512x2_ansc_knn3_bag40"], y)


def job_mgr2():
    _, _, X, y, Xt, _ = load_data()
    simple_final("B2", ["X5_xgb_tuned_T", "N6_mlp512x2_ansc_knn3_bag40", "M5_resmlp_T_bag3"], y)


JOBS.update(mgr1=job_mgr1, mgr2=job_mgr2)
