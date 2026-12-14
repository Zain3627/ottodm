"""Shared helpers for the Otto Group product-classification notebooks.

  * data loading and feature views (raw, log, Anscombe, TF-IDF, + t-SNE maps)
  * ``run_cv``: 5-fold CV that saves out-of-fold (OOF) + test predictions,
    per-fold TRAINING CURVES, and can submit straight to Kaggle
  * model builders for the five families: KNN, XGBoost, Random Forest,
    LightGBM / CatBoost / ExtraTrees / LogReg (5th-model screen), MLP
  * plotting helpers for training curves

Every ``fit_predict(X_tr, y_tr, X_va, y_va, X_te)`` returns
``(p_va, p_te, curve)``. ``y_va`` is used ONLY to draw the validation curve,
never for fitting or early stopping, so OOF scores stay honest.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import os

# paths can be overridden with environment variables (used when running on Kaggle)
ROOT = Path(os.environ.get("OTTO_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("OTTO_DATA", ROOT / "data" / "original_data"))
ART_DIR = Path(os.environ.get("OTTO_ART", ROOT / "artifacts"))
SUB_DIR = Path(os.environ.get("OTTO_SUB", ROOT / "submissions"))
RESULTS_CSV = ART_DIR / "results.csv"

N_CLASSES = 9
N_FOLDS = 5
SEED = 42
COMPETITION = "otto-group-product-classification-challenge"

ART_DIR.mkdir(exist_ok=True)
SUB_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data():
    """Return (train_df, test_df, X, y, X_test, test_ids); y is 0..8."""
    def _csv(n):
        p = DATA_DIR / n
        return pd.read_csv(p if p.exists() else str(p) + ".zip")

    train = _csv("train.csv")
    test = _csv("test.csv")
    feats = [c for c in train.columns if c.startswith("feat_")]
    X = train[feats].to_numpy(np.float32)
    X_test = test[feats].to_numpy(np.float32)
    y = train["target"].str.replace("Class_", "").astype(int).to_numpy() - 1
    return train, test, X, y, X_test, test["id"].to_numpy()


def folds(y, n_splits=N_FOLDS, seed=SEED):
    """The single fixed stratified split used by every model.

    The fold id of every training row is saved in artifacts/fold_ids.npy the first
    time, so runs on other machines (Kaggle kernels) use exactly the same split."""
    path = ART_DIR / "fold_ids.npy"
    if n_splits == N_FOLDS and seed == SEED and path.exists():
        fid = np.load(path)
        return [(np.where(fid != k)[0], np.where(fid == k)[0]) for k in range(N_FOLDS)]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = list(skf.split(np.zeros(len(y)), y))
    if n_splits == N_FOLDS and seed == SEED:
        fid = np.zeros(len(y), np.int8)
        for k, (_, va) in enumerate(out):
            fid[va] = k
        np.save(path, fid)
    return out


# --------------------------------------------------------------------------
# Feature transforms (unsupervised -> fitted on train+test, no label leakage)
# --------------------------------------------------------------------------
def t_log(X, X_test):
    return np.log1p(X), np.log1p(X_test)


def t_anscombe(X, X_test):
    """Variance-stabilising transform for counts: 2*sqrt(x + 3/8)."""
    return 2 * np.sqrt(X + 3 / 8), 2 * np.sqrt(X_test + 3 / 8)


def t_tfidf(X, X_test):
    """Treat each product as a 'document' and each feature as a 'word count'."""
    tf = TfidfTransformer().fit(np.vstack([X, X_test]))
    return (tf.transform(X).toarray().astype(np.float32),
            tf.transform(X_test).toarray().astype(np.float32))


def t_standard(X, X_test):
    sc = StandardScaler().fit(np.vstack([X, X_test]))
    return sc.transform(X).astype(np.float32), sc.transform(X_test).astype(np.float32)


def feature_view(name, X, X_test):
    """Named feature sets used by the experiments.

    raw, log, log_std, ansc_std, tfidf, raw_tfidf      -- from the 93 counts
    T_std                                              -- the 16 t-SNE features only
    raw_T, raw_tfidf_T, log_std_T, ansc_std_T          -- '+T' = t-SNE features appended

    Combinations: components joined by '+', optionally ending in '|std', e.g.
    'raw+T+knn' or 'log+knn+T|std'. Extra components: 'T' (16 t-SNE coords),
    'knn' (27 log distance-to-class features), 'rownorm' (counts / row total).
    """
    if "+" in name or name.endswith("|std") or name in ("T", "knn", "rownorm"):
        std = name.endswith("|std")
        comps = name.replace("|std", "").split("+")
        As, Ats = [], []
        for c in comps:
            if c == "T":
                from project.features import tsne_maps
                a, b = tsne_maps(compute=False)
            elif c == "knn":
                d = np.load(ART_DIR / "knn_dist_feats.npz")
                a, b = np.log1p(d["tr"]), np.log1p(d["te"])
            elif c == "knn3":      # distance-to-class features in log, TF-IDF and t-SNE space (81)
                ds = [np.load(ART_DIR / f) for f in ("knn_dist_feats.npz", "knn_dist_tfidf.npz", "knn_dist_tsne.npz")]
                a = np.log1p(np.hstack([d["tr"] for d in ds]))
                b = np.log1p(np.hstack([d["te"] for d in ds]))
            elif c == "kprob":     # Stage-A KNN outputs: out-of-fold class probabilities of KNNs on transformed data
                names = ["Q2_knn4_log", "K2_knn32_log", "K4_knn64_tfidf_cos", "Q3_knn16_T", "Q5_knn256_T"]
                a = np.hstack([np.load(ART_DIR / f"{n}_oof.npy") for n in names])
                b = np.hstack([np.load(ART_DIR / f"{n}_test.npy") for n in names])
            elif c == "rownorm":
                a = X / np.maximum(X.sum(1, keepdims=True), 1)
                b = X_test / np.maximum(X_test.sum(1, keepdims=True), 1)
            else:
                a, b = feature_view(c, X, X_test)
            As.append(a), Ats.append(b)
        A, At = np.hstack(As), np.hstack(Ats)
        if std:
            A, At = t_standard(A, At)
        return np.ascontiguousarray(A, np.float32), np.ascontiguousarray(At, np.float32)
    parts = name.split("_T")[0] if name.endswith("_T") else name
    if parts == "raw":
        A, At = X, X_test
    elif parts == "log":
        A, At = t_log(X, X_test)
    elif parts == "log_std":
        A, At = t_standard(*t_log(X, X_test))
    elif parts == "ansc_std":
        A, At = t_standard(*t_anscombe(X, X_test))
    elif parts == "tfidf":
        A, At = t_tfidf(X, X_test)
    elif parts == "raw_tfidf":
        Tf, Tft = t_tfidf(X, X_test)
        A, At = np.hstack([X, Tf]), np.hstack([X_test, Tft])
    elif parts == "T_std":
        from project.features import tsne_maps
        return t_standard(*tsne_maps(compute=False))
    else:
        raise ValueError(name)
    if name.endswith("_T"):
        from project.features import tsne_maps
        T, Tt = tsne_maps(compute=False)
        if "std" in name:                       # scale maps like the other columns
            T, Tt = t_standard(T, Tt)
        A, At = np.hstack([A, T]), np.hstack([At, Tt])
    return np.ascontiguousarray(A, np.float32), np.ascontiguousarray(At, np.float32)


# --------------------------------------------------------------------------
# Cross-validation runner
# --------------------------------------------------------------------------
def clip_norm(p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return p / p.sum(1, keepdims=True)


def ll(y, p):
    return log_loss(y, clip_norm(p), labels=range(p.shape[1]))


def run_cv(name, fit_predict, X, y, X_test, family="", note="", force=False,
           submit=False, verbose=True):
    """5-fold CV with the shared folds. Caches OOF/test predictions + curves in
    ``artifacts/`` and appends the score to ``artifacts/results.csv``.
    With ``submit=True`` the test predictions are uploaded to Kaggle."""
    oof_path, test_path = ART_DIR / f"{name}_oof.npy", ART_DIR / f"{name}_test.npy"
    if oof_path.exists() and test_path.exists() and not force:
        oof, pte = np.load(oof_path), np.load(test_path)
        score = ll(y, oof)
        if verbose:
            print(f"[cached] {name}: CV log loss = {score:.5f}")
        return oof, pte, score

    t0 = time.time()
    oof = np.zeros((len(y), N_CLASSES), np.float32)
    pte = np.zeros((len(X_test), N_CLASSES), np.float32)
    curves = []
    for k, (tr, va) in enumerate(folds(y)):
        p_va, p_te, curve = fit_predict(X[tr], y[tr], X[va], y[va], X_test)
        oof[va] = p_va
        pte += p_te / N_FOLDS
        curves.append(curve)
        if verbose:
            print(f"  {name} fold {k + 1}/{N_FOLDS}: {ll(y[va], p_va):.5f}", flush=True)
    score = ll(y, oof)
    minutes = (time.time() - t0) / 60
    if verbose:
        print(f"{name}: CV log loss = {score:.5f}  ({minutes:.1f} min)", flush=True)
    np.save(oof_path, oof)
    np.save(test_path, pte)
    with open(ART_DIR / f"{name}_curves.json", "w") as f:
        json.dump(curves, f)

    row = pd.DataFrame([dict(name=name, family=family, cv_logloss=round(score, 5),
                             minutes=round(minutes, 1), note=note)])
    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        row = pd.concat([old[old.name != name], row], ignore_index=True)
    row.to_csv(RESULTS_CSV, index=False)
    if submit:
        kaggle_submit(make_submission(pte, name), f"{name} | {note} | CV {score:.5f}")
    return oof, pte, score


def load_preds(names):
    oofs = [np.load(ART_DIR / f"{n}_oof.npy") for n in names]
    tests = [np.load(ART_DIR / f"{n}_test.npy") for n in names]
    return np.hstack(oofs), np.hstack(tests)


def load_curves(name):
    with open(ART_DIR / f"{name}_curves.json") as f:
        return json.load(f)


def results_table(families=None):
    r = pd.read_csv(RESULTS_CSV)
    if families is not None:
        r = r[r.family.isin(families)]
    return r.sort_values("cv_logloss").reset_index(drop=True)


# --------------------------------------------------------------------------
# Curves helper: evaluate log loss at a grid of "sizes" (trees, k, rounds)
# --------------------------------------------------------------------------
def _grid(n_max, n_points=30, start=1):
    g = np.unique(np.linspace(start, n_max, n_points).astype(int))
    return [int(v) for v in g]


# --------------------------------------------------------------------------
# Family: k-nearest neighbours  (curve = validation log loss vs k)
# --------------------------------------------------------------------------
def knn_model(k=32, metric="euclidean", k_curve_max=256):
    """Distance-weighted KNN. One neighbour search up to k_curve_max gives the
    whole 'log loss vs k' validation curve for free."""
    from sklearn.neighbors import NearestNeighbors

    def vote(dist, idx, ytr, kk):
        w = 1.0 / np.maximum(dist[:, :kk], 1e-6)
        P = np.zeros((len(dist), N_CLASSES))
        for c in range(N_CLASSES):
            P[:, c] = (w * (ytr[idx[:, :kk]] == c)).sum(1)
        return P / P.sum(1, keepdims=True)

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        nn = NearestNeighbors(metric=metric, algorithm="brute", n_jobs=4).fit(Xtr)
        kmax = max(k, k_curve_max)
        d_va, i_va = nn.kneighbors(Xva, kmax)
        ks = sorted(set([1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, k]))
        ks = [kk for kk in ks if kk <= kmax]
        curve = dict(xlabel="k (number of neighbours)",
                     x=ks, valid=[ll(yva, vote(d_va, i_va, ytr, kk)) for kk in ks])
        p_va = vote(d_va, i_va, ytr, k)
        p_te = np.vstack([vote(*nn.kneighbors(Xte[i:i + 20000], k), ytr, k)
                          for i in range(0, len(Xte), 20000)])
        return p_va, p_te, curve

    return fit_predict


# --------------------------------------------------------------------------
# Family: XGBoost  (curve = train / valid log loss per boosting round)
# --------------------------------------------------------------------------
def xgb_model(params=None, num_round=5000, early_stop=100):
    """GPU XGBoost. The number of rounds is chosen by early stopping on an
    inner 10% split of the training fold (the LAST eval set); the outer valid
    fold is only *monitored* for the curve."""
    import xgboost as xgb

    base = dict(objective="multi:softprob", num_class=N_CLASSES, eval_metric="mlogloss",
                tree_method="hist", device=os.environ.get("OTTO_XGB_DEVICE", "cuda"), eta=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, seed=SEED, verbosity=0)
    base.update(params or {})

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        rng = np.random.RandomState(SEED)
        idx = rng.permutation(len(ytr))
        cut = int(0.9 * len(idx))
        d_in = xgb.DMatrix(Xtr[idx[:cut]], label=ytr[idx[:cut]])
        d_es = xgb.DMatrix(Xtr[idx[cut:]], label=ytr[idx[cut:]])
        d_va = xgb.DMatrix(Xva, label=yva)
        hist = {}
        bst = xgb.train(base, d_in, num_round,
                        evals=[(d_in, "train"), (d_va, "valid"), (d_es, "es")],  # last = early stopping
                        early_stopping_rounds=early_stop, evals_result=hist, verbose_eval=False)
        curve = dict(xlabel="boosting round", x=list(range(1, len(hist["train"]["mlogloss"]) + 1)),
                     train=hist["train"]["mlogloss"], valid=hist["valid"]["mlogloss"],
                     best=bst.best_iteration + 1)
        # refit on the WHOLE training fold with the round count scaled up for +11% data
        n_full = int((bst.best_iteration + 1) / 0.9)
        bst = xgb.train(base, xgb.DMatrix(Xtr, label=ytr), n_full)
        return bst.predict(xgb.DMatrix(Xva)), bst.predict(xgb.DMatrix(Xte)), curve

    return fit_predict


# --------------------------------------------------------------------------
# Family: Random Forest  (curve = log loss vs number of trees)
# --------------------------------------------------------------------------
def rf_model(n_estimators=300, max_features="sqrt", min_samples_leaf=1, calibrate=False,
             extra=False, n_jobs=4):
    """Random Forest (or ExtraTrees if extra=True), optionally isotonic-calibrated
    (3-fold CalibratedClassifierCV). Kept light: 4 cores."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

    Est = ExtraTreesClassifier if extra else RandomForestClassifier

    def forest():
        return Est(n_estimators=n_estimators, max_features=max_features,
                   min_samples_leaf=min_samples_leaf, n_jobs=n_jobs, random_state=SEED)

    def partial_proba(est, X, n):
        return np.mean([t.predict_proba(X) for t in est.estimators_[:n]], axis=0)

    def calibrated_partial(m, X, n):
        out = 0
        for cc in m.calibrated_classifiers_:
            raw = partial_proba(cc.estimator, X, n)
            P = np.column_stack([cal.predict(raw[:, c]) for c, cal in enumerate(cc.calibrators)])
            P = np.clip(P, 0, None)
            s = P.sum(1, keepdims=True)
            P = np.where(s > 0, P / np.where(s == 0, 1, s), 1 / N_CLASSES)
            out = out + P / len(m.calibrated_classifiers_)
        return out

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        sub = np.random.RandomState(SEED).choice(len(ytr), 5000, replace=False)
        grid = _grid(n_estimators, 20)
        if calibrate:
            m = CalibratedClassifierCV(forest(), method="isotonic", cv=3).fit(Xtr, ytr)
            f = lambda X, n: calibrated_partial(m, X, n)
        else:
            m = forest().fit(Xtr, ytr)
            f = lambda X, n: partial_proba(m, X, n)
        curve = dict(xlabel="number of trees", x=grid,
                     train=[ll(ytr[sub], f(Xtr[sub], n)) for n in grid],
                     valid=[ll(yva, f(Xva, n)) for n in grid])
        return m.predict_proba(Xva), m.predict_proba(Xte), curve

    return fit_predict


# --------------------------------------------------------------------------
# 5th-model candidates
# --------------------------------------------------------------------------
def lgbm_model(params=None, num_round=5000, early_stop=100):
    """LightGBM (CPU). Early stopping on an inner 10% split; the outer valid
    curve is computed afterwards from the saved model at a grid of rounds."""
    import lightgbm as lgb

    base = dict(objective="multiclass", num_class=N_CLASSES, metric="multi_logloss",
                learning_rate=0.05, num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, seed=SEED, num_threads=8, verbose=-1)
    base.update(params or {})

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        idx = np.random.RandomState(SEED).permutation(len(ytr))
        cut = int(0.9 * len(idx))
        d_in = lgb.Dataset(Xtr[idx[:cut]], ytr[idx[:cut]])
        d_es = lgb.Dataset(Xtr[idx[cut:]], ytr[idx[cut:]], reference=d_in)
        rec = {}
        bst = lgb.train(base, d_in, num_round, valid_sets=[d_in, d_es], valid_names=["train", "es"],
                        callbacks=[lgb.early_stopping(early_stop, verbose=False), lgb.record_evaluation(rec)])
        n_best = bst.best_iteration
        grid = _grid(len(rec["train"]["multi_logloss"]), 30)
        curve = dict(xlabel="boosting round", x=list(range(1, len(rec["train"]["multi_logloss"]) + 1)),
                     train=rec["train"]["multi_logloss"],
                     valid_x=grid, valid=[ll(yva, bst.predict(Xva, num_iteration=n)) for n in grid],
                     best=n_best)
        # refit on the WHOLE training fold, rounds scaled up for +11% data (as for XGBoost)
        bst = lgb.train(base, lgb.Dataset(Xtr, ytr), int(n_best / 0.9))
        return bst.predict(Xva), bst.predict(Xte), curve

    return fit_predict


def catboost_model(params=None, iterations=5000, early_stop=100):
    from catboost import CatBoostClassifier

    base = dict(loss_function="MultiClass", learning_rate=0.08, depth=8, task_type="GPU",
                random_seed=SEED, verbose=False)
    base.update(params or {})

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        idx = np.random.RandomState(SEED).permutation(len(ytr))
        cut = int(0.9 * len(idx))
        m = CatBoostClassifier(iterations=iterations, early_stopping_rounds=early_stop, **base)
        m.fit(Xtr[idx[:cut]], ytr[idx[:cut]], eval_set=(Xtr[idx[cut:]], ytr[idx[cut:]]), use_best_model=True)
        ev = m.get_evals_result()
        n = m.tree_count_
        step = max(1, n // 30)
        vx = list(range(step, n + 1, step))
        staged = list(m.staged_predict_proba(Xva, eval_period=step))
        curve = dict(xlabel="boosting round", x=list(range(1, len(ev["learn"]["MultiClass"]) + 1)),
                     train=ev["learn"]["MultiClass"], valid_x=vx[:len(staged)],
                     valid=[ll(yva, p) for p in staged], best=n)
        return m.predict_proba(Xva), m.predict_proba(Xte), curve

    return fit_predict


def sk_model(make, calibrate=None):
    """Any scikit-learn classifier: make() returns a fresh estimator.
    calibrate='isotonic'/'sigmoid' wraps it in 3-fold CalibratedClassifierCV
    (needed for models without good probabilities, e.g. LinearSVC)."""
    from sklearn.calibration import CalibratedClassifierCV

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        m = make()
        if calibrate:
            m = CalibratedClassifierCV(m, method=calibrate, cv=3)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xva), m.predict_proba(Xte), dict(xlabel="-", x=[], valid=[])

    return fit_predict


def logreg_model(C=1.0):
    from sklearn.linear_model import LogisticRegression

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
        return m.predict_proba(Xva), m.predict_proba(Xte), dict(xlabel="-", x=[], valid=[])

    return fit_predict


# --------------------------------------------------------------------------
# Family: multilayer perceptron  (curve = train / valid loss per epoch)
# --------------------------------------------------------------------------
def mlp_model(hidden=(512, 256), dropout=(0.5, 0.3), input_dropout=0.1, batchnorm=True,
              residual_blocks=0, width=1024, block_dropout=0.3, epochs=40, lr=2e-3,
              weight_decay=1e-4, batch_size=256, n_bags=1):
    """Feed-forward net (PReLU, batch-norm, dropout), AdamW + one-cycle LR, fixed
    epochs (no early stopping on the valid fold). If residual_blocks > 0 it is a
    residual MLP: Linear(width) -> N x [BN-PReLU-Drop-Linear-BN-PReLU-Drop-Linear + skip].
    n_bags > 1 averages several nets with different seeds. The curve is recorded
    for the first bag."""
    import torch
    from torch import nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Block(nn.Module):
        def __init__(self, w, p):
            super().__init__()
            self.f = nn.Sequential(nn.BatchNorm1d(w), nn.PReLU(), nn.Dropout(p), nn.Linear(w, w),
                                   nn.BatchNorm1d(w), nn.PReLU(), nn.Dropout(p), nn.Linear(w, w))

        def forward(self, x):
            return x + self.f(x)

    def build(n_in):
        if residual_blocks:
            layers = [nn.Dropout(input_dropout), nn.Linear(n_in, width)]
            layers += [Block(width, block_dropout) for _ in range(residual_blocks)]
            layers += [nn.BatchNorm1d(width), nn.PReLU(), nn.Dropout(block_dropout), nn.Linear(width, N_CLASSES)]
            return nn.Sequential(*layers).to(dev)
        layers, d = [nn.Dropout(input_dropout)], n_in
        for h, dr in zip(hidden, dropout):
            layers += [nn.Linear(d, h)] + ([nn.BatchNorm1d(h)] if batchnorm else []) + [nn.PReLU(), nn.Dropout(dr)]
            d = h
        layers += [nn.Linear(d, N_CLASSES)]
        return nn.Sequential(*layers).to(dev)

    @torch.no_grad()
    def predict(net, X):
        net.eval()
        return np.vstack([torch.softmax(net(X[i:i + 8192]), 1).cpu().numpy() for i in range(0, len(X), 8192)])

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        Xtr_t = torch.from_numpy(np.ascontiguousarray(Xtr, np.float32)).to(dev)
        ytr_t = torch.from_numpy(ytr.astype(np.int64)).to(dev)
        Xva_t = torch.from_numpy(np.ascontiguousarray(Xva, np.float32)).to(dev)
        Xte_t = torch.from_numpy(np.ascontiguousarray(Xte, np.float32)).to(dev)
        steps = int(np.ceil(len(ytr) / batch_size))
        p_va, p_te, curve = 0, 0, None
        for b in range(n_bags):
            torch.manual_seed(SEED + 1000 * b)
            net = build(Xtr.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps)
            loss_fn = nn.CrossEntropyLoss()
            tr_curve, va_curve = [], []
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(ytr_t), device=dev)
                tot = 0.0
                for i in range(steps):
                    idx = perm[i * batch_size:(i + 1) * batch_size]
                    opt.zero_grad()
                    loss = loss_fn(net(Xtr_t[idx]), ytr_t[idx])
                    loss.backward()
                    opt.step()
                    sched.step()
                    tot += loss.item() * len(idx)
                if b == 0:
                    tr_curve.append(tot / len(ytr))
                    va_curve.append(ll(yva, predict(net, Xva_t)))
            if b == 0:
                curve = dict(xlabel="epoch", x=list(range(1, epochs + 1)), train=tr_curve, valid=va_curve,
                             n_params=int(sum(p.numel() for p in net.parameters())))
            p_va = p_va + predict(net, Xva_t) / n_bags
            p_te = p_te + predict(net, Xte_t) / n_bags
            del net, opt
            torch.cuda.empty_cache()
        return p_va, p_te, curve

    return fit_predict


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_curves(names, title="", ncols=3, ylim=None):
    """Mean training (dashed) and validation (solid) curve over the 5 folds,
    with a band of +- 1 std, one panel per run."""
    import matplotlib.pyplot as plt

    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), squeeze=False)
    for ax, n in zip(axes.ravel(), names):
        cs = load_curves(n)
        c0 = cs[0]
        for key, style, col in [("train", "--", "tab:blue"), ("valid", "-", "tab:red")]:
            if key not in c0 or not c0[key]:
                continue
            xkey = "valid_x" if key == "valid" and "valid_x" in c0 else "x"
            # folds stop at different rounds: pad with NaN and average the folds still running
            longest = max(cs, key=lambda c: len(c[key]))
            L = len(longest[key])
            M = np.full((len(cs), L), np.nan)
            for i, c in enumerate(cs):
                M[i, :len(c[key])] = c[key]
            x = np.array(longest[xkey][:L])
            mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
            ax.plot(x, mu, style, color=col, label=key)
            ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.15)
        if "best" in c0:
            ax.axvline(np.mean([c["best"] for c in cs]), color="gray", ls=":", label="chosen size")
        ax.set_title(n, fontsize=9)
        ax.set_xlabel(c0["xlabel"], fontsize=8)
        ax.set_ylabel("log loss", fontsize=8)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------
# Submission
# --------------------------------------------------------------------------
def make_submission(pred, name, ids=None):
    """Write submissions/<name>.csv in the Kaggle format (id, Class_1..Class_9)."""
    if ids is None:
        ids = pd.read_csv(DATA_DIR / "sampleSubmission.csv", usecols=["id"])["id"].to_numpy()
    pred = clip_norm(np.asarray(pred, np.float64))
    sub = pd.DataFrame(pred, columns=[f"Class_{i}" for i in range(1, N_CLASSES + 1)])
    sub.insert(0, "id", ids)
    path = SUB_DIR / f"{name}.csv"
    sub.to_csv(path, index=False, float_format="%.6f")
    assert sub.shape == (144368, 10)
    return path


def _kaggle_bin():
    cand = Path(sys.executable).parent / "kaggle"
    return str(cand) if cand.exists() else shutil.which("kaggle")


PENDING = SUB_DIR / "pending_submissions.tsv"


def kaggle_submit(path, message):
    """Submit to Kaggle. If it fails (e.g. the daily limit is reached), queue it in
    submissions/pending_submissions.tsv; submit_pending() uploads the queue later."""
    out = subprocess.run([_kaggle_bin(), "competitions", "submit", "-c", COMPETITION,
                          "-f", str(path), "-m", message[:500]], capture_output=True, text=True)
    text = (out.stdout + out.stderr).strip()
    print("kaggle:", text.splitlines()[-1:], flush=True)
    if out.returncode != 0 or "error" in text.lower():
        with open(PENDING, "a") as f:
            f.write(f"{path}\t{message[:500]}\n")
        print("  -> queued in", PENDING.name, flush=True)


def submit_pending():
    """Upload queued submissions (after the daily limit has reset)."""
    if not PENDING.exists():
        return
    rows = [l.rstrip("\n").split("\t", 1) for l in PENDING.read_text().splitlines() if l.strip()]
    PENDING.unlink()
    for path, msg in rows:
        kaggle_submit(path, msg)


def kaggle_scores():
    """DataFrame of all our Kaggle submissions: name, public, private (latest per file)."""
    out = subprocess.run([_kaggle_bin(), "competitions", "submissions", "-c", COMPETITION, "--csv"],
                         capture_output=True, text=True).stdout
    df = pd.read_csv(StringIO(out[out.find("fileName"):]))
    df["name"] = df["fileName"].str.replace(".csv", "", regex=False)
    df = df.drop_duplicates("name", keep="first")
    return df[["name", "publicScore", "privateScore"]].rename(
        columns={"publicScore": "kaggle_public", "privateScore": "kaggle_private"})
