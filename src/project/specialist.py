"""Specialist models for the hardest region of the problem.

Error analysis of the stack showed that classes 2, 3 and 4 (indices 1, 2, 3)
cause ~45% of the total log loss and that 2<->3 confusions alone cause ~25%.
A specialist is trained ONLY on products of those classes, so all its capacity
goes into separating them. It outputs P(class | product is in the cluster),
for every product (also those outside the cluster - the stacker decides how
much to trust it).

hierarchical(P, S):  P(c) = P_general(cluster) * P_specialist(c | cluster)  for c in cluster.
"""

from __future__ import annotations

import numpy as np

from project.common import ART_DIR, N_CLASSES, folds, ll, load_data

CLUSTER = (1, 2, 3)          # Class_2, Class_3, Class_4
PAIR = (1, 2)                # Class_2 vs Class_3


def specialist(base_fit_predict, classes=CLUSTER):
    """Wrap a fit_predict so it is trained only on rows of `classes`, with the
    labels remapped to 0..k-1 (the base model must be built for k classes, e.g.
    xgb_model(dict(num_class=k)); an MLP with 9 outputs also works - its unused
    outputs are simply ignored). Returns 9-column probabilities with only the
    cluster's columns non-zero."""
    cls = np.array(classes)
    k = len(cls)

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        m = np.isin(ytr, cls)
        mv = np.isin(yva, cls)
        remap = lambda v: np.searchsorted(cls, v)
        yva_r = np.where(mv, remap(np.where(mv, yva, cls[0])), 0)
        p_va, p_te, curve = base_fit_predict(Xtr[m], remap(ytr[m]), Xva, yva_r, Xte)
        out = []
        for p in (p_va, p_te):
            q = np.zeros((len(p), N_CLASSES), np.float32)
            q[:, cls] = np.clip(p[:, :k], 1e-12, None)
            q /= q.sum(1, keepdims=True)
            out.append(q)
        return out[0], out[1], curve

    return fit_predict


def run_specialist(name, base_fit_predict, A, y, At, classes=CLUSTER, note=""):
    """Like run_cv, but scored only on in-cluster rows (log loss over the cluster's classes)."""
    import json
    import time

    import pandas as pd
    from project.common import RESULTS_CSV

    oof_p, te_p = ART_DIR / f"{name}_oof.npy", ART_DIR / f"{name}_test.npy"
    cls = list(classes)
    inc = np.isin(y, cls)
    if oof_p.exists():
        oof = np.load(oof_p)
    else:
        t0 = time.time()
        f = specialist(base_fit_predict, classes)
        oof = np.zeros((len(y), N_CLASSES), np.float32)
        te = np.zeros((len(At), N_CLASSES), np.float32)
        curves = []
        for k, (tr, va) in enumerate(folds(y)):
            pv, pt, c = f(A[tr], y[tr], A[va], y[va], At)
            oof[va], te = pv, te + pt / 5
            curves.append(c)
            print(f"  {name} fold {k + 1}/5 in-cluster: {cluster_ll(y[va], pv, cls):.5f}", flush=True)
        np.save(oof_p, oof), np.save(te_p, te)
        json.dump(curves, open(ART_DIR / f"{name}_curves.json", "w"))
        s = cluster_ll(y, oof, cls)
        row = pd.DataFrame([dict(name=name, family="Specialist", cv_logloss=round(s, 5),
                                 minutes=round((time.time() - t0) / 60, 1),
                                 note=f"{note} | score = log loss on classes {[c + 1 for c in cls]} only")])
        old = pd.read_csv(RESULTS_CSV)
        pd.concat([old[old.name != name], row], ignore_index=True).to_csv(RESULTS_CSV, index=False)
    print(f"{name}: in-cluster log loss = {cluster_ll(y, oof, cls):.5f}", flush=True)
    return oof


def cluster_ll(y, p, cls=CLUSTER):
    m = np.isin(y, cls)
    q = np.clip(p[m][:, cls], 1e-15, 1)
    q /= q.sum(1, keepdims=True)
    yy = np.searchsorted(cls, y[m])
    return float(-np.log(q[np.arange(m.sum()), yy]).mean())


def hierarchical(P, S, cls=CLUSTER, alpha=1.0):
    """Replace the within-cluster split of a general model P by the specialist S.
    alpha in [0, 1] mixes (geometrically) general and specialist within-cluster splits."""
    cls = list(cls)
    Q = P.copy()
    mass = P[:, cls].sum(1, keepdims=True)
    g = np.clip(P[:, cls] / np.clip(mass, 1e-12, None), 1e-12, 1)
    s = np.clip(S[:, cls], 1e-12, 1)
    mix = g ** (1 - alpha) * s ** alpha
    mix /= mix.sum(1, keepdims=True)
    Q[:, cls] = mass * mix
    return Q
