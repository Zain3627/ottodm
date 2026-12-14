"""KNN block for the simple stack (following the 1st-place solution):

1. Multi-scale KNN: KNN class probabilities for k = 2, 4, ..., 1024 on the raw
   counts, all computed from ONE neighbour search per fold (cheap).
   -> models KR2 ... KR1024 (OOF + test, same 5 folds).
2. Distance-to-class features in two more spaces (TF-IDF, t-SNE), like the
   existing log-space ones: distance to the 1st, mean of 2 and mean of 4
   nearest neighbours of each class (leave-one-out for training rows).
   -> artifacts/knn_dist_tfidf.npz, artifacts/knn_dist_tsne.npz
"""
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from project.common import ART_DIR, RESULTS_CSV, N_CLASSES, feature_view, folds, ll, load_data

KS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
_, _, X, y, Xt, _ = load_data()


def vote(dist, idx, ytr, k):
    w = 1.0 / np.maximum(dist[:, :k], 1e-6)
    P = np.zeros((len(dist), N_CLASSES), np.float32)
    lab = ytr[idx[:, :k]]
    for c in range(N_CLASSES):
        P[:, c] = (w * (lab == c)).sum(1)
    return P / P.sum(1, keepdims=True)


def multiscale_knn(A, At, tag):
    if all((ART_DIR / f"KR{k}_{tag}_oof.npy").exists() for k in KS):
        print("cached", tag); return
    t0 = time.time()
    oof = {k: np.zeros((len(y), N_CLASSES), np.float32) for k in KS}
    te = {k: np.zeros((len(At), N_CLASSES), np.float32) for k in KS}
    for f, (tr, va) in enumerate(folds(y)):
        nn = NearestNeighbors(n_neighbors=max(KS), algorithm="brute", n_jobs=6).fit(A[tr])
        d, i = nn.kneighbors(A[va])
        for k in KS:
            oof[k][va] = vote(d, i, y[tr], k)
        for s in range(0, len(At), 8000):                      # chunks keep memory low
            d, i = nn.kneighbors(At[s:s + 8000])
            for k in KS:
                te[k][s:s + 8000] += vote(d, i, y[tr], k) / 5
        print(f"  {tag} fold {f + 1}/5", flush=True)
    rows = []
    for k in KS:
        n = f"KR{k}_{tag}"
        np.save(ART_DIR / f"{n}_oof.npy", oof[k]), np.save(ART_DIR / f"{n}_test.npy", te[k])
        rows.append(dict(name=n, family="KNN-block", cv_logloss=round(ll(y, oof[k]), 5),
                         minutes=round((time.time() - t0) / 60 / len(KS), 1), note=f"KNN k={k} on {tag}"))
        print(rows[-1], flush=True)
    old = pd.read_csv(RESULTS_CSV)
    new = pd.DataFrame(rows)
    pd.concat([old[~old.name.isin(new.name)], new], ignore_index=True).to_csv(RESULTS_CSV, index=False)


def dist_features(A, At, tag):
    path = ART_DIR / f"knn_dist_{tag}.npz"
    if path.exists():
        print("cached", path.name); return
    D, Dt = np.zeros((len(y), 27), np.float32), np.zeros((len(At), 27), np.float32)
    for c in range(N_CLASSES):
        nn = NearestNeighbors(n_neighbors=5, algorithm="brute", n_jobs=6).fit(A[y == c])
        d, _ = nn.kneighbors(A)
        own = y == c
        d[own] = np.c_[d[own, 1:], d[own, -1:]]               # leave-one-out
        dt = np.vstack([nn.kneighbors(At[s:s + 20000], 4)[0] for s in range(0, len(At), 20000)])
        for dd, out in [(d[:, :4], D), (dt, Dt)]:
            out[:, 3 * c], out[:, 3 * c + 1], out[:, 3 * c + 2] = dd[:, 0], dd[:, :2].mean(1), dd[:, :4].mean(1)
    np.savez(path, tr=D, te=Dt)
    print("saved", path.name, "closest-class accuracy:", round((D[:, 0::3].argmin(1) == y).mean(), 4), flush=True)


if __name__ == "__main__":
    dist_features(*feature_view("tfidf", X, Xt), "tfidf")
    dist_features(*feature_view("T", X, Xt), "tsne")
    multiscale_knn(X.astype(np.float32), Xt.astype(np.float32), "raw")
    print("KNN BLOCK DONE")
