"""t-SNE feature maps: several 2-D embeddings of ALL products (train + test).

t-SNE is unsupervised (it never sees a label), so embedding train and test
together leaks nothing. Different input views and perplexities give maps that
capture neighbourhoods at different scales; each map adds 2 features.
"""

from __future__ import annotations

import time

import numpy as np

from project.common import ART_DIR, SEED, load_data, t_anscombe, t_log, t_standard, t_tfidf

# (name, input view, perplexity, exaggeration)
TSNE_SPECS = [
    ("log_p5", "log", 5, None),
    ("log_p15", "log", 15, None),
    ("log_p30", "log", 30, None),
    ("log_p100", "log", 100, None),
    ("tfidf_p15", "tfidf", 15, None),
    ("tfidf_p50", "tfidf", 50, None),
    ("ansc_p30", "anscombe", 30, None),
    ("ansc_p30_ex2", "anscombe", 30, 2),   # exaggeration 2 -> more global layout
]
MAPS_PATH = ART_DIR / "tsne_maps.npy"


def _view(kind, X, Xt):
    if kind == "log":
        return t_log(X, Xt)
    if kind == "tfidf":
        return t_tfidf(X, Xt)
    return t_standard(*t_anscombe(X, Xt))


def tsne_maps(n_jobs=8, verbose=True, compute=True):
    """Return (T_train, T_test): arrays with 2 columns per map (16 in total). Cached.

    compute=False: never run t-SNE here; wait until another process has
    written the cache (used by model training processes)."""
    _, _, X, y, Xt, _ = load_data()
    if not compute:
        while not MAPS_PATH.exists():
            if verbose:
                print("waiting for t-SNE maps ...", flush=True)
            time.sleep(30)
    if MAPS_PATH.exists():
        T = np.load(MAPS_PATH)
    else:
        from openTSNE import TSNE

        cols = []
        for name, kind, perp, ex in TSNE_SPECS:
            part = ART_DIR / f"tsne_{name}.npy"
            if part.exists():
                cols.append(np.load(part))
                continue
            t0 = time.time()
            A, At = _view(kind, X, Xt)
            emb = TSNE(n_components=2, perplexity=perp, exaggeration=ex, n_jobs=n_jobs,
                       random_state=SEED).fit(np.vstack([A, At]).astype(np.float64))
            emb = np.asarray(emb, dtype=np.float32)
            np.save(part, emb)
            cols.append(emb)
            if verbose:
                print(f"t-SNE map {name}: {(time.time() - t0) / 60:.1f} min", flush=True)
        T = np.hstack(cols)
        np.save(MAPS_PATH, T)
    return T[: len(y)], T[len(y):]


def tsne_names():
    return [f"tsne_{n}_{a}" for n, *_ in TSNE_SPECS for a in ("x", "y")]


if __name__ == "__main__":
    Ttr, Tte = tsne_maps()
    print(Ttr.shape, Tte.shape)
