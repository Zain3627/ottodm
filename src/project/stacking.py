"""Stacking toolkit: level-2 inputs, a gated mixture-of-experts MLP, level-3 blending.

Level 1  = the single models (their out-of-fold (OOF) and test probabilities).
Level 2  = models trained on level-1 probabilities (+ optional context features).
Level 3  = a weighted blend of level-2 outputs.

All level-2 models use the same 5 folds as level 1 (common.folds), so their own
OOF scores are honest estimates.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from project.common import (ART_DIR, N_CLASSES, SEED, clip_norm, feature_view, ll, load_data,
                            t_log, t_standard)


# --------------------------------------------------------------------------
# Level-2 inputs
# --------------------------------------------------------------------------
def l1_probs(names):
    """(oof, test) arrays of shape (n, M, 9) for M level-1 runs."""
    oof = np.stack([np.load(ART_DIR / f"{n}_oof.npy") for n in names], 1)
    te = np.stack([np.load(ART_DIR / f"{n}_test.npy") for n in names], 1)
    return clip_norm_3d(oof), clip_norm_3d(te)


def clip_norm_3d(P, eps=1e-6):
    P = np.clip(P.astype(np.float32), eps, 1)
    return P / P.sum(-1, keepdims=True)


def context(kinds):
    """Extra (non-probability) features for level 2.
    'tsne' = 16 t-SNE coords, 'knn' = 27 distance-to-class features (log),
    'log' = 93 log counts, 'stats' = row sum / #non-zero (log)."""
    _, _, X, y, Xt, _ = load_data()
    parts, parts_t = [], []
    for k in kinds:
        if k == "tsne":
            from project.features import tsne_maps
            a, b = tsne_maps(compute=False)
        elif k == "knn":
            d = np.load(ART_DIR / "knn_dist_feats.npz")
            a, b = np.log1p(d["tr"]), np.log1p(d["te"])
        elif k == "kmeans":      # log distances to k-means centres (k = 9 and 27) on log features
            d = np.load(ART_DIR / "kmeans_feats.npz")
            a, b = d["tr"], d["te"]
        elif k in ("knn_tfidf", "knn_tsne"):
            d = np.load(ART_DIR / f"knn_dist_{k.split('_')[1]}.npz")
            a, b = np.log1p(d["tr"]), np.log1p(d["te"])
        elif k == "log":
            a, b = t_log(X, Xt)
        elif k == "stats":
            a = np.c_[np.log1p(X.sum(1)), (X > 0).sum(1)]
            b = np.c_[np.log1p(Xt.sum(1)), (Xt > 0).sum(1)]
        else:
            raise ValueError(k)
        parts.append(a), parts_t.append(b)
    if not parts:
        return np.zeros((len(y), 0), np.float32), np.zeros((len(Xt), 0), np.float32)
    return np.hstack(parts).astype(np.float32), np.hstack(parts_t).astype(np.float32)


def l2_matrix(names, ctx_kinds=(), prob="raw", standardize=False):
    """Flat level-2 design matrix: [probabilities (M*9) | context]."""
    P, Pt = l1_probs(names)
    if prob == "log":
        P, Pt = np.log(P), np.log(Pt)
    A = np.hstack([P.reshape(len(P), -1), context(ctx_kinds)[0]])
    At = np.hstack([Pt.reshape(len(Pt), -1), context(ctx_kinds)[1]])
    if standardize:
        A, At = t_standard(A, At)
    return np.ascontiguousarray(A, np.float32), np.ascontiguousarray(At, np.float32)


# --------------------------------------------------------------------------
# Gated mixture-of-experts MLP
# --------------------------------------------------------------------------
def gated_model(n_ctx, n_exp, hidden=(256,), dropout=0.2, per_class=False, residual=False,
                gate_sees_probs=True, epochs=30, lr=1e-3, weight_decay=1e-4, batch_size=512,
                n_bags=3):
    """Input X = [context (n_ctx, standardised) | log-probs of n_exp experts (n_exp*9)].

    A small MLP (the *gate*) reads the context (and, optionally, the experts'
    log-probabilities) and outputs a weight for every expert (softmax over
    experts; one weight per expert, or per expert *and class* if per_class).
    Prediction = sum_m w_m(x) * P_m(x)  (a convex mixture of the experts).
    residual=True adds a small learned correction to the mixture's logits.
    Trained with log loss; n_bags nets with different seeds are averaged.
    """
    import torch
    from torch import nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_out = n_exp * (N_CLASSES if per_class else 1)

    class Gate(nn.Module):
        def __init__(self, n_in):
            super().__init__()
            layers, d = [], n_in
            for h in hidden:
                layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.PReLU(), nn.Dropout(dropout)]
                d = h
            self.body = nn.Sequential(*layers)
            self.w = nn.Linear(d, n_out)
            nn.init.zeros_(self.w.weight), nn.init.zeros_(self.w.bias)   # start = plain average
            if residual:
                self.r = nn.Linear(d, N_CLASSES)
                nn.init.zeros_(self.r.weight), nn.init.zeros_(self.r.bias)

        def forward(self, ctx, logp):                      # logp: (b, n_exp, 9)
            z = torch.cat([ctx, logp.flatten(1)], 1) if gate_sees_probs else ctx
            h = self.body(z)
            g = self.w(h)
            if per_class:
                w = torch.softmax(g.view(-1, n_exp, N_CLASSES), 1)          # over experts, per class
                p = (w * logp.exp()).sum(1)
                p = p / p.sum(1, keepdim=True)
            else:
                w = torch.softmax(g, 1).unsqueeze(-1)                       # (b, n_exp, 1)
                p = (w * logp.exp()).sum(1)
            logit = torch.log(p.clamp_min(1e-7))
            if residual:
                logit = logit + self.r(h)
            return logit, w

    def split(X):
        ctx = X[:, :n_ctx]
        logp = X[:, n_ctx:].reshape(len(X), n_exp, N_CLASSES)
        return ctx, logp

    @torch.no_grad()
    def predict(net, X):
        net.eval()
        out = []
        for i in range(0, len(X), 8192):
            c, lp = split(X[i:i + 8192])
            out.append(torch.softmax(net(c, lp)[0], 1).cpu().numpy())
        return np.vstack(out)

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)
        Xtr_t, Xva_t, Xte_t = T(Xtr), T(Xva), T(Xte)
        ytr_t = torch.from_numpy(ytr.astype(np.int64)).to(dev)
        n_in = n_ctx + (n_exp * N_CLASSES if gate_sees_probs else 0)
        steps = int(np.ceil(len(ytr) / batch_size))
        p_va, p_te, curve = 0, 0, None
        for b in range(n_bags):
            torch.manual_seed(SEED + 7 * b)
            net = Gate(n_in).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps)
            loss_fn = nn.CrossEntropyLoss()
            trc, vac = [], []
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(ytr_t), device=dev)
                tot = 0.0
                for i in range(steps):
                    idx = perm[i * batch_size:(i + 1) * batch_size]
                    c, lp = split(Xtr_t[idx])
                    opt.zero_grad()
                    loss = loss_fn(net(c, lp)[0], ytr_t[idx])
                    loss.backward()
                    opt.step(), sched.step()
                    tot += loss.item() * len(idx)
                if b == 0:
                    trc.append(tot / len(ytr)), vac.append(ll(yva, predict(net, Xva_t)))
            if b == 0:
                curve = dict(xlabel="epoch", x=list(range(1, epochs + 1)), train=trc, valid=vac)
            p_va = p_va + predict(net, Xva_t) / n_bags
            p_te = p_te + predict(net, Xte_t) / n_bags
        return p_va, p_te, curve

    return fit_predict


def gated_matrix(names, ctx_kinds=("tsne", "log")):
    """Design matrix for gated_model: [standardised context | log-probs]."""
    P, Pt = l1_probs(names)
    C, Ct = context(ctx_kinds)
    if C.shape[1]:
        C, Ct = t_standard(C, Ct)
    A = np.hstack([C, np.log(P).reshape(len(P), -1)])
    At = np.hstack([Ct, np.log(Pt).reshape(len(Pt), -1)])
    return np.ascontiguousarray(A, np.float32), np.ascontiguousarray(At, np.float32), C.shape[1]


# --------------------------------------------------------------------------
# Level 3: weighted blend
# --------------------------------------------------------------------------
def blend(ps, w, kind="arith"):
    w = np.abs(w) / np.abs(w).sum()
    if kind == "arith":
        return sum(wi * p for wi, p in zip(w, ps))
    lp = sum(wi * np.log(np.clip(p, 1e-15, 1)) for wi, p in zip(w, ps))
    e = np.exp(lp - lp.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_blend(y, ps, kinds=("arith", "geom")):
    """Weights minimising OOF log loss. Returns (score, kind, weights)."""
    best = None
    for kind in kinds:
        r = minimize(lambda w: ll(y, blend(ps, w, kind)), x0=np.ones(len(ps)) / len(ps), method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-5, fatol=1e-7))
        w = np.abs(r.x) / np.abs(r.x).sum()
        if best is None or r.fun < best[0]:
            best = (r.fun, kind, w)
    return best
