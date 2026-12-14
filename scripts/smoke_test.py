"""Smoke test: every model builder runs on a small subset and returns curves."""
import numpy as np
from project.common import *
_, _, X, y, Xt, _ = load_data()
r = np.random.RandomState(0); i = r.permutation(len(y)); tr, va = i[:6000], i[6000:8000]
Xl, Xtl = feature_view("log_std", X, Xt)
tests = {
  "knn": (knn_model(k=16), Xl),
  "xgb": (xgb_model(dict(eta=0.3), num_round=50, early_stop=10), X),
  "rf": (rf_model(50), X),
  "rf_cal": (rf_model(50, calibrate=True), X),
  "lgbm": (lgbm_model(dict(learning_rate=0.3), num_round=50, early_stop=10), X),
  "cat": (catboost_model(dict(learning_rate=0.3), iterations=50, early_stop=10), X),
  "mlp": (mlp_model(epochs=3), Xl),
  "mlp_res": (mlp_model(residual_blocks=2, width=256, epochs=3), Xl),
}
for n, (f, A) in tests.items():
    p_va, p_te, c = f(A[tr], y[tr], A[va], y[va], A[:500] if A is not X else Xt[:500])
    print(f"{n:8s} ll={ll(y[va], p_va):.4f} te={p_te.shape} curve_keys={sorted(c)} n={len(c['valid'])}", flush=True)
