"""Level-1 models that also see the KNN-distance features (3 spaces), as in the 1st-place solution."""
import sys, matplotlib; matplotlib.use("Agg")
from project.common import load_data, feature_view, run_cv, xgb_model, mlp_model
_, _, X, y, Xt, _ = load_data()
XGB_T = dict(eta=0.05, max_depth=9, min_child_weight=4, subsample=0.85, colsample_bytree=0.45, colsample_bylevel=0.8, gamma=0.5, reg_lambda=2)
jobs = {
 "Z1": ("Z1_xgb_raw_T_knn3", "raw+T+knn3", lambda: xgb_model(XGB_T), "XGB tuned on raw + tSNE + knn-dist (3 spaces)"),
 "Z2": ("Z2_mlp_log_T_knn3_bag3", "log+T+knn3|std", lambda: mlp_model(hidden=(1024, 512, 256), dropout=(0.5, 0.4, 0.3), input_dropout=0.15, epochs=40, n_bags=3),
        "MLP 1024-512-256 on log + tSNE + knn-dist (3 spaces), bag 3"),
 "B1": ("B1_mlp512x2_ansc_bag15", "ansc_std", lambda: mlp_model(hidden=(512, 512), dropout=(0.3, 0.3), input_dropout=0.1, epochs=30, n_bags=15),
        "MLP 512-512 on ansc_std (M2 architecture), bagged x15"),
 "B2": ("B2_mlp512x2_logT_bag15", "log+T|std", lambda: mlp_model(hidden=(512, 512), dropout=(0.3, 0.3), input_dropout=0.1, epochs=30, n_bags=15),
        "MLP 512-512 on log + tSNE, bagged x15"),
 "N7": ("N7_mlp512x2_log_knn3T_bag20", "log+knn3+T|std", lambda: mlp_model(hidden=(512, 512), dropout=(0.3, 0.3), input_dropout=0.1, epochs=30, n_bags=20),
        "MLP 512-512 on log + knn-dist (3 spaces) + tSNE, bagged x20 (N6 sibling, different input)"),
}
for j in sys.argv[1:]:
    name, view, make, note = jobs[j]
    A, At = feature_view(view, X, Xt)
    run_cv(name, make(), A, y, At, family="L1-dist", note=note, submit=True)
