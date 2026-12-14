"""Small hyper-parameter sweep of the level-2 XGBoost on a given simple-stack design (no submission)."""
import sys, matplotlib; matplotlib.use("Agg")
sys.argv += ["--no-submit"]
import simple_stack as ss
from project.common import run_cv, xgb_model
exp = sys.argv[1]
names, ctx, note = ss.EXPS[exp]
A, At = ss.design(names, ctx)
grid = {
 "a": dict(eta=0.02, max_depth=5, min_child_weight=6, subsample=0.8, colsample_bytree=0.35, gamma=0.5, reg_lambda=3),
 "b": dict(eta=0.04, max_depth=4, min_child_weight=6, subsample=0.8, colsample_bytree=0.35, gamma=0.5, reg_lambda=3),
 "c": dict(eta=0.04, max_depth=6, min_child_weight=10, subsample=0.8, colsample_bytree=0.35, gamma=1.0, reg_lambda=5),
 "d": dict(eta=0.04, max_depth=5, min_child_weight=6, subsample=0.7, colsample_bytree=0.2, gamma=0.5, reg_lambda=3),
 "e": dict(eta=0.04, max_depth=5, min_child_weight=6, subsample=0.8, colsample_bytree=0.5, gamma=0.5, reg_lambda=3),
}
for g in sys.argv[2].split(","):
    run_cv(f"{exp}_sweep_{g}", xgb_model(grid[g]), A, ss.y, At, family="L2-sweep", note=f"{exp} L2 XGB {grid[g]}")
