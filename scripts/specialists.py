"""Train the 2/3/4-cluster specialists and the 2-vs-3 pair specialist (local GPU)."""
import matplotlib; matplotlib.use("Agg")
from project.common import load_data, feature_view, xgb_model, mlp_model, lgbm_model
from project.specialist import run_specialist, CLUSTER, PAIR
_, _, X, y, Xt, _ = load_data()
XGB_T = dict(eta=0.05, max_depth=9, min_child_weight=4, subsample=0.85, colsample_bytree=0.45, colsample_bylevel=0.8, gamma=0.5, reg_lambda=2)
A, At = feature_view("raw+T+knn", X, Xt)
run_specialist("SP1_xgb_234", xgb_model(dict(XGB_T, num_class=3)), A, y, At, CLUSTER, "XGB on raw+tSNE+knn, trained on classes 2/3/4 only")
B, Bt = feature_view("ansc_std+knn+T|std", X, Xt)
run_specialist("SP2_resmlp_234", mlp_model(residual_blocks=3, width=768, block_dropout=0.3, input_dropout=0.15, epochs=40, lr=1e-3, n_bags=3),
               B, y, Bt, CLUSTER, "residual MLP on ansc+knn+tSNE, classes 2/3/4 only")
run_specialist("SP3_xgb_2v3", xgb_model(dict(XGB_T, num_class=2)), A, y, At, PAIR, "XGB, classes 2 vs 3 only")
run_specialist("SP4_lgbm_234", lgbm_model(dict(learning_rate=0.03, num_leaves=63, feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2, min_child_samples=10, num_class=3)),
               A, y, At, CLUSTER, "LightGBM on raw+tSNE+knn, classes 2/3/4 only")
print("SPECIALISTS DONE")
