"""Extra level-1 models for the stack, trained on Kaggle kernels in parallel.

Chosen for DIVERSITY (different inputs / algorithms), following the top Otto
solutions: many KNNs (2nd place), bagged neural nets on several transforms,
multinomial Naive Bayes / linear models on TF-IDF, and models that also see
the distance-to-class (knn) features (1st place).
Families: N* neural nets, Y* boosted trees, Q* KNN, E* other sklearn models.
"""

from project.common import knn_model, lgbm_model, mlp_model, rf_model, sk_model, xgb_model

XGB_T = dict(eta=0.05, max_depth=9, min_child_weight=4, subsample=0.85, colsample_bytree=0.45,
             colsample_bylevel=0.8, gamma=0.5, reg_lambda=2)
LGB_T = dict(learning_rate=0.03, num_leaves=63, feature_fraction=0.4, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=2, min_child_samples=10)


def jobs():
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC

    return {
        # ---------------- GPU: neural nets
        "nn": [
            ("N1_mlp_log_bag10", "log_std", mlp_model(hidden=(512, 256), dropout=(0.4, 0.3), input_dropout=0.1,
                                                     epochs=30, n_bags=10), "512-256 on log_std, bag 10"),
            ("N2_mlp_tfidf_bag5", "tfidf|std", mlp_model(hidden=(1024, 512), dropout=(0.5, 0.4), input_dropout=0.15,
                                                        epochs=30, n_bags=5), "1024-512 on tfidf, bag 5"),
            ("N3_mlp_logknnT_bag5", "log+knn+T|std", mlp_model(hidden=(1024, 512, 256), dropout=(0.5, 0.4, 0.3),
                                                              input_dropout=0.15, epochs=40, n_bags=5),
             "1024-512-256 on log+knn+tSNE, bag 5"),
            ("N4_resmlp_ansc_knnT_bag5", "ansc_std+knn+T|std", mlp_model(residual_blocks=3, width=1024, block_dropout=0.35,
                                                                        input_dropout=0.15, epochs=40, lr=1e-3, n_bags=5),
             "residual 3x1024 on ansc+knn+tSNE, bag 5"),
        ],
        # ---------------- GPU: heavily bagged MLPs (1st place bagged its NNs 120x)
        "nn2": [
            ("N5_mlp512x2_logT_bag40", "log+T|std", mlp_model(hidden=(512, 512), dropout=(0.3, 0.3), input_dropout=0.1,
                                                            epochs=30, n_bags=40), "512-512 on log+tSNE, bag 40"),
            ("N6_mlp512x2_ansc_knn3_bag40", "ansc_std+knn3|std", mlp_model(hidden=(512, 512), dropout=(0.3, 0.3),
                                                                          input_dropout=0.1, epochs=30, n_bags=40),
             "512-512 on ansc + knn-dist (3 spaces), bag 40"),
        ],
        # ---------------- GPU: boosted trees with new feature views
        "gbm": [
            ("Y1_xgb_raw_T_knn", "raw+T+knn", xgb_model(XGB_T), "XGB tuned on raw+tSNE+knn-dist"),
            ("Y2_xgb_rownorm_T", "rownorm+T", xgb_model(XGB_T), "XGB tuned on row-normalised counts+tSNE"),
            ("Y3_xgb_raw_T_seed7", "raw_T", xgb_model(dict(XGB_T, seed=7, colsample_bytree=0.3, max_depth=10)),
             "XGB raw+tSNE, other seed, depth 10, colsample .3"),
            ("Y4_lgbm_raw_T_knn", "raw+T+knn", lgbm_model(dict(LGB_T, num_threads=4)), "LightGBM tuned on raw+tSNE+knn-dist"),
        ],
        # ---------------- CPU: KNN at many scales (2nd-place insight)
        "knn": [
            ("Q1_knn2_log", "log_std", knn_model(k=2, k_curve_max=64), "k=2 log_std"),
            ("Q2_knn4_log", "log_std", knn_model(k=4, k_curve_max=64), "k=4 log_std"),
            ("Q3_knn16_T", "T_std", knn_model(k=16, k_curve_max=128), "k=16 tSNE"),
            ("Q4_knn256_log", "log_std", knn_model(k=256), "k=256 log_std"),
            ("Q5_knn256_T", "T_std", knn_model(k=256), "k=256 tSNE"),
            ("Q6_knn32_tfidf_cos", "tfidf", knn_model(k=32, metric="cosine", k_curve_max=128), "k=32 cosine tfidf"),
            ("Q7_knn64_knnfeat", "knn|std", knn_model(k=64, k_curve_max=128), "k=64 on knn-dist features"),
        ],
        # ---------------- CPU: other algorithms
        "misc": [
            ("E1_nb_raw", "raw", sk_model(lambda: MultinomialNB(alpha=0.5)), "multinomial Naive Bayes, raw counts"),
            ("E2_nb_tfidf", "tfidf", sk_model(lambda: MultinomialNB(alpha=0.05)), "multinomial NB, tfidf"),
            ("E3_lr_tfidf", "tfidf|std", sk_model(lambda: LogisticRegression(C=0.1, max_iter=3000)), "LogReg tfidf"),
            ("E4_svm_tfidf_cal", "tfidf|std", sk_model(lambda: LinearSVC(C=0.05), calibrate="sigmoid"),
             "LinearSVC tfidf, sigmoid-calibrated"),
            ("E5_lr_logknnT", "log+knn+T|std", sk_model(lambda: LogisticRegression(C=0.1, max_iter=3000)),
             "LogReg on log+knn+tSNE"),
            ("E6_et_cal_T_knn", "raw+T+knn", rf_model(300, max_features=0.3, min_samples_leaf=2, calibrate=True,
                                                      extra=True), "ExtraTrees calibrated raw+tSNE+knn"),
        ],
    }


FAMILY = {"N": "L1x-NN", "Y": "L1x-GBM", "Q": "L1x-KNN", "E": "L1x-Other"}
