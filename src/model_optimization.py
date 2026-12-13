"""
Nhiệm vụ 6: Tối ưu siêu tham số (Group-aware CV) & lựa chọn mô hình chính thức cho từng kịch bản.

Nguyên tắc bất biến:
- KHÔNG tải và KHÔNG sử dụng tập Test (X_test, y_test) ở bất kỳ bước nào: tìm siêu tham số,
  tối ưu trọng số Weighted Soft Voting, hay lựa chọn mô hình chính thức.
- Dùng đúng cùng 1 bộ chia 5-fold StratifiedGroupKFold (random_state=42, 0% overlap X) bên trong X_train
  để so sánh công bằng: Trước tối ưu vs Sau tối ưu vs Trung bình 8 mô hình (demo) vs Soft Voting
  vs Weighted Soft Voting vs Stacking Ensemble.
- Chạy trực tiếp: python -m src.model_optimization
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE, RESULTS_TABLES_DIR
from src.cross_validation import METRIC_KEYS, compute_binary_metrics
from src.data_loader import (
    build_inner_group_cv_splits,
    count_feature_overlap,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)
from src.preprocessing import build_cdc_preprocessor, build_early_stage_preprocessor
from src.train import build_balanced_pipelines


class MeanProbabilityEnsemble(BaseEstimator, ClassifierMixin):
    """Tái lập chính xác cơ chế trung bình xác suất 8 mô hình đang dùng trên Web Demo."""

    def __init__(self, pipelines_dict: dict):
        self.pipelines_dict = pipelines_dict

    def fit(self, X, y):
        self.fitted_ = {}
        for name, pipe in self.pipelines_dict.items():
            est = clone(pipe)
            est.fit(X, y)
            self.fitted_[name] = est
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        probs = []
        for est in self.fitted_.values():
            pos_idx = list(est.classes_).index(1)
            probs.append(est.predict_proba(X)[:, pos_idx])
        p1 = np.mean(probs, axis=0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class OOFWeightedSoftVoting(BaseEstimator, ClassifierMixin):
    """
    Weighted Soft Voting học trọng số lồi (w_i >= 0, sum w_i = 1) bằng cách tối thiểu hóa
    Log-Loss trên dự đoán Out-of-Fold (StratifiedGroupKFold nội bộ CHỈ TRÊN fold_train).
    Không bao giờ sử dụng tập Validation ngoài hay tập Test để tìm trọng số.
    """

    def __init__(self, estimators: list[tuple[str, object]], cv_splits):
        self.estimators = estimators
        self.cv_splits = cv_splits

    def fit(self, X, y):
        oof_list = []
        for _, est in self.estimators:
            p_oof = cross_val_predict(
                clone(est), X, y, cv=self.cv_splits, method="predict_proba"
            )[:, 1]
            oof_list.append(p_oof)
        P_oof = np.column_stack(oof_list)
        k = P_oof.shape[1]
        y_arr = np.asarray(y, dtype=int)

        def loss_fn(w):
            p = np.clip(P_oof @ w, 1e-6, 1.0 - 1e-6)
            return float(log_loss(y_arr, p))

        res = minimize(
            loss_fn,
            x0=np.ones(k) / k,
            bounds=[(0.0, 1.0)] * k,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        self.weights_ = res.x if res.success else (np.ones(k) / k)

        self.fitted_estimators_ = []
        for name, est in self.estimators:
            f_est = clone(est)
            f_est.fit(X, y)
            self.fitted_estimators_.append((name, f_est))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        probs = [
            est.predict_proba(X)[:, list(est.classes_).index(1)]
            for _, est in self.fitted_estimators_
        ]
        p1 = np.column_stack(probs) @ self.weights_
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def tune_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    preprocessor,
    spw_train: float,
    dataset_slug: str,
) -> dict[str, dict]:
    """
    Tìm siêu tham số cho 4 họ mô hình tiềm năng (LR, RF, XGB, LGBM)
    bằng GridSearchCV / RandomizedSearchCV dùng group-aware cv_splits (CHỈ TRÊN TRAIN).
    """
    candidates = {
        "Logistic Regression": {
            "estimator": Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            "search_type": "grid",
            "params": {
                "classifier__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            },
        },
        "Random Forest": {
            "estimator": Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
            ]),
            "search_type": "random",
            "n_iter": 16,
            "params": {
                "classifier__n_estimators": [100, 150, 200],
                "classifier__max_depth": [4, 6, 8, 10, 12, None],
                "classifier__min_samples_leaf": [1, 2, 4, 8, 15],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__max_features": ["sqrt", 0.5, 0.7],
            },
        },
        "XGBoost": {
            "estimator": Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", XGBClassifier(
                    scale_pos_weight=spw_train,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ]),
            "search_type": "random",
            "n_iter": 18,
            "params": {
                "classifier__n_estimators": [80, 120, 180, 240],
                "classifier__max_depth": [2, 3, 4, 5, 6],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "classifier__min_child_weight": [1, 3, 5, 10],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__reg_lambda": [1.0, 3.0, 10.0],
            },
        },
        "LightGBM": {
            "estimator": Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", LGBMClassifier(
                    class_weight="balanced",
                    subsample_freq=1,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                )),
            ]),
            "search_type": "random",
            "n_iter": 18,
            "params": {
                "classifier__n_estimators": [80, 120, 180, 240],
                "classifier__max_depth": [3, 4, 5, 7, -1],
                "classifier__num_leaves": [7, 15, 24, 31],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "classifier__min_child_samples": [5, 10, 20, 40, 80],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__reg_lambda": [0.0, 1.0, 5.0],
            },
        },
    }

    tuned = {}
    print(f"\n[*] Tìm siêu tham số Group-Aware 5-Fold CV cho: {dataset_slug}")
    for name, cfg in candidates.items():
        t0 = time.perf_counter()
        if cfg["search_type"] == "grid":
            search = GridSearchCV(
                estimator=cfg["estimator"],
                param_grid=cfg["params"],
                scoring="roc_auc",
                cv=cv_splits,
                n_jobs=1,
                refit=False,
            )
        else:
            search = RandomizedSearchCV(
                estimator=cfg["estimator"],
                param_distributions=cfg["params"],
                n_iter=cfg["n_iter"],
                scoring="roc_auc",
                cv=cv_splits,
                random_state=RANDOM_STATE,
                n_jobs=1,
                refit=False,
            )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        clean_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
        tuned[name] = {
            "search_type": cfg["search_type"],
            "n_candidates": len(search.cv_results_["params"]),
            "best_params": clean_params,
            "search_best_auc": round(float(search.best_score_), 4),
            "search_time_s": round(elapsed, 2),
        }
        print(
            f"  + {name:20s} | Best CV5 AUC={search.best_score_:.4f} | "
            f"({tuned[name]['n_candidates']} tổ hợp, {elapsed:.2f}s) | {clean_params}"
        )
    return tuned


def _build_tuned_single_pipes(preprocessor, tuned_info: dict, f_spw: float) -> dict[str, Pipeline]:
    """Khởi tạo 4 pipeline đơn đã tối ưu với f_spw tính riêng trong fold."""
    lr_p = tuned_info["Logistic Regression"]["best_params"]
    rf_p = tuned_info["Random Forest"]["best_params"]
    xgb_p = tuned_info["XGBoost"]["best_params"]
    lgb_p = tuned_info["LightGBM"]["best_params"]

    return {
        "LR (Tuned)": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE, **lr_p)),
        ]),
        "RF (Tuned)": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, **rf_p)),
        ]),
        "XGBoost (Tuned)": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", XGBClassifier(scale_pos_weight=f_spw, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, **xgb_p)),
        ]),
        "LightGBM (Tuned)": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", LGBMClassifier(class_weight="balanced", subsample_freq=1, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **lgb_p)),
        ]),
    }


def evaluate_all_candidates_cv5(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    preprocessor,
    tuned_info: dict,
    dataset_slug: str,
) -> tuple[pd.DataFrame, dict]:
    """
    Đánh giá công bằng trên CÙNG 5-fold StratifiedGroupKFold (CHỈ TRÊN TRAIN):
    1. 4 mô hình đơn đã tối ưu (LR, RF, XGB, LGBM)
    2. Demo Mean Prob (8 mô hình baseline — tái lập nút So sánh 8 mô hình trên app.py)
    3. Soft Voting (Tuned: LR + RF + XGB + LGBM, trọng số đều)
    4. Weighted Soft Voting (Tuned: học trọng số lồi trên inner 3-fold OOF chỉ trong fold_train)
    5. Stacking Ensemble (Baseline 3 base: LR + RF + LGBM)
    6. Stacking Ensemble (Tuned 4 base: LR + RF + XGB + LGBM -> LR)
    """
    cv_splits = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=5, random_state=RANDOM_STATE
    )
    baseline_cv = pd.read_csv(RESULTS_TABLES_DIR / f"{dataset_slug}_cv5_summary.csv").set_index("Mô hình")

    fold_rows = []
    wsv_weights_per_fold = []

    for fold_num, (tr_i, va_i) in enumerate(cv_splits, start=1):
        X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
        X_f_va, y_f_va = X_train.iloc[va_i], y_train.iloc[va_i]
        assert count_feature_overlap(X_f_tr, X_f_va) == 0

        f_spw = round(int((y_f_tr == 0).sum()) / float(int((y_f_tr == 1).sum())), 4)
        f_inner = build_inner_group_cv_splits(
            X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=RANDOM_STATE
        )

        base8 = build_balanced_pipelines(clone(preprocessor), f_spw, f_inner)
        tuned4 = _build_tuned_single_pipes(preprocessor, tuned_info, f_spw)
        tuned_base_list = [
            ("lr", clone(tuned4["LR (Tuned)"])),
            ("rf", clone(tuned4["RF (Tuned)"])),
            ("xgb", clone(tuned4["XGBoost (Tuned)"])),
            ("lgbm", clone(tuned4["LightGBM (Tuned)"])),
        ]

        eval_models = {
            **tuned4,
            "Demo Mean Prob (8 Baseline)": MeanProbabilityEnsemble(base8),
            "Soft Voting (4 Tuned)": VotingClassifier(
                estimators=[(n, clone(e)) for n, e in tuned_base_list],
                voting="soft",
                n_jobs=1,
            ),
            "Weighted Soft Voting (4 Tuned OOF)": OOFWeightedSoftVoting(
                estimators=[(n, clone(e)) for n, e in tuned_base_list],
                cv_splits=f_inner,
            ),
            "Stacking (Baseline)": base8["Stacking Ensemble"],
            "Stacking (4 Tuned)": Pipeline([
                (
                    "classifier",
                    StackingClassifier(
                        estimators=[(n, clone(e)) for n, e in tuned_base_list],
                        final_estimator=LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE),
                        cv=f_inner,
                        n_jobs=1,
                    ),
                )
            ]),
        }

        for m_name, est in eval_models.items():
            t0 = time.perf_counter()
            est.fit(X_f_tr, y_f_tr)
            elapsed = time.perf_counter() - t0

            if m_name == "Weighted Soft Voting (4 Tuned OOF)":
                wsv_weights_per_fold.append(est.weights_.tolist())

            pos_idx = list(est.classes_).index(1)
            tr_pred = est.predict(X_f_tr)
            tr_prob = est.predict_proba(X_f_tr)[:, pos_idx]
            tr_m = compute_binary_metrics(y_f_tr, tr_pred, tr_prob)

            va_pred = est.predict(X_f_va)
            va_prob = est.predict_proba(X_f_va)[:, pos_idx]
            va_m = compute_binary_metrics(y_f_va, va_pred, va_prob)

            fold_rows.append({
                "Phương án": m_name,
                "Fold": fold_num,
                "train_time_s": elapsed,
                **{f"Tr_{k}": tr_m[k] for k in METRIC_KEYS},
                **{f"Va_{k}": va_m[k] for k in METRIC_KEYS},
            })

    df_f = pd.DataFrame(fold_rows)

    # Map mô hình gốc để tính chênh lệch Sau - Trước
    baseline_map = {
        "LR (Tuned)": "Logistic Regression",
        "RF (Tuned)": "Random Forest",
        "XGBoost (Tuned)": "XGBoost",
        "LightGBM (Tuned)": "LightGBM",
        "Stacking (Baseline)": "Stacking Ensemble",
        "Stacking (4 Tuned)": "Stacking Ensemble",
    }

    summary = []
    for m_name in df_f["Phương án"].unique():
        sub = df_f[df_f["Phương án"] == m_name]
        row = {"Phương án": m_name}
        for k in METRIC_KEYS:
            mu = float(sub[f"Va_{k}"].mean())
            sd = float(sub[f"Va_{k}"].std(ddof=1))
            row[f"{k} (Mean)"] = round(mu, 4)
            row[f"{k} (Std)"] = round(sd, 4)
            row[f"{k} (Mean ± Std)"] = f"{mu:.4f} ± {sd:.4f}"

        tr_auc = float(sub["Tr_ROC-AUC"].mean())
        va_auc = float(sub["Va_ROC-AUC"].mean())
        tr_acc = float(sub["Tr_Accuracy"].mean())
        va_acc = float(sub["Va_Accuracy"].mean())
        row["Gap Acc (Tr-Va)"] = round(tr_acc - va_acc, 4)
        row["Gap AUC (Tr-Va)"] = round(tr_auc - va_auc, 4)

        b_key = baseline_map.get(m_name)
        if b_key and b_key in baseline_cv.index:
            row["Base AUC (Trước)"] = round(float(baseline_cv.loc[b_key, "ROC-AUC (Mean)"]), 4)
            row["Delta AUC (Sau-Trước)"] = round(va_auc - float(baseline_cv.loc[b_key, "ROC-AUC (Mean)"]), 4)
            row["Delta F1 (Sau-Trước)"] = round(float(sub["Va_F1-Score"].mean()) - float(baseline_cv.loc[b_key, "F1-Score (Mean)"]), 4)
            row["Delta Recall (Sau-Trước)"] = round(float(sub["Va_Recall"].mean()) - float(baseline_cv.loc[b_key, "Recall (Mean)"]), 4)
        else:
            row["Base AUC (Trước)"] = np.nan
            row["Delta AUC (Sau-Trước)"] = np.nan
            row["Delta F1 (Sau-Trước)"] = np.nan
            row["Delta Recall (Sau-Trước)"] = np.nan

        row["Tổng thời gian 5-fold (s)"] = round(float(sub["train_time_s"].sum()), 2)
        summary.append(row)

    df_sum = pd.DataFrame(summary)
    mean_w = np.mean(wsv_weights_per_fold, axis=0)
    extra = {
        "wsv_mean_weights": {
            n: round(float(w), 4) for n, w in zip(["LR", "RF", "XGB", "LGBM"], mean_w)
        },
        "wsv_fold_weights": [[round(v, 4) for v in row] for row in wsv_weights_per_fold],
    }
    return df_sum, extra


def select_official_model_from_cv(df_sum: pd.DataFrame) -> tuple[str, dict]:
    """
    Lựa chọn mô hình chính thức CHỈ TỪ KẾT QUẢ VALIDATION CV5 (KHÔNG DÙNG TEST).
    Điểm tổng hợp ưu tiên sàng lọc y khoa:
      0.35 * ROC-AUC + 0.25 * F1-Score + 0.25 * Recall + 0.15 * Specificity
      - 0.10 * max(0, Gap_AUC) - 0.10 * AUC_Std
    (Cân bằng phân biệt tổng quát, độ nhạy bắt bệnh, độ đặc hiệu, chống overfit & độ ổn định).
    """
    scores = []
    for _, r in df_sum.iterrows():
        comp = (
            0.35 * r["ROC-AUC (Mean)"]
            + 0.25 * r["F1-Score (Mean)"]
            + 0.25 * r["Recall (Mean)"]
            + 0.15 * r["Specificity (Mean)"]
            - 0.10 * max(0.0, r["Gap AUC (Tr-Va)"])
            - 0.10 * r["ROC-AUC (Std)"]
        )
        scores.append(round(float(comp), 5))
    df_sum["Screening_Score (CV5)"] = scores
    best_row = df_sum.sort_values(
        by=["Screening_Score (CV5)", "ROC-AUC (Mean)", "Recall (Mean)"], ascending=False
    ).iloc[0]
    return str(best_row["Phương án"]), best_row.to_dict()


def fit_official_selected_model(
    selected_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    preprocessor,
    tuned_info: dict,
):
    """Huấn luyện mô hình chính thức duy nhất trên X_train (0% tiếp xúc Test) để lưu artifact."""
    spw = round(int((y_train == 0).sum()) / float(int((y_train == 1).sum())), 4)
    inner_cv = build_inner_group_cv_splits(X_train, y_train, train_groups, n_splits=3, random_state=RANDOM_STATE)
    tuned4 = _build_tuned_single_pipes(preprocessor, tuned_info, spw)
    tuned_base_list = [
        ("lr", clone(tuned4["LR (Tuned)"])),
        ("rf", clone(tuned4["RF (Tuned)"])),
        ("xgb", clone(tuned4["XGBoost (Tuned)"])),
        ("lgbm", clone(tuned4["LightGBM (Tuned)"])),
    ]

    if selected_name in tuned4:
        est = tuned4[selected_name]
    elif selected_name == "Soft Voting (4 Tuned)":
        est = VotingClassifier(estimators=tuned_base_list, voting="soft", n_jobs=1)
    elif selected_name == "Weighted Soft Voting (4 Tuned OOF)":
        est = OOFWeightedSoftVoting(estimators=tuned_base_list, cv_splits=inner_cv)
    elif selected_name == "Stacking (4 Tuned)":
        est = Pipeline([
            (
                "classifier",
                StackingClassifier(
                    estimators=tuned_base_list,
                    final_estimator=LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE),
                    cv=inner_cv,
                    n_jobs=1,
                ),
            )
        ])
    elif selected_name == "Stacking (Baseline)":
        est = build_balanced_pipelines(clone(preprocessor), spw, inner_cv)["Stacking Ensemble"]
    else:
        raise ValueError(f"Không nhận diện được phương án chọn: {selected_name}")

    est.fit(X_train, y_train)
    return est


def run_optimization():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("-" * 100)
    print("NHIỆM VỤ 6: TỐI ƯU SIÊU THAM SỐ (GROUP-AWARE CV5) & LỰA CHỌN MÔ HÌNH CHÍNH THỨC (0% TEST)")
    print("-" * 100)

    config_export = {}

    for slug, loader, prep_fn, out_model_name in [
        ("Dataset1_EarlyStage", load_and_split_early_stage, build_early_stage_preprocessor, "early_stage_official_selected.joblib"),
        ("Dataset2_CDC", load_and_split_cdc_survey, build_cdc_preprocessor, "cdc_official_selected.joblib"),
    ]:
        # CHỈ lấy X_train, y_train, train_groups — tuyệt đối không dùng X_test, y_test!
        X_tr, _, y_tr, _, g_tr, _, _ = loader()
        spw_tr = round(int((y_tr == 0).sum()) / float(int((y_tr == 1).sum())), 4)
        cv_splits = build_inner_group_cv_splits(X_tr, y_tr, g_tr, n_splits=5, random_state=RANDOM_STATE)

        tuned_info = tune_candidate_models(X_tr, y_tr, cv_splits, prep_fn(), spw_tr, slug)
        df_sum, extra = evaluate_all_candidates_cv5(X_tr, y_tr, g_tr, prep_fn(), tuned_info, slug)
        selected_name, selected_metrics = select_official_model_from_cv(df_sum)

        out_csv = RESULTS_TABLES_DIR / f"{slug}_tuning_cv5.csv"
        df_sum.to_csv(out_csv, index=False, encoding="utf-8-sig")

        official_est = fit_official_selected_model(selected_name, X_tr, y_tr, g_tr, prep_fn(), tuned_info)
        joblib.dump(official_est, MODELS_DIR / out_model_name)

        print(f"\n[KẾT QUẢ VALIDATION 5-FOLD CV — {slug}] (WSV weights trung bình: {extra['wsv_mean_weights']})")
        cols_show = [
            "Phương án", "Recall (Mean ± Std)", "Specificity (Mean ± Std)",
            "F1-Score (Mean ± Std)", "ROC-AUC (Mean ± Std)", "MCC (Mean ± Std)",
            "Gap AUC (Tr-Va)", "Delta AUC (Sau-Trước)", "Screening_Score (CV5)",
        ]
        print(df_sum[cols_show].to_string(index=False))
        print(f">>> MÔ HÌNH CHÍNH THỨC ĐƯỢC CHỌN TỪ CV5 ({slug}): {selected_name} (Score={selected_metrics['Screening_Score (CV5)']:.5f})")

        config_export[slug] = {
            "official_selected_model": selected_name,
            "official_model_file": out_model_name,
            "selection_basis": "5-fold StratifiedGroupKFold CV strictly on X_train (0% Test set used)",
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_tr)),
            "lightgbm_subsample_freq": 1,
            "train_scale_pos_weight": spw_tr,
            "tuned_hyperparameters": tuned_info,
            "weighted_soft_voting_oof_weights": extra,
            "selected_cv5_metrics": {
                k: selected_metrics[k]
                for k in [
                    "Accuracy (Mean ± Std)", "Precision (Mean ± Std)", "Recall (Mean ± Std)",
                    "Specificity (Mean ± Std)", "F1-Score (Mean ± Std)", "ROC-AUC (Mean ± Std)",
                    "MCC (Mean ± Std)", "Gap Acc (Tr-Va)", "Gap AUC (Tr-Va)", "Screening_Score (CV5)",
                ]
            },
        }

    cfg_path = RESULTS_TABLES_DIR / "model_selection_best_configs.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(config_export, f, ensure_ascii=False, indent=2)

    print(f"\n[V] Đã lưu cấu hình tốt nhất ({cfg_path.name}), 2 bảng validation CV5 & 2 mô hình chính thức!")
    print("-" * 100)


if __name__ == "__main__":
    from src.model_optimization import run_optimization as _run_opt
    _run_opt()
