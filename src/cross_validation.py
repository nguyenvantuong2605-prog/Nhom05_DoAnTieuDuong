"""
Quy trình đánh giá Cross-Validation 5-fold đáng tin cậy (StratifiedGroupKFold trên tập Train).
- Giữ riêng hoàn toàn tập Test độc lập (không truyền tập Test vào bất kỳ bước CV nào).
- Dùng chung 1 bộ chia 5-fold StratifiedGroupKFold (random_state=42) cho cả 8 mô hình để so sánh công bằng.
- Đảm bảo 0% chồng lặp nhóm X và 0% chồng lặp bản ghi X trong mọi fold ngoài (5-fold) và fold nội bộ (3-fold).
- Tính đủ 7 chỉ số: Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC, MCC (Mean ± Std).
- So sánh Train vs Validation trên từng fold để định lượng overfitting mà không chạm tới tập Test.
Chạy trực tiếp: python -m src.cross_validation
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import RANDOM_STATE, RESULTS_TABLES_DIR
from src.data_loader import (
    build_inner_group_cv_splits,
    count_feature_overlap,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)
from src.preprocessing import build_cdc_preprocessor, build_early_stage_preprocessor
from src.train import build_balanced_pipelines

METRIC_KEYS = [
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1-Score",
    "ROC-AUC",
    "MCC",
]


def compute_binary_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    """Tính đủ 7 chỉ số phân loại nhị phân chuẩn sàng lọc y khoa."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn) / float(tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": specificity,
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


def run_dataset_group_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    preprocessor,
    dataset_slug: str,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Thực hiện n_splits-fold StratifiedGroupKFold CHỈ TRÊN TẬP TRAIN cho cả 8 mô hình
    trên cùng một bộ chia fold, xuất bảng từng fold và bảng tổng hợp Mean ± Std.
    """
    assert n_splits >= 5, "Phải thực hiện ít nhất 5-fold Cross-Validation (không dùng 1 fold duy nhất)!"
    unique_groups = int(len(np.unique(train_groups)))
    assert unique_groups >= n_splits, (
        f"Không đủ nhóm X ({unique_groups}) để chia {n_splits}-fold StratifiedGroupKFold!"
    )

    # Tạo 1 bộ chia 5-fold duy nhất dùng chung cho cả 8 mô hình (kèm assertion 0% overlap)
    cv_splits = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=n_splits, random_state=random_state
    )

    # Xác minh 5 fold validation phủ khít 100% tập Train, mỗi mẫu xuất hiện đúng 1 lần ở Validation
    all_val_indices = np.concatenate([va_i for _, va_i in cv_splits])
    assert len(all_val_indices) == len(X_train) and len(np.unique(all_val_indices)) == len(X_train), (
        "Các fold Validation phải phân hoạch chính xác 100% tập Train!"
    )

    fold_records = []
    for fold_num, (tr_i, va_i) in enumerate(cv_splits, start=1):
        X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
        X_f_va, y_f_va, g_f_va = X_train.iloc[va_i], y_train.iloc[va_i], train_groups[va_i]

        group_inter = len(set(g_f_tr) & set(g_f_va))
        feat_overlap = count_feature_overlap(X_f_tr, X_f_va)
        assert group_inter == 0 and feat_overlap == 0, (
            f"{dataset_slug} Fold {fold_num}: phát hiện rò rỉ nhóm ({group_inter}) hoặc X ({feat_overlap})!"
        )

        # Trọng số lớp và inner 3-fold CV chỉ tính trong fold_train (0% lộ fold_val)
        f_spw = round(int((y_f_tr == 0).sum()) / float(int((y_f_tr == 1).sum())), 4)
        f_inner = build_inner_group_cv_splits(
            X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=random_state
        )
        pipelines = build_balanced_pipelines(clone(preprocessor), f_spw, f_inner)

        for model_name, pipe in pipelines.items():
            t0 = time.perf_counter()
            pipe.fit(X_f_tr, y_f_tr)
            elapsed = time.perf_counter() - t0

            pos_idx = list(pipe.classes_).index(1)

            tr_pred = pipe.predict(X_f_tr)
            tr_prob = pipe.predict_proba(X_f_tr)[:, pos_idx]
            tr_m = compute_binary_metrics(y_f_tr, tr_pred, tr_prob)

            va_pred = pipe.predict(X_f_va)
            va_prob = pipe.predict_proba(X_f_va)[:, pos_idx]
            va_m = compute_binary_metrics(y_f_va, va_pred, va_prob)

            fold_records.append({
                "Dataset": dataset_slug,
                "Mô hình": model_name,
                "Fold": fold_num,
                "n_train": len(X_f_tr),
                "n_val": len(X_f_va),
                "val_pos_rate": round(float(y_f_va.mean()), 4),
                "group_intersection": group_inter,
                "val_overlap": feat_overlap,
                "random_state": random_state,
                "train_time_s": round(elapsed, 4),
                **{f"Train_{k}": round(tr_m[k], 6) for k in METRIC_KEYS},
                **{f"Val_{k}": round(va_m[k], 6) for k in METRIC_KEYS},
            })

    df_folds = pd.DataFrame(fold_records)

    # Tổng hợp Mean ± Std trên đủ 5 fold cho từng mô hình
    summary_rows = []
    model_order = list(df_folds["Mô hình"].unique())
    for model_name in model_order:
        sub = df_folds[df_folds["Mô hình"] == model_name]
        assert len(sub) == n_splits and sorted(sub["Fold"].tolist()) == list(range(1, n_splits + 1))

        row = {
            "Mô hình": model_name,
            "n_folds": n_splits,
            "random_state": random_state,
        }
        for k in METRIC_KEYS:
            va_mean = float(sub[f"Val_{k}"].mean())
            va_std = float(sub[f"Val_{k}"].std(ddof=1))
            row[f"{k} (Mean)"] = round(va_mean, 4)
            row[f"{k} (Std)"] = round(va_std, 4)
            row[f"{k} (Mean ± Std)"] = f"{va_mean:.4f} ± {va_std:.4f}"

        # So sánh Train vs Validation (Gap = Train_mean - Val_mean) để chẩn đoán Overfitting
        for k in ["Accuracy", "F1-Score", "ROC-AUC"]:
            tr_mean = float(sub[f"Train_{k}"].mean())
            va_mean = float(sub[f"Val_{k}"].mean())
            row[f"Train {k} (Mean)"] = round(tr_mean, 4)
            row[f"Gap {k} (Tr-Va)"] = round(tr_mean - va_mean, 4)

        t_mean = float(sub["train_time_s"].mean())
        t_std = float(sub["train_time_s"].std(ddof=1))
        t_total = float(sub["train_time_s"].sum())
        row["Thời gian/fold (s)"] = f"{t_mean:.3f} ± {t_std:.3f}"
        row["Tổng thời gian 5-fold (s)"] = round(t_total, 2)
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)

    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    folds_path = RESULTS_TABLES_DIR / f"{dataset_slug}_cv5_folds.csv"
    summary_path = RESULTS_TABLES_DIR / f"{dataset_slug}_cv5_summary.csv"
    df_folds.to_csv(folds_path, index=False, encoding="utf-8-sig")
    df_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return df_summary, df_folds


def run_all_cross_validation():
    print("-" * 92)
    print(f"ĐÁNH GIÁ CROSS-VALIDATION 5-FOLD STRATIFIED GROUP KFOLD (CHỈ TRÊN TRAIN | SEED={RANDOM_STATE})")
    print("-" * 92)

    X1_tr, _, y1_tr, _, g1_tr, _, s1 = load_and_split_early_stage()
    print(
        f"\n[1] Dataset 1 — Early Stage UCI (Train={len(X1_tr)}, Nhóm X Train={len(np.unique(g1_tr))}, "
        f"Test giữ riêng={s1['test_rows']}):"
    )
    sum1, _ = run_dataset_group_cv(
        X1_tr, y1_tr, g1_tr, build_early_stage_preprocessor(), "Dataset1_EarlyStage"
    )
    for _, r in sum1.iterrows():
        print(
            f"  -> {r['Mô hình']:20s} | Acc: {r['Accuracy (Mean ± Std)']} | Rec: {r['Recall (Mean ± Std)']} | "
            f"Spec: {r['Specificity (Mean ± Std)']} | F1: {r['F1-Score (Mean ± Std)']} | "
            f"AUC: {r['ROC-AUC (Mean ± Std)']} | MCC: {r['MCC (Mean ± Std)']} | "
            f"GapAUC: {r['Gap ROC-AUC (Tr-Va)']:+.4f} | {r['Tổng thời gian 5-fold (s)']:.2f}s"
        )

    X2_tr, _, y2_tr, _, g2_tr, _, s2 = load_and_split_cdc_survey()
    print(
        f"\n[2] Dataset 2 — CDC BRFSS 2015 (Train={len(X2_tr):,}, Nhóm X Train={len(np.unique(g2_tr)):,}, "
        f"Test giữ riêng={s2['test_rows']:,}):"
    )
    sum2, _ = run_dataset_group_cv(
        X2_tr, y2_tr, g2_tr, build_cdc_preprocessor(), "Dataset2_CDC"
    )
    for _, r in sum2.iterrows():
        print(
            f"  -> {r['Mô hình']:20s} | Acc: {r['Accuracy (Mean ± Std)']} | Rec: {r['Recall (Mean ± Std)']} | "
            f"Spec: {r['Specificity (Mean ± Std)']} | F1: {r['F1-Score (Mean ± Std)']} | "
            f"AUC: {r['ROC-AUC (Mean ± Std)']} | MCC: {r['MCC (Mean ± Std)']} | "
            f"GapAUC: {r['Gap ROC-AUC (Tr-Va)']:+.4f} | {r['Tổng thời gian 5-fold (s)']:.2f}s"
        )

    print("\n[V] Đã xuất 4 bảng kết quả CV 5-fold vào results/tables/!")
    print("-" * 92)


if __name__ == "__main__":
    run_all_cross_validation()
