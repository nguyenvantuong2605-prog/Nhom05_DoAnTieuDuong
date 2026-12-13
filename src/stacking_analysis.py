"""
Nhiệm vụ 3: Phân tích bổ sung Stacking Ensemble & Kiểm toán Out-of-Fold (OOF).

Nội dung:
1. Ablation Study 4 cấu hình trên X_train (0% Test):
   - A: LR + RF + LGBM
   - B: RF + LGBM
   - C: LR + LGBM
   - D: LR + RF
   Giữ nguyên LogisticRegression(class_weight='balanced', random_state=42) làm Meta Learner,
   StratifiedGroupKFold 5-fold bên ngoài & 3-fold nội bộ tạo OOF (0% rò rỉ nhóm X).
2. Phân tích Meta Learner từ mô hình Stacking baseline đã lưu (chỉ đọc, không ghi đè):
   - Thứ tự đặc trưng đầu vào, coef_, intercept_, tương quan cặp giữa 3 Base Learner.
   - Minh họa từng bước trên 1 hồ sơ thực tế từ X_train (khớp predict_proba() với atol=1e-6).
3. Kiểm toán chi tiết từng outer fold (1..5) và inner fold (1..3):
   - Số mẫu, số nhóm X, P/N, chồng lặp = 0, số lần dự đoán OOF = đúng 1/mẫu,
     thiếu = 0, không hợp lệ = 0, kích thước ma trận Meta Learner & thứ tự nhãn.

Chạy trực tiếp: python -m src.stacking_analysis
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

from src.config import (
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_CHARTS_DIR,
    RESULTS_TABLES_DIR,
)
from src.data_loader import (
    build_inner_group_cv_splits,
    count_feature_overlap,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)
from src.preprocessing import build_cdc_preprocessor, build_early_stage_preprocessor

BASE_KEYS = ["lr", "rf", "lgbm"]
BASE_DISPLAY = {
    "lr": "Logistic Regression",
    "rf": "Random Forest (d=8)",
    "lgbm": "LightGBM (d=5)",
}
ABLATION_CONFIGS = [
    ("A: LR + RF + LGBM", ["lr", "rf", "lgbm"]),
    ("B: RF + LGBM", ["rf", "lgbm"]),
    ("C: LR + LGBM", ["lr", "lgbm"]),
    ("D: LR + RF", ["lr", "rf"]),
]


def _build_base_pipeline(key: str, preprocessor) -> Pipeline:
    """Dựng đúng từng Base Learner theo cấu hình Stacking baseline trong src/train.py."""
    if key == "lr":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    elif key == "rf":
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    elif key == "lgbm":
        clf = LGBMClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
    else:
        raise ValueError(f"Unknown base learner key: {key}")
    return Pipeline([("preprocessor", clone(preprocessor)), ("classifier", clf)])


def _compute_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    pr = np.asarray(y_prob, dtype=float)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    spec = float(tn) / float(tn + fp) if (tn + fp) > 0 else np.nan
    return {
        "Accuracy": float(accuracy_score(y_t, y_p)),
        "Precision": float(precision_score(y_t, y_p, zero_division=0)),
        "Recall": float(recall_score(y_t, y_p, zero_division=0)),
        "Specificity": float(spec),
        "F1-Score": float(f1_score(y_t, y_p, zero_division=0)),
        "F2-Score": float(fbeta_score(y_t, y_p, beta=2.0, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_t, pr)),
    }


def run_ablation_and_oof_audit(
    slug: str,
    label: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    preprocessor,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chạy Ablation Study 4 cấu hình (A, B, C, D) và kiểm toán OOF trên từng outer fold (1..5)
    và từng inner fold (1..3). Chỉ dùng X_train (0% Test).
    Tái sử dụng dự đoán Base Learner hợp lệ CHỈ TRONG CÙNG 1 outer fold để đảm bảo so sánh
    công bằng và 0% rò rỉ giữa các fold.
    """
    outer_splits = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=5, random_state=RANDOM_STATE
    )

    fold_rows = []
    audit_rows = []

    for out_f, (tr_i, va_i) in enumerate(outer_splits, start=1):
        X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
        X_f_va, y_f_va, g_f_va = X_train.iloc[va_i], y_train.iloc[va_i], train_groups[va_i]

        out_g_overlap = len(set(g_f_tr) & set(g_f_va))
        out_x_overlap = count_feature_overlap(X_f_tr, X_f_va)
        assert out_g_overlap == 0 and out_x_overlap == 0

        # Inner 3-fold StratifiedGroupKFold CHỈ trên outer-train (tuyệt đối không chứa outer-val)
        inner_splits = build_inner_group_cv_splits(
            X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=RANDOM_STATE
        )
        outer_va_set = set(va_i)
        outer_tr_arr = np.asarray(tr_i)

        # Kiểm toán cấu trúc inner fold trước khi tạo OOF
        for in_f, (itr, iva) in enumerate(inner_splits, start=1):
            global_itr = set(outer_tr_arr[itr])
            global_iva = set(outer_tr_arr[iva])
            assert global_itr.isdisjoint(outer_va_set) and global_iva.isdisjoint(outer_va_set)
            g_in_ov = len(set(g_f_tr[itr]) & set(g_f_tr[iva]))
            x_in_ov = count_feature_overlap(X_f_tr.iloc[itr], X_f_tr.iloc[iva])
            assert g_in_ov == 0 and x_in_ov == 0
            audit_rows.append({
                "Dataset": slug,
                "Tên bộ dữ liệu": label,
                "Level": "Inner",
                "Outer_Fold": out_f,
                "Inner_Fold": in_f,
                "n_train": int(len(itr)),
                "n_val": int(len(iva)),
                "n_groups_train": int(len(np.unique(g_f_tr[itr]))),
                "n_groups_val": int(len(np.unique(g_f_tr[iva]))),
                "n_pos_train": int((y_f_tr.iloc[itr] == 1).sum()),
                "n_neg_train": int((y_f_tr.iloc[itr] == 0).sum()),
                "n_pos_val": int((y_f_tr.iloc[iva] == 1).sum()),
                "n_neg_val": int((y_f_tr.iloc[iva] == 0).sum()),
                "group_overlap": int(g_in_ov),
                "x_overlap": int(x_in_ov),
                "outer_val_disjoint": True,
                "oof_count_min": "-",
                "oof_count_max": "-",
                "oof_missing": "-",
                "oof_invalid": "-",
                "meta_matrix_shape": "-",
                "label_aligned": True,
            })

        # Tạo ma trận Z_oof (n_outer_train x 3), Z_tr (n_outer_train x 3), Z_va (n_outer_val x 3)
        n_otr = len(X_f_tr)
        n_ova = len(X_f_va)
        z_oof = {}
        z_tr = {}
        z_va = {}
        base_times = {}

        for bk in BASE_KEYS:
            t0 = time.perf_counter()
            oof_col = np.full(n_otr, np.nan, dtype=float)
            oof_cnt = np.zeros(n_otr, dtype=int)
            for itr, iva in inner_splits:
                pipe_in = _build_base_pipeline(bk, preprocessor)
                pipe_in.fit(X_f_tr.iloc[itr], y_f_tr.iloc[itr])
                pos_idx = list(pipe_in.classes_).index(1)
                preds_va = pipe_in.predict_proba(X_f_tr.iloc[iva])[:, pos_idx]
                oof_col[iva] = preds_va
                oof_cnt[iva] += 1

            # Kiểm toán nghiêm ngặt từng cột OOF của mỗi Base Learner
            n_missing = int(np.isnan(oof_col).sum())
            n_invalid = int((~np.isfinite(oof_col) | (oof_col < 0.0) | (oof_col > 1.0)).sum())
            assert int(oof_cnt.min()) == 1 and int(oof_cnt.max()) == 1
            assert n_missing == 0 and n_invalid == 0

            # Fit base learner trên toàn bộ outer-train (0% outer-val) để suy luận cho outer-val & train-AUC
            pipe_full = _build_base_pipeline(bk, preprocessor)
            pipe_full.fit(X_f_tr, y_f_tr)
            pos_idx_f = list(pipe_full.classes_).index(1)
            tr_col = pipe_full.predict_proba(X_f_tr)[:, pos_idx_f]
            va_col = pipe_full.predict_proba(X_f_va)[:, pos_idx_f]
            base_times[bk] = time.perf_counter() - t0

            z_oof[bk] = oof_col
            z_tr[bk] = tr_col
            z_va[bk] = va_col

        # Kiểm chứng thứ tự nhãn khớp 100% với y_f_tr
        label_aligned = bool(np.array_equal(y_f_tr.index.to_numpy(), X_f_tr.index.to_numpy()))
        assert label_aligned
        audit_rows.append({
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Level": "Outer",
            "Outer_Fold": out_f,
            "Inner_Fold": 0,
            "n_train": int(n_otr),
            "n_val": int(n_ova),
            "n_groups_train": int(len(np.unique(g_f_tr))),
            "n_groups_val": int(len(np.unique(g_f_va))),
            "n_pos_train": int((y_f_tr == 1).sum()),
            "n_neg_train": int((y_f_tr == 0).sum()),
            "n_pos_val": int((y_f_va == 1).sum()),
            "n_neg_val": int((y_f_va == 0).sum()),
            "group_overlap": int(out_g_overlap),
            "x_overlap": int(out_x_overlap),
            "outer_val_disjoint": True,
            "oof_count_min": 1,
            "oof_count_max": 1,
            "oof_missing": 0,
            "oof_invalid": 0,
            "meta_matrix_shape": f"({n_otr}, 3)",
            "label_aligned": label_aligned,
        })

        # Đánh giá cả 4 cấu hình Ablation (A, B, C, D) bằng cùng bộ Meta Learner LogisticRegression
        y_otr = y_f_tr.to_numpy(dtype=int)
        y_ova = y_f_va.to_numpy(dtype=int)
        fold_auc_map = {}

        for cfg_name, keys in ABLATION_CONFIGS:
            t_m0 = time.perf_counter()
            Z_oof_mat = np.column_stack([z_oof[k] for k in keys])
            Z_tr_mat = np.column_stack([z_tr[k] for k in keys])
            Z_va_mat = np.column_stack([z_va[k] for k in keys])

            meta = LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE)
            meta.fit(Z_oof_mat, y_otr)
            meta_elapsed = time.perf_counter() - t_m0
            total_cfg_time = sum(base_times[k] for k in keys) + meta_elapsed

            pos_m = list(meta.classes_).index(1)
            tr_prob = meta.predict_proba(Z_tr_mat)[:, pos_m]
            tr_auc = float(roc_auc_score(y_otr, tr_prob))

            va_prob = meta.predict_proba(Z_va_mat)[:, pos_m]
            va_pred = (va_prob >= 0.5).astype(int)
            va_m = _compute_metrics(y_ova, va_pred, va_prob)
            fold_auc_map[cfg_name] = va_m["ROC-AUC"]

            fold_rows.append({
                "Dataset": slug,
                "Tên bộ dữ liệu": label,
                "Cấu hình": cfg_name,
                "Base_Learners": " + ".join(keys),
                "Fold": out_f,
                "n_train": int(n_otr),
                "n_val": int(n_ova),
                "Train_ROC-AUC": round(tr_auc, 6),
                "Val_Accuracy": round(va_m["Accuracy"], 6),
                "Val_Precision": round(va_m["Precision"], 6),
                "Val_Recall": round(va_m["Recall"], 6),
                "Val_Specificity": round(va_m["Specificity"], 6),
                "Val_F1-Score": round(va_m["F1-Score"], 6),
                "Val_F2-Score": round(va_m["F2-Score"], 6),
                "Val_ROC-AUC": round(va_m["ROC-AUC"], 6),
                "Gap_ROC-AUC (Tr-Va)": round(tr_auc - va_m["ROC-AUC"], 6),
                "time_s": round(total_cfg_time, 4),
            })

    df_folds = pd.DataFrame(fold_rows)
    df_audit = pd.DataFrame(audit_rows)

    # Tính chênh lệch từng fold so với cấu hình A
    a_ref = (
        df_folds[df_folds["Cấu hình"] == "A: LR + RF + LGBM"]
        .set_index("Fold")[["Val_ROC-AUC", "Val_F1-Score", "Val_F2-Score"]]
    )
    delta_rows = []
    for _, r in df_folds.iterrows():
        f_num = int(r["Fold"])
        delta_rows.append({
            "Dataset": r["Dataset"],
            "Tên bộ dữ liệu": r["Tên bộ dữ liệu"],
            "Cấu hình": r["Cấu hình"],
            "Fold": f_num,
            "Val_ROC-AUC": r["Val_ROC-AUC"],
            "Delta_AUC_vs_A": round(float(r["Val_ROC-AUC"] - a_ref.loc[f_num, "Val_ROC-AUC"]), 6),
            "Val_F1-Score": r["Val_F1-Score"],
            "Delta_F1_vs_A": round(float(r["Val_F1-Score"] - a_ref.loc[f_num, "Val_F1-Score"]), 6),
            "Val_F2-Score": r["Val_F2-Score"],
            "Delta_F2_vs_A": round(float(r["Val_F2-Score"] - a_ref.loc[f_num, "Val_F2-Score"]), 6),
        })
    df_delta = pd.DataFrame(delta_rows)

    # Tổng hợp Mean ± Std qua 5 fold
    metric_cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "F2-Score", "ROC-AUC"]
    sum_rows = []
    for cfg_name, keys in ABLATION_CONFIGS:
        sub = df_folds[df_folds["Cấu hình"] == cfg_name]
        sub_d = df_delta[df_delta["Cấu hình"] == cfg_name]
        rec = {
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Cấu hình": cfg_name,
            "n_bases": len(keys),
            "n_folds": 5,
            "random_state": RANDOM_STATE,
        }
        for m in metric_cols:
            vals = sub[f"Val_{m}"]
            mu = float(vals.mean())
            sd = float(vals.std(ddof=1))
            rec[f"{m} (Mean)"] = round(mu, 4)
            rec[f"{m} (Std)"] = round(sd, 4)
            rec[f"{m} (Mean ± Std)"] = f"{mu:.4f} ± {sd:.4f}"
        gap_vals = sub["Gap_ROC-AUC (Tr-Va)"]
        rec["Train_AUC (Mean)"] = round(float(sub["Train_ROC-AUC"].mean()), 4)
        rec["Gap AUC Tr-Va (Mean)"] = round(float(gap_vals.mean()), 4)
        rec["Gap AUC Tr-Va (Mean ± Std)"] = f"{gap_vals.mean():+.4f} ± {gap_vals.std(ddof=1):.4f}"
        rec["Delta AUC vs A (Mean)"] = round(float(sub_d["Delta_AUC_vs_A"].mean()), 4)
        rec["Delta F1 vs A (Mean)"] = round(float(sub_d["Delta_F1_vs_A"].mean()), 4)
        rec["Tổng thời gian 5-fold (s)"] = round(float(sub["time_s"].sum()), 2)
        sum_rows.append(rec)

    df_sum = pd.DataFrame(sum_rows)
    return df_folds, df_sum, df_delta, df_audit


def analyze_saved_meta_learner(
    slug: str,
    label: str,
    bundle_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict:
    """
    Đọc (chỉ đọc, không ghi đè) Stacking baseline đã lưu trong Joblib,
    trích xuất coef_, intercept_, tương quan cặp dự đoán Base Learner trên X_train,
    và minh họa tính tay 1 hồ sơ thực tế từ X_train (khớp predict_proba() atol=1e-6).
    """
    bundle = joblib.load(MODELS_DIR / bundle_name)
    st_pipe = bundle["Stacking Ensemble"]
    st = st_pipe.named_steps["classifier"]
    meta = st.final_estimator_

    est_order = [n for n, _ in st.estimators]
    coefs = [float(v) for v in meta.coef_[0]]
    intercept = float(meta.intercept_[0])

    # Dự đoán của 3 Base Learner đã fit trên X_train để kiểm tra mức tương quan (multicollinearity)
    base_probs_tr = {}
    for (n, _), fitted_est in zip(st.estimators, st.estimators_):
        pos_i = list(fitted_est.classes_).index(1)
        base_probs_tr[n] = fitted_est.predict_proba(X_train)[:, pos_i]
    df_bp = pd.DataFrame(base_probs_tr)[est_order]
    corr_mat = df_bp.corr().round(4).to_dict()

    # Chọn 1 hồ sơ thực tế từ X_train (nhãn y=1, xác suất trung gian 0.55..0.82)
    pos_st = list(st_pipe.classes_).index(1)
    p_all = st_pipe.predict_proba(X_train)[:, pos_st]
    y_arr = y_train.to_numpy(dtype=int)
    cand = np.where((y_arr == 1) & (p_all >= 0.55) & (p_all <= 0.82))[0]
    pick = int(cand[np.argmin(np.abs(p_all[cand] - 0.70))]) if len(cand) else int(np.argmin(np.abs(p_all - 0.65)))

    x_row = X_train.iloc[[pick]]
    base_trace = []
    p_vec = []
    z_sum = intercept
    for (n, _), fitted_est, w in zip(st.estimators, st.estimators_, coefs):
        pos_i = list(fitted_est.classes_).index(1)
        p_b = float(fitted_est.predict_proba(x_row)[0, pos_i])
        contrib = w * p_b
        z_sum += contrib
        p_vec.append(p_b)
        base_trace.append({
            "base_learner": n,
            "display_name": BASE_DISPLAY.get(n, n),
            "base_prob_p": round(p_b, 6),
            "meta_coef_w": round(w, 6),
            "term_w_times_p": round(contrib, 6),
        })

    p_manual = float(expit(z_sum))
    p_sklearn = float(st_pipe.predict_proba(x_row)[0, pos_st])
    abs_err = abs(p_manual - p_sklearn)
    assert abs_err < 1e-6, f"{slug}: Lệch tái tạo Stacking predict_proba ({abs_err})!"

    row_features = {}
    for col, val in x_row.iloc[0].to_dict().items():
        if isinstance(val, (np.integer,)):
            row_features[col] = int(val)
        elif isinstance(val, (np.floating,)):
            row_features[col] = float(val)
        else:
            row_features[col] = val

    return {
        "dataset": slug,
        "label": label,
        "saved_model_file": bundle_name,
        "estimator_order": est_order,
        "stack_method": str(st.stack_method),
        "passthrough": bool(st.passthrough),
        "meta_learner": f"{type(meta).__name__}(class_weight={meta.class_weight}, C={meta.C})",
        "formula": "z = b + w_lr * p_lr + w_rf * p_rf + w_lgbm * p_lgbm; P_final = 1 / (1 + exp(-z))",
        "coefficients": {n: round(w, 6) for n, w in zip(est_order, coefs)},
        "intercept": round(intercept, 6),
        "interpretation_warning": (
            "KHÔNG diễn giải hệ số coef_ thành phần trăm đóng góp của từng Base Learner, vì các xác suất đầu vào "
            "có tương quan mạnh (đa cộng tuyến / multicollinearity) và hàm liên kết sigmoid là phi tuyến."
        ),
        "base_prediction_correlation_train": corr_mat,
        "worked_train_example": {
            "note": "Hồ sơ chỉ dùng để minh họa cơ chế tính toán (nằm trong X_train), KHÔNG phải bằng chứng hiệu năng ngoài mẫu.",
            "train_pos_index": int(pick),
            "original_df_index": int(X_train.index[pick]),
            "actual_label": int(y_arr[pick]),
            "features": row_features,
            "base_trace": base_trace,
            "intercept": round(intercept, 6),
            "meta_logit_z": round(z_sum, 6),
            "manual_sigmoid_prob": round(p_manual, 6),
            "sklearn_predict_proba": round(p_sklearn, 6),
            "abs_diff": float(f"{abs_err:.2e}"),
            "predicted_label_at_0.50": int(p_sklearn >= 0.50),
        },
    }


def plot_ablation_chart(df_sum: pd.DataFrame, df_delta: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.8), dpi=300)
    short_labels = ["A\nLR+RF+LGBM", "B\nRF+LGBM", "C\nLR+LGBM", "D\nLR+RF"]

    for col_i, (slug, title) in enumerate([
        ("Dataset1_EarlyStage", "Early Stage UCI (X_train = 416, 5-fold GroupCV)"),
        ("Dataset2_CDC", "CDC BRFSS 2015 (X_train = 56.552, 5-fold GroupCV)"),
    ]):
        sub = df_sum[df_sum["Dataset"] == slug].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.25

        # Top row: Mean ROC-AUC, F1, F2
        ax_t = axes[0, col_i]
        ax_t.bar(x - w, sub["ROC-AUC (Mean)"], w, yerr=sub["ROC-AUC (Std)"], capsize=2.5, color="#0F4C81", alpha=0.9, label="ROC-AUC")
        ax_t.bar(x, sub["F1-Score (Mean)"], w, yerr=sub["F1-Score (Std)"], capsize=2.5, color="#0284C7", alpha=0.9, label="F1-Score")
        ax_t.bar(x + w, sub["F2-Score (Mean)"], w, yerr=sub["F2-Score (Std)"], capsize=2.5, color="#D97706", alpha=0.9, label="F2-Score")
        ax_t.set_xticks(x)
        ax_t.set_xticklabels(short_labels, fontsize=8.6)
        y_lo = 0.72 if slug == "Dataset2_CDC" else 0.80
        y_hi = 0.88 if slug == "Dataset2_CDC" else 1.08
        ax_t.set_ylim(y_lo, y_hi)
        ax_t.set_ylabel("Giá trị (Mean ± Std)")
        ax_t.set_title(f"{title} — So sánh 4 cấu hình Ablation", fontsize=10.0, fontweight="bold")
        ax_t.grid(axis="y", linestyle=":", alpha=0.65)
        ax_t.legend(loc="lower right" if slug == "Dataset2_CDC" else "upper right", fontsize=8.0)

        # Bottom row: Per-fold delta AUC vs Config A
        ax_b = axes[1, col_i]
        sub_d = df_delta[(df_delta["Dataset"] == slug) & (df_delta["Cấu hình"] != "A: LR + RF + LGBM")]
        colors_d = {"B: RF + LGBM": "#DC2626", "C: LR + LGBM": "#0284C7", "D: LR + RF": "#15803D"}
        for cfg_name, col_c in colors_d.items():
            s_c = sub_d[sub_d["Cấu hình"] == cfg_name].sort_values("Fold")
            ax_b.plot(s_c["Fold"], s_c["Delta_AUC_vs_A"], marker="o", linewidth=1.9, color=col_c, label=cfg_name)
        ax_b.axhline(0.0, color="#334155", linestyle="--", linewidth=1.2, label="Cấu hình A (mốc 0)")
        ax_b.set_xticks([1, 2, 3, 4, 5])
        ax_b.set_xlabel("Outer Fold (StratifiedGroupKFold 5-fold)")
        ax_b.set_ylabel("Δ ROC-AUC (so với A)")
        ax_b.set_title(f"{title} — Chênh lệch từng fold so với A", fontsize=9.8, fontweight="bold")
        ax_b.grid(True, linestyle=":", alpha=0.65)
        ax_b.legend(loc="best", fontsize=8.0)

    plt.suptitle("Stacking Ensemble Ablation Study: A (LR+RF+LGBM) vs B, C, D (chỉ X_train — 0% Test)", fontsize=12.6, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_architecture_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(13.6, 4.9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EFF6FF", ec="#0F4C81", tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.16",
                           facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.4, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.8, color="#334155")

    ax.text(7.0, 4.82, "Kiến trúc Stacking Ensemble 2 tầng — Phân biệt Inner OOF (huấn luyện) & Outer 5-Fold (đánh giá)",
            ha="center", va="center", fontsize=11.6, fontweight="bold", color="#0F172A")

    # Boxes
    box(0.35, 1.8, 2.35, 1.9, "Outer Fold Train\n(X_f_tr, y_f_tr)", "StratifiedGroupKFold\n(5-fold bên ngoài)\n0% trùng X với Outer Val", fc="#F1F5F9", ec="#475569")
    box(3.35, 3.25, 2.55, 1.0, "Base 1: LR", "Pipeline(Prep + LogisticReg)\nclass_weight='balanced'", fc="#EFF6FF", ec="#0F4C81")
    box(3.35, 2.05, 2.55, 1.0, "Base 2: RF (d=8)", "Pipeline(Prep + RandomForest)\n100 cây, balanced", fc="#EFF6FF", ec="#0F4C81")
    box(3.35, 0.85, 2.55, 1.0, "Base 3: LGBM (d=5)", "Pipeline(Prep + LightGBM)\n100 cây, lr=0.1, balanced", fc="#EFF6FF", ec="#0F4C81")

    box(6.55, 1.65, 2.35, 1.95, "Ma trận Z_oof\n(n_train × 3)", "Tạo bằng Inner 3-fold\nStratifiedGroupKFold\nMỗi mẫu đúng 1 OOF\n0% in-sample", fc="#FFFBEB", ec="#D97706")
    box(9.55, 1.85, 2.15, 1.55, "Meta Learner\nLogisticRegression", "z = b + Σ w_i · p_i\nclass_weight='balanced'\nC = 1.0 (fit trên Z_oof)", fc="#FEF2F2", ec="#B91C1C")
    box(12.25, 1.95, 1.45, 1.35, "Đầu ra\nP(y=1 | x)", "sigmoid(z)\nĐánh giá trên\nOuter Val", fc="#F0FDF4", ec="#15803D")

    # Arrows
    arrow_kw = dict(arrowstyle="->", color="#475569", lw=1.4)
    for y_t in [3.75, 2.55, 1.35]:
        ax.annotate("", xy=(3.28, y_t), xytext=(2.82, 2.75), arrowprops=arrow_kw)
        ax.annotate("", xy=(6.48, 2.62), xytext=(5.98, y_t), arrowprops=arrow_kw)
    ax.annotate("", xy=(9.48, 2.62), xytext=(8.98, 2.62), arrowprops=arrow_kw)
    ax.annotate("", xy=(12.18, 2.62), xytext=(11.78, 2.62), arrowprops=arrow_kw)

    # Bottom caption bar
    ax.text(7.0, 0.28,
            "Lưu ý chống rò rỉ: Inner 3-fold OOF CHỈ tạo dữ liệu tầng hai để huấn luyện Meta Learner. Outer 5-fold Validation CHỈ dùng để đo hiệu năng tổng quát hóa (0% Test).",
            ha="center", va="center", fontsize=8.4, color="#475569", style="italic")
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_stacking_analysis():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("-" * 92)
    print("NHIỆM VỤ 3: STACKING ABLATION STUDY, PHÂN TÍCH META LEARNER & KIỂM TOÁN OOF (0% TEST)")
    print("-" * 92)

    X1_tr, _, y1_tr, _, g1_tr, _, _ = load_and_split_early_stage()
    X2_tr, _, y2_tr, _, g2_tr, _, _ = load_and_split_cdc_survey()

    f1, s1, d1, a1 = run_ablation_and_oof_audit(
        "Dataset1_EarlyStage", "Early Stage UCI", X1_tr, y1_tr, g1_tr, build_early_stage_preprocessor()
    )
    f2, s2, d2, a2 = run_ablation_and_oof_audit(
        "Dataset2_CDC", "CDC BRFSS 2015", X2_tr, y2_tr, g2_tr, build_cdc_preprocessor()
    )

    df_folds = pd.concat([f1, f2], ignore_index=True)
    df_sum = pd.concat([s1, s2], ignore_index=True)
    df_delta = pd.concat([d1, d2], ignore_index=True)
    df_audit = pd.concat([a1, a2], ignore_index=True)

    df_folds.to_csv(RESULTS_TABLES_DIR / "stacking_ablation_folds.csv", index=False, encoding="utf-8-sig")
    df_sum.to_csv(RESULTS_TABLES_DIR / "stacking_ablation_summary.csv", index=False, encoding="utf-8-sig")
    df_delta.to_csv(RESULTS_TABLES_DIR / "stacking_ablation_delta_vs_a.csv", index=False, encoding="utf-8-sig")
    df_audit.to_csv(RESULTS_TABLES_DIR / "stacking_oof_audit.csv", index=False, encoding="utf-8-sig")

    print("\n[1] Tóm tắt Ablation Study (5-fold StratifiedGroupKFold trên X_train, 0% Test):")
    show_cols = [
        "Tên bộ dữ liệu", "Cấu hình", "ROC-AUC (Mean ± Std)", "F1-Score (Mean ± Std)",
        "F2-Score (Mean ± Std)", "Recall (Mean ± Std)", "Specificity (Mean ± Std)",
        "Delta AUC vs A (Mean)", "Gap AUC Tr-Va (Mean)", "Tổng thời gian 5-fold (s)",
    ]
    print(df_sum[show_cols].to_string(index=False))

    m1 = analyze_saved_meta_learner("Dataset1_EarlyStage", "Early Stage UCI", "early_stage_all_models.joblib", X1_tr, y1_tr)
    m2 = analyze_saved_meta_learner("Dataset2_CDC", "CDC BRFSS 2015", "cdc_all_models.joblib", X2_tr, y2_tr)
    meta_all = {"Dataset1_EarlyStage": m1, "Dataset2_CDC": m2}
    with open(RESULTS_TABLES_DIR / "stacking_meta_learner_analysis.json", "w", encoding="utf-8") as f:
        json.dump(meta_all, f, ensure_ascii=False, indent=2)

    print("\n[2] Kiểm toán OOF:")
    outer_a = df_audit[df_audit["Level"] == "Outer"]
    inner_a = df_audit[df_audit["Level"] == "Inner"]
    print(f"  + Outer folds: {len(outer_a)} | Inner folds: {len(inner_a)}")
    print(f"  + Max group_overlap: {df_audit['group_overlap'].max()} | Max x_overlap: {df_audit['x_overlap'].max()}")
    print(f"  + Outer OOF count min/max: {outer_a['oof_count_min'].min()}/{outer_a['oof_count_max'].max()} | missing: {outer_a['oof_missing'].max()} | invalid: {outer_a['oof_invalid'].max()}")
    print(f"  + Outer_val_disjoint (all): {bool(df_audit['outer_val_disjoint'].all())} | Label aligned (all): {bool(outer_a['label_aligned'].all())}")

    plot_ablation_chart(df_sum, df_delta, RESULTS_CHARTS_DIR / "stacking_ablation_comparison.png")
    plot_architecture_diagram(RESULTS_CHARTS_DIR / "stacking_architecture_diagram.png")

    print("\n[3] Đã xuất 5 file bảng/JSON và 2 biểu đồ 300 DPI:")
    print("  - results/tables/stacking_ablation_folds.csv")
    print("  - results/tables/stacking_ablation_summary.csv")
    print("  - results/tables/stacking_ablation_delta_vs_a.csv")
    print("  - results/tables/stacking_oof_audit.csv")
    print("  - results/tables/stacking_meta_learner_analysis.json")
    print("  - results/charts/stacking_ablation_comparison.png")
    print("  - results/charts/stacking_architecture_diagram.png")
    print("-" * 92)


if __name__ == "__main__":
    run_stacking_analysis()
