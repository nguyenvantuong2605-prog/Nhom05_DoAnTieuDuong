"""
Nhiệm vụ 2: Phân tích bổ sung độ nhạy tham số C của SVM (LinearSVC) và cơ chế Platt Scaling.

Nguyên tắc bất biến:
- CHỈ sử dụng tập Train (X_train, y_train, train_groups) — TUYỆT ĐỐI 0% dùng tập Test.
- Dùng đúng cách chia 5-fold StratifiedGroupKFold (seed = 42) và inner 3-fold StratifiedGroupKFold.
- Tiền xử lý (ColumnTransformer) và hiệu chuẩn (CalibratedClassifierCV method='sigmoid')
  nằm hoàn toàn bên trong từng fold huấn luyện (0% rò rỉ dữ liệu).
- KHÔNG ghi đè các mô hình .joblib baseline/chính thức và KHÔNG ghi đè các bảng CSV/JSON gốc.

Chạy trực tiếp: python -m src.svm_analysis
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.calibration_threshold import expected_calibration_error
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

C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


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
        "Brier": float(brier_score_loss(y_t, pr)),
        "ECE": float(expected_calibration_error(y_t, pr, n_bins=10)),
    }


def run_c_sensitivity_for_dataset(
    slug: str,
    label: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    preprocessor,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Chạy thí nghiệm độ nhạy C ∈ {0.01, 0.1, 1, 10, 100} trên 5-fold StratifiedGroupKFold (chỉ X_train).
    Đồng thời thu thập dự đoán xác suất OOF hợp lệ và Decision Score trung bình cho C = 1.0.
    """
    cv_splits = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=5, random_state=RANDOM_STATE
    )

    fold_rows = []
    oof_prob_c1 = np.zeros(len(X_train), dtype=float)
    oof_raw_score_c1 = np.zeros(len(X_train), dtype=float)

    for c_val in C_GRID:
        for fold_num, (tr_i, va_i) in enumerate(cv_splits, start=1):
            X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
            X_f_va, y_f_va = X_train.iloc[va_i], y_train.iloc[va_i]

            # Kiểm chứng 0% chồng lặp X giữa fold train và fold val
            assert count_feature_overlap(X_f_tr, X_f_va) == 0

            f_inner = build_inner_group_cv_splits(
                X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=RANDOM_STATE
            )
            svm_pipe = Pipeline([
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    LinearSVC(
                        C=c_val,
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ])
            cal_svm = CalibratedClassifierCV(
                estimator=svm_pipe,
                method="sigmoid",
                cv=f_inner,
            )

            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as w_list:
                warnings.simplefilter("always", ConvergenceWarning)
                cal_svm.fit(X_f_tr, y_f_tr)
            elapsed = time.perf_counter() - t0
            conv_warns = sum(1 for w in w_list if issubclass(w.category, ConvergenceWarning))

            n_iters = [
                int(np.max(cc.estimator.named_steps["classifier"].n_iter_))
                for cc in cal_svm.calibrated_classifiers_
                if hasattr(cc.estimator.named_steps["classifier"], "n_iter_")
            ]
            max_n_iter = int(max(n_iters)) if n_iters else -1

            pos_idx = list(cal_svm.classes_).index(1)
            tr_prob = cal_svm.predict_proba(X_f_tr)[:, pos_idx]
            tr_pred = (tr_prob >= 0.5).astype(int)
            tr_auc = float(roc_auc_score(y_f_tr, tr_prob))

            va_prob = cal_svm.predict_proba(X_f_va)[:, pos_idx]
            va_pred = (va_prob >= 0.5).astype(int)
            va_m = _compute_metrics(y_f_va, va_pred, va_prob)

            if c_val == 1.0:
                oof_prob_c1[va_i] = va_prob
                # Trung bình raw decision_function của 3 LinearSVC con (CHỈ dùng để mô tả phân phối điểm thô, KHÔNG phải xác suất)
                raw_scores_3 = np.vstack([
                    cc.estimator.decision_function(X_f_va)
                    for cc in cal_svm.calibrated_classifiers_
                ])
                oof_raw_score_c1[va_i] = np.mean(raw_scores_3, axis=0)

            fold_rows.append({
                "Dataset": slug,
                "Tên bộ dữ liệu": label,
                "C": float(c_val),
                "Fold": fold_num,
                "n_train": int(len(X_f_tr)),
                "n_val": int(len(X_f_va)),
                "Train_ROC-AUC": round(tr_auc, 6),
                "Val_Accuracy": round(va_m["Accuracy"], 6),
                "Val_Precision": round(va_m["Precision"], 6),
                "Val_Recall": round(va_m["Recall"], 6),
                "Val_Specificity": round(va_m["Specificity"], 6),
                "Val_F1-Score": round(va_m["F1-Score"], 6),
                "Val_F2-Score": round(va_m["F2-Score"], 6),
                "Val_ROC-AUC": round(va_m["ROC-AUC"], 6),
                "Gap_ROC-AUC (Tr-Va)": round(tr_auc - va_m["ROC-AUC"], 6),
                "Val_Brier": round(va_m["Brier"], 6),
                "Val_ECE": round(va_m["ECE"], 6),
                "time_s": round(elapsed, 4),
                "convergence_warnings": int(conv_warns),
                "max_n_iter": max_n_iter,
            })

    df_folds = pd.DataFrame(fold_rows)
    metric_cols = [
        "Accuracy", "Precision", "Recall", "Specificity",
        "F1-Score", "F2-Score", "ROC-AUC", "Brier", "ECE",
    ]
    sum_rows = []
    for c_val in C_GRID:
        sub = df_folds[df_folds["C"] == c_val]
        rec = {
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "C": float(c_val),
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
        rec["Gap AUC Tr-Va (Std)"] = round(float(gap_vals.std(ddof=1)), 4)
        rec["Gap AUC Tr-Va (Mean ± Std)"] = f"{gap_vals.mean():+.4f} ± {gap_vals.std(ddof=1):.4f}"
        rec["Tổng thời gian 5-fold (s)"] = round(float(sub["time_s"].sum()), 2)
        rec["Số cảnh báo hội tụ"] = int(sub["convergence_warnings"].sum())
        rec["max_n_iter"] = int(sub["max_n_iter"].max())
        sum_rows.append(rec)

    df_sum = pd.DataFrame(sum_rows)
    return df_folds, df_sum, oof_prob_c1, oof_raw_score_c1


def extract_platt_details(
    slug: str,
    label: str,
    saved_bundle_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    oof_prob: np.ndarray,
    oof_raw_score: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    """
    Trích xuất tham số thực tế (a_, b_, n_iter_) từ SVM baseline đã lưu (read-only),
    tính OOF Calibration Curve (Brier, ECE, ROC-AUC), và minh họa từng bước trên 1 hồ sơ Train thực tế.
    """
    bundle = joblib.load(MODELS_DIR / saved_bundle_name)
    cal_svm = bundle["SVM (Linear)"]

    folds_info = []
    for k, cc in enumerate(cal_svm.calibrated_classifiers_, start=1):
        cal = cc.calibrators[0]
        svc = cc.estimator.named_steps["classifier"]
        folds_info.append({
            "fold": k,
            "calibrator_type": type(cal).__name__,
            "a": round(float(cal.a_), 6),
            "b": round(float(cal.b_), 6),
            "n_iter": int(np.max(svc.n_iter_)) if hasattr(svc, "n_iter_") else None,
            "C": float(svc.C),
            "class_weight": str(svc.class_weight),
            "max_iter": int(svc.max_iter),
            "loss": str(svc.loss),
            "penalty": str(svc.penalty),
            "dual": str(svc.dual),
        })

    # Tính chỉ số OOF cho xác suất đã hiệu chuẩn Platt Scaling
    y_arr = y_train.to_numpy(dtype=int)
    oof_brier = float(brier_score_loss(y_arr, oof_prob))
    oof_ece = float(expected_calibration_error(y_arr, oof_prob, n_bins=10))
    oof_auc_prob = float(roc_auc_score(y_arr, oof_prob))
    # Trên Decision Score thô chỉ tính ROC-AUC (không tính Brier/ECE vì không phải xác suất!)
    oof_auc_raw_score = float(roc_auc_score(y_arr, oof_raw_score))

    prob_true, prob_pred = calibration_curve(y_arr, oof_prob, n_bins=10, strategy="uniform")
    cal_rows = [
        {
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Bin": i + 1,
            "Mean_Predicted_Prob": round(float(pp), 4),
            "Fraction_of_Positives": round(float(pt), 4),
            "Abs_Gap": round(float(abs(pt - pp)), 4),
        }
        for i, (pt, pp) in enumerate(zip(prob_true, prob_pred))
    ]
    df_cal_bins = pd.DataFrame(cal_rows)

    # Chọn 1 hồ sơ thực tế từ X_train (dự đoán trung gian 0.55 <= p <= 0.80, nhãn thực y=1 để minh họa trực quan)
    pos_idx_list = list(cal_svm.classes_).index(1)
    all_tr_probs = cal_svm.predict_proba(X_train)[:, pos_idx_list]
    cand = np.where((y_arr == 1) & (all_tr_probs >= 0.55) & (all_tr_probs <= 0.82))[0]
    if len(cand) > 0:
        # Lấy ca gần nhất với 0.70
        pick = int(cand[np.argmin(np.abs(all_tr_probs[cand] - 0.70))])
    else:
        pick = int(np.argmin(np.abs(all_tr_probs - 0.65)))

    x_row = X_train.iloc[[pick]]
    row_dict = {}
    for col, val in x_row.iloc[0].to_dict().items():
        if isinstance(val, (np.integer,)):
            row_dict[col] = int(val)
        elif isinstance(val, (np.floating,)):
            row_dict[col] = float(val)
        else:
            row_dict[col] = val

    fold_trace = []
    p_list = []
    for k, cc in enumerate(cal_svm.calibrated_classifiers_, start=1):
        cal = cc.calibrators[0]
        s_k = float(cc.estimator.decision_function(x_row)[0])
        a_k = float(cal.a_)
        b_k = float(cal.b_)
        z_k = a_k * s_k + b_k
        # scikit-learn _SigmoidCalibration: P(y=1|s) = 1 / (1 + exp(a*s + b)) = expit(-(a*s + b))
        p_k = float(expit(-z_k))
        p_list.append(p_k)
        fold_trace.append({
            "fold": k,
            "decision_score_s": round(s_k, 4),
            "a": round(a_k, 6),
            "b": round(b_k, 6),
            "a_s_plus_b": round(z_k, 4),
            "sigmoid_prob": round(p_k, 4),
        })

    p_mean_manual = float(np.mean(p_list))
    p_direct = float(cal_svm.predict_proba(x_row)[0, pos_idx_list])
    assert abs(p_mean_manual - p_direct) < 1e-6, (
        f"{slug}: Lệch tái tạo xác suất Platt 3-fold ({p_mean_manual} vs {p_direct})!"
    )

    info = {
        "dataset": slug,
        "label": label,
        "saved_model_file": saved_bundle_name,
        "sklearn_method": str(cal_svm.method),
        "sklearn_ensemble": str(cal_svm.ensemble),
        "n_calibrators": len(cal_svm.calibrated_classifiers_),
        "formula": "P(y=1 | s_k) = 1 / (1 + exp(a_k * s_k + b_k)); P_final = (1/3) * sum_{k=1..3} P(y=1 | s_k)",
        "sign_note": "Trong scikit-learn (_SigmoidCalibration), a_k < 0 nên khi Decision Score s_k tăng thì P(y=1 | s_k) tăng.",
        "folds": folds_info,
        "oof_metrics_c1": {
            "OOF_Brier_Prob": round(oof_brier, 4),
            "OOF_ECE_10bin_Prob": round(oof_ece, 4),
            "OOF_ROC_AUC_Prob": round(oof_auc_prob, 4),
            "OOF_ROC_AUC_RawDecisionScore": round(oof_auc_raw_score, 4),
            "RawDecisionScore_Min": round(float(np.min(oof_raw_score)), 4),
            "RawDecisionScore_Max": round(float(np.max(oof_raw_score)), 4),
            "RawDecisionScore_Mean": round(float(np.mean(oof_raw_score)), 4),
        },
        "worked_train_example": {
            "train_pos_index": int(pick),
            "original_df_index": int(X_train.index[pick]),
            "actual_label": int(y_arr[pick]),
            "features": row_dict,
            "fold_trace": fold_trace,
            "mean_prob": round(p_mean_manual, 4),
            "sklearn_predict_proba": round(p_direct, 4),
            "predicted_label_at_0.50": int(p_direct >= 0.50),
        },
    }
    return info, df_cal_bins


def plot_c_sensitivity(df_sum: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.4), dpi=300)
    for ax, (slug, title) in zip(
        axes,
        [
            ("Dataset1_EarlyStage", "Early Stage UCI (X_train = 416, 5-fold GroupCV)"),
            ("Dataset2_CDC", "CDC BRFSS 2015 (X_train = 56.552, 5-fold GroupCV)"),
        ],
    ):
        sub = df_sum[df_sum["Dataset"] == slug].sort_values("C")
        cs = sub["C"].to_numpy()
        ax.plot(cs, sub["Train_AUC (Mean)"], marker="s", linestyle="--", color="#64748B", linewidth=1.7, label="Train ROC-AUC")
        ax.errorbar(cs, sub["ROC-AUC (Mean)"], yerr=sub["ROC-AUC (Std)"], marker="o", color="#0F4C81", linewidth=2.2, capsize=3, label="Val ROC-AUC (Mean ± Std)")
        ax.plot(cs, sub["F1-Score (Mean)"], marker="^", color="#0284C7", linewidth=1.8, label="Val F1-Score")
        ax.plot(cs, sub["Recall (Mean)"], marker="v", color="#DC2626", linewidth=1.6, linestyle="-.", label="Val Recall")
        ax.plot(cs, sub["Specificity (Mean)"], marker="d", color="#15803D", linewidth=1.6, linestyle=":", label="Val Specificity")
        ax.axvline(1.0, color="#B45309", linestyle="--", linewidth=1.3, alpha=0.85, label="Baseline C = 1.0")
        ax.set_xscale("log")
        ax.set_xticks(C_GRID)
        ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"], fontsize=9)
        ax.set_xlabel("Tham số C (thang log — C càng nhỏ, regularization càng mạnh)", fontsize=9.2)
        ax.set_ylabel("Giá trị chỉ số", fontsize=9.2)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        y_lo = 0.50 if slug == "Dataset2_CDC" else 0.72
        ax.set_ylim(y_lo, 1.03)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    plt.suptitle("Phân tích độ nhạy tham số C trong LinearSVC (chỉ trên X_train — 0% Test)", fontsize=12.6, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_platt_scaling(platt_all: dict, df_cal_bins: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=300)
    colors = ["#0F4C81", "#0284C7", "#D97706"]

    for col_i, (slug, title) in enumerate([
        ("Dataset1_EarlyStage", "Early Stage UCI — SVM (Linear, C=1.0)"),
        ("Dataset2_CDC", "CDC BRFSS 2015 — SVM (Linear, C=1.0)"),
    ]):
        info = platt_all[slug]
        # Top row: 3-fold Sigmoid curves P(y=1 | s_k) = 1 / (1 + exp(a_k*s + b_k))
        ax_top = axes[0, col_i]
        s_grid = np.linspace(-3.0, 3.0, 300)
        for idx, f_inf in enumerate(info["folds"]):
            p_grid = expit(-(f_inf["a"] * s_grid + f_inf["b"]))
            ax_top.plot(
                s_grid, p_grid, color=colors[idx], linewidth=2.0,
                label=f"Fold {f_inf['fold']}: a={f_inf['a']:.2f}, b={f_inf['b']:+.2f}",
            )
        # Overlay the worked Train example points (one per fold)
        ex = info["worked_train_example"]
        for idx, tr in enumerate(ex["fold_trace"]):
            ax_top.scatter(
                [tr["decision_score_s"]], [tr["sigmoid_prob"]],
                color=colors[idx], edgecolor="#0F172A", s=70, zorder=5,
            )
        ax_top.axhline(0.50, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8)
        ax_top.axvline(0.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.8)
        ax_top.set_xlabel("Decision Score s_k (chưa hiệu chuẩn — KHÔNG phải xác suất)", fontsize=9.0)
        ax_top.set_ylabel("Xác suất sau Platt P(y=1 | s_k)", fontsize=9.0)
        ax_top.set_title(
            f"{title}\n3 đường Sigmoid theo fold (trung bình p={ex['mean_prob']:.3f} cho hồ sơ minh họa)",
            fontsize=9.8, fontweight="bold",
        )
        ax_top.set_ylim(-0.04, 1.04)
        ax_top.grid(True, linestyle=":", alpha=0.65)
        ax_top.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

        # Bottom row: OOF Calibration Curve (5-fold Train OOF)
        ax_bot = axes[1, col_i]
        sub_b = df_cal_bins[df_cal_bins["Dataset"] == slug].sort_values("Mean_Predicted_Prob")
        om = info["oof_metrics_c1"]
        ax_bot.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Hiệu chuẩn lý tưởng")
        ax_bot.plot(
            sub_b["Mean_Predicted_Prob"], sub_b["Fraction_of_Positives"],
            marker="o", color="#DC2626", linewidth=2.1,
            label=f"SVM OOF (Brier={om['OOF_Brier_Prob']:.4f}, ECE={om['OOF_ECE_10bin_Prob']:.4f})",
        )
        ax_bot.set_xlabel("Xác suất dự đoán trung bình (bin)", fontsize=9.0)
        ax_bot.set_ylabel("Tỷ lệ dương thực tế", fontsize=9.0)
        ax_bot.set_title(
            f"{title} — Calibration Curve (OOF X_train)\n"
            f"ROC-AUC (Prob) = {om['OOF_ROC_AUC_Prob']:.4f} | ROC-AUC (Raw Score) = {om['OOF_ROC_AUC_RawDecisionScore']:.4f}",
            fontsize=9.6, fontweight="bold",
        )
        ax_bot.set_xlim(-0.02, 1.02)
        ax_bot.set_ylim(-0.02, 1.02)
        ax_bot.grid(True, linestyle=":", alpha=0.65)
        ax_bot.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF")

    plt.suptitle("Cơ chế Platt Scaling của LinearSVC (3 bộ hiệu chuẩn nội bộ theo nhóm — 0% Test)", fontsize=12.6, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_svm_analysis():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("-" * 88)
    print("NHIỆM VỤ 2: PHÂN TÍCH ĐỘ NHẠY THAM SỐ C (SVM LINEAR) & PLATT SCALING (0% TEST)")
    print("-" * 88)

    X1_tr, _, y1_tr, _, g1_tr, _, _ = load_and_split_early_stage()
    X2_tr, _, y2_tr, _, g2_tr, _, _ = load_and_split_cdc_survey()

    f1, s1, oof_p1, oof_s1 = run_c_sensitivity_for_dataset(
        "Dataset1_EarlyStage", "Early Stage UCI", X1_tr, y1_tr, g1_tr, build_early_stage_preprocessor()
    )
    f2, s2, oof_p2, oof_s2 = run_c_sensitivity_for_dataset(
        "Dataset2_CDC", "CDC BRFSS 2015", X2_tr, y2_tr, g2_tr, build_cdc_preprocessor()
    )

    df_folds = pd.concat([f1, f2], ignore_index=True)
    df_sum = pd.concat([s1, s2], ignore_index=True)
    df_folds.to_csv(RESULTS_TABLES_DIR / "svm_c_sensitivity_folds.csv", index=False, encoding="utf-8-sig")
    df_sum.to_csv(RESULTS_TABLES_DIR / "svm_c_sensitivity_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[1] Tóm tắt phân tích độ nhạy C (5-fold StratifiedGroupKFold trên X_train):")
    show_cols = [
        "Tên bộ dữ liệu", "C", "ROC-AUC (Mean ± Std)", "F1-Score (Mean ± Std)",
        "F2-Score (Mean ± Std)", "Recall (Mean ± Std)", "Specificity (Mean ± Std)",
        "Gap AUC Tr-Va (Mean)", "Tổng thời gian 5-fold (s)", "Số cảnh báo hội tụ",
    ]
    print(df_sum[show_cols].to_string(index=False))

    p1_info, cal1_df = extract_platt_details(
        "Dataset1_EarlyStage", "Early Stage UCI", "early_stage_all_models.joblib",
        X1_tr, y1_tr, oof_p1, oof_s1,
    )
    p2_info, cal2_df = extract_platt_details(
        "Dataset2_CDC", "CDC BRFSS 2015", "cdc_all_models.joblib",
        X2_tr, y2_tr, oof_p2, oof_s2,
    )
    platt_all = {
        "Dataset1_EarlyStage": p1_info,
        "Dataset2_CDC": p2_info,
    }
    df_cal_bins = pd.concat([cal1_df, cal2_df], ignore_index=True)
    with open(RESULTS_TABLES_DIR / "svm_platt_params.json", "w", encoding="utf-8") as f:
        json.dump(platt_all, f, ensure_ascii=False, indent=2)
    df_cal_bins.to_csv(RESULTS_TABLES_DIR / "svm_platt_oof_calibration.csv", index=False, encoding="utf-8-sig")

    plot_c_sensitivity(df_sum, RESULTS_CHARTS_DIR / "svm_c_sensitivity_log.png")
    plot_platt_scaling(platt_all, df_cal_bins, RESULTS_CHARTS_DIR / "svm_platt_scaling_analysis.png")

    print("\n[2] Đã xuất 4 file bảng/JSON và 2 biểu đồ 300 DPI:")
    print("  - results/tables/svm_c_sensitivity_folds.csv")
    print("  - results/tables/svm_c_sensitivity_summary.csv")
    print("  - results/tables/svm_platt_params.json")
    print("  - results/tables/svm_platt_oof_calibration.csv")
    print("  - results/charts/svm_c_sensitivity_log.png")
    print("  - results/charts/svm_platt_scaling_analysis.png")
    print("-" * 88)


if __name__ == "__main__":
    run_svm_analysis()
