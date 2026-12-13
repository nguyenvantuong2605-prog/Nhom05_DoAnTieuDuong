"""
Nhiệm vụ 7: Kiểm toán & cải thiện Hiệu chỉnh Xác suất (Probability Calibration),
Tối ưu Ngưỡng Phân loại (Thresholding) trên OOF (0% tiếp xúc tập Test),
và Đánh giá Cuối cùng trên Tập Test Độc lập sau khi đã cố định mọi lựa chọn.

Nguyên tắc bất biến:
1. Toàn bộ quá trình so sánh Calibration (Raw vs Sigmoid/Platt vs Isotonic) và lựa chọn ngưỡng tau*
   CHỈ sử dụng dự đoán Out-of-Fold (OOF) từ 5-fold StratifiedGroupKFold trên X_train (0% trùng X).
2. Mọi bước CalibratedClassifierCV đều dùng inner StratifiedGroupKFold(n_splits=3) (0% trùng X).
3. Chỉ SAU KHI phương pháp hiệu chỉnh và ngưỡng tau* đã được khóa cố định hoàn toàn từ OOF,
   hệ thống mới huấn luyện mô hình cuối trên X_train và đánh giá 1 lần trên tập Test độc lập.

Chạy trực tiếp: python -m src.calibration_threshold
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE, RESULTS_CHARTS_DIR, RESULTS_TABLES_DIR
from src.data_loader import (
    build_inner_group_cv_splits,
    count_feature_overlap,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)
from src.preprocessing import build_cdc_preprocessor, build_early_stage_preprocessor


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Tính Expected Calibration Error (ECE) chia theo n_bins khoảng xác suất đều trên [0, 1]."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_p >= lo) & (y_p <= hi if i == n_bins - 1 else y_p < hi)
        if np.any(mask):
            acc_bin = float(np.mean(y_t[mask]))
            conf_bin = float(np.mean(y_p[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def evaluate_at_threshold(y_true, y_prob, threshold: float) -> dict:
    """Tính đầy đủ các chỉ số phân loại + ma trận nhầm lẫn tại ngưỡng threshold."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_pred = (y_p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    spec = float(tn) / float(tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "Accuracy": round(float(accuracy_score(y_t, y_pred)), 4),
        "Precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 4),
        "Specificity": round(spec, 4),
        "F1-Score": round(float(f1_score(y_t, y_pred, zero_division=0)), 4),
        "F2-Score": round(float(fbeta_score(y_t, y_pred, beta=2.0, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_t, y_p)), 4),
        "MCC": round(float(matthews_corrcoef(y_t, y_pred)), 4),
        "Brier": round(float(brier_score_loss(y_t, y_p)), 4),
        "LogLoss": round(float(log_loss(y_t, np.clip(y_p, 1e-6, 1.0 - 1e-6))), 4),
        "ECE": round(expected_calibration_error(y_t, y_p, n_bins=10), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def bayes_prior_shift_prob(p_model: float, pi_train: float, pi_pop: float) -> float:
    """Chuyển đổi xác suất mô hình (train prior pi_train) sang xác suất hậu nghiệm dưới tỷ lệ dân số pi_pop."""
    for name, val in [("p_model", p_model), ("pi_train", pi_train), ("pi_pop", pi_pop)]:
        if (
            isinstance(val, (bool, np.bool_, complex, np.complexfloating))
            or not isinstance(val, (int, float, np.integer, np.floating))
        ):
            raise ValueError(f"{name} phải là số thực hữu hạn, nhận được {val!r}.")
    p = float(p_model)
    p_tr = float(pi_train)
    p_po = float(pi_pop)

    if not np.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"p_model phải hữu hạn và thuộc [0, 1], nhận được {p_model!r}.")
    if not np.isfinite(p_tr) or p_tr <= 0.0 or p_tr >= 1.0:
        raise ValueError(f"pi_train phải hữu hạn và thuộc (0, 1), nhận được {pi_train!r}.")
    if not np.isfinite(p_po) or p_po <= 0.0 or p_po >= 1.0:
        raise ValueError(f"pi_pop phải hữu hạn và thuộc (0, 1), nhận được {pi_pop!r}.")

    num = (p_po / p_tr) * p
    den = num + ((1.0 - p_po) / (1.0 - p_tr)) * (1.0 - p)
    return float(num / den) if den > 0 else 0.0


def _build_official_base_pipeline(slug: str, best_cfgs: dict, spw: float):
    """Dựng đúng Pipeline chính thức đã chọn từ Nhiệm vụ 6 với spw tính trên tập Train/fold."""
    prep = build_early_stage_preprocessor() if slug == "Dataset1_EarlyStage" else build_cdc_preprocessor()
    selected = best_cfgs[slug]["official_selected_model"]
    tuned_hp = best_cfgs[slug]["tuned_hyperparameters"]

    if selected == "XGBoost (Tuned)":
        xgb_params = tuned_hp["XGBoost"]["best_params"]
        clf = XGBClassifier(
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **xgb_params,
        )
    elif selected == "LightGBM (Tuned)":
        lgb_params = tuned_hp["LightGBM"]["best_params"]
        lgb_freq = int(best_cfgs[slug].get("lightgbm_subsample_freq", 1))
        clf = LGBMClassifier(
            class_weight="balanced",
            subsample_freq=lgb_freq,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            **lgb_params,
        )
    elif selected == "RF (Tuned)":
        rf_params = tuned_hp["Random Forest"]["best_params"]
        clf = RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **rf_params,
        )
    elif selected == "LR (Tuned)":
        lr_params = tuned_hp["Logistic Regression"]["best_params"]
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            **lr_params,
        )
    else:
        raise ValueError(f"Mô hình chính thức chưa hỗ trợ calibration trực tiếp: {slug} -> {selected}")

    return Pipeline([("preprocessor", prep), ("classifier", clf)])


def generate_oof_calibration_predictions(
    slug: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    best_cfgs: dict,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """
    Tạo dự đoán Out-of-Fold (5-fold StratifiedGroupKFold trên X_train, 0% overlap X)
    cho 3 phương án hiệu chỉnh:
      1. Raw (Uncalibrated)
      2. Platt Scaling (Sigmoid, inner 3-fold StratifiedGroupKFold 0% overlap)
      3. Isotonic Regression (inner 3-fold StratifiedGroupKFold 0% overlap)
    Tuyệt đối không tiếp xúc X_test / y_test.
    """
    outer_splits = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=5, random_state=RANDOM_STATE
    )
    n = len(X_train)
    oof_probs = {
        "Raw (Uncalibrated)": np.zeros(n, dtype=float),
        "Platt Scaling (Sigmoid)": np.zeros(n, dtype=float),
        "Isotonic Regression": np.zeros(n, dtype=float),
    }

    for tr_i, va_i in outer_splits:
        X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
        X_f_va = X_train.iloc[va_i]
        assert count_feature_overlap(X_f_tr, X_f_va) == 0

        f_spw = round(int((y_f_tr == 0).sum()) / float(int((y_f_tr == 1).sum())), 4)
        f_inner = build_inner_group_cv_splits(
            X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=RANDOM_STATE
        )
        base_pipe = _build_official_base_pipeline(slug, best_cfgs, f_spw)

        # 1. Raw
        m_raw = clone(base_pipe).fit(X_f_tr, y_f_tr)
        oof_probs["Raw (Uncalibrated)"][va_i] = m_raw.predict_proba(X_f_va)[:, list(m_raw.classes_).index(1)]

        # 2. Platt Scaling (Sigmoid) — group-aware inner 3-fold CV
        m_sig = CalibratedClassifierCV(estimator=clone(base_pipe), method="sigmoid", cv=f_inner)
        m_sig.fit(X_f_tr, y_f_tr)
        oof_probs["Platt Scaling (Sigmoid)"][va_i] = m_sig.predict_proba(X_f_va)[:, list(m_sig.classes_).index(1)]

        # 3. Isotonic Regression — group-aware inner 3-fold CV
        m_iso = CalibratedClassifierCV(estimator=clone(base_pipe), method="isotonic", cv=f_inner)
        m_iso.fit(X_f_tr, y_f_tr)
        oof_probs["Isotonic Regression"][va_i] = m_iso.predict_proba(X_f_va)[:, list(m_iso.classes_).index(1)]

    rows = []
    for method_name, p_oof in oof_probs.items():
        m = evaluate_at_threshold(y_train, p_oof, 0.50)
        rows.append({
            "Dataset": slug,
            "Phương pháp hiệu chỉnh": method_name,
            "OOF_Brier": m["Brier"],
            "OOF_LogLoss": m["LogLoss"],
            "OOF_ECE": m["ECE"],
            "OOF_ROC-AUC": m["ROC-AUC"],
            "OOF_Acc@0.50": m["Accuracy"],
            "OOF_Recall@0.50": m["Recall"],
            "OOF_Spec@0.50": m["Specificity"],
            "OOF_F1@0.50": m["F1-Score"],
            "OOF_F2@0.50": m["F2-Score"],
        })
    return oof_probs, pd.DataFrame(rows)


def select_calibration_from_oof(cal_df: pd.DataFrame, slug: str) -> tuple[str, str]:
    """
    Chọn phương pháp hiệu chỉnh CHỈ DỰA TRÊN OOF (Brier Score + LogLoss + ECE + tính ổn định cỡ mẫu).
    Quy tắc nghiêm ngặt: chỉ đổi khỏi Raw nếu phương pháp hiệu chỉnh giảm Brier Score >= 0.0010
    và không làm suy giảm ROC-AUC > 0.0020 (riêng Isotonic tránh dùng khi mẫu Train < 1.000 vì dễ bậc thang/overfit).
    """
    raw_row = cal_df[cal_df["Phương pháp hiệu chỉnh"] == "Raw (Uncalibrated)"].iloc[0]
    best_method = "Raw (Uncalibrated)"
    best_brier = float(raw_row["OOF_Brier"])
    reason = (
        f"Giữ nguyên xác suất gốc (Raw): Brier={raw_row['OOF_Brier']:.4f}, "
        f"LogLoss={raw_row['OOF_LogLoss']:.4f}, ECE={raw_row['OOF_ECE']:.4f}; "
        f"không có phương pháp hiệu chỉnh nào cải thiện thực chất Brier >= 0.0010 mà bảo toàn AUC."
    )

    for _, r in cal_df.iterrows():
        m_name = str(r["Phương pháp hiệu chỉnh"])
        if m_name == "Raw (Uncalibrated)":
            continue
        if slug == "Dataset1_EarlyStage" and m_name == "Isotonic Regression":
            # Isotonic cần cỡ mẫu lớn (>= 1.000); trên 416 mẫu dễ gây hàm bậc thang overfit
            continue
        brier_gain = float(raw_row["OOF_Brier"]) - float(r["OOF_Brier"])
        auc_drop = float(raw_row["OOF_ROC-AUC"]) - float(r["OOF_ROC-AUC"])
        if brier_gain >= 0.0010 and auc_drop <= 0.0020 and float(r["OOF_Brier"]) < best_brier:
            best_brier = float(r["OOF_Brier"])
            best_method = m_name
            reason = (
                f"Chọn {m_name} vì cải thiện OOF Brier {raw_row['OOF_Brier']:.4f} -> {r['OOF_Brier']:.4f} "
                f"(giảm {brier_gain:+.4f}), LogLoss {raw_row['OOF_LogLoss']:.4f} -> {r['OOF_LogLoss']:.4f}, "
                f"ECE {raw_row['OOF_ECE']:.4f} -> {r['OOF_ECE']:.4f} và bảo toàn ROC-AUC ({r['OOF_ROC-AUC']:.4f})."
            )
    return best_method, reason


def analyze_and_select_threshold_oof(
    y_train: pd.Series,
    p_oof: np.ndarray,
    slug: str,
    spec_floor: float,
) -> tuple[pd.DataFrame, dict, float, str]:
    """
    Quét ngưỡng tau trên [0.10, 0.90] (bước 0.01) CHỈ TRÊN OOF, so sánh 3 chiến lược:
      1. Mặc định tau = 0.50
      2. Tối đa hóa F2-Score (ưu tiên Recall gấp 2 lần Precision) với ràng buộc Specificity >= spec_floor
      3. Tối đa hóa Recall với ràng buộc Specificity >= spec_floor
    Chốt ngưỡng sàng lọc chính thức tau* theo chiến lược F2 có sàn Specificity (cân bằng giảm FN
    và chống báo động giả tràn lan).
    """
    grid = np.round(np.arange(0.10, 0.901, 0.01), 2)
    sweep_rows = [evaluate_at_threshold(y_train, p_oof, float(t)) for t in grid]
    df_sweep = pd.DataFrame(sweep_rows)

    default_m = evaluate_at_threshold(y_train, p_oof, 0.50)

    # F2 không ràng buộc (để quan sát trade-off)
    f2_unconstrained = df_sweep.sort_values(by=["F2-Score", "Recall"], ascending=False).iloc[0].to_dict()

    # Ràng buộc Specificity >= spec_floor
    feasible = df_sweep[df_sweep["Specificity"] >= spec_floor]
    assert len(feasible) > 0, f"{slug}: Không có ngưỡng nào thỏa Specificity >= {spec_floor}!"

    best_f2_constrained = feasible.sort_values(
        by=["F2-Score", "F1-Score", "Specificity"], ascending=False
    ).iloc[0].to_dict()
    best_rec_constrained = feasible.sort_values(
        by=["Recall", "F2-Score", "Specificity"], ascending=False
    ).iloc[0].to_dict()

    # Chốt ngưỡng chính thức: tối ưu F2 dưới sàn Specificity (đảm bảo giảm FN rõ rệt mà không sụp Specificity)
    chosen_m = best_f2_constrained
    chosen_tau = float(chosen_m["threshold"])
    reason = (
        f"Chọn tau* = {chosen_tau:.2f} (tối ưu F2-Score với sàn Specificity >= {spec_floor:.2f} trên OOF): "
        f"OOF Recall {default_m['Recall']*100:.2f}% -> {chosen_m['Recall']*100:.2f}% "
        f"(giảm FN từ {default_m['FN']} xuống {chosen_m['FN']}), "
        f"F2 {default_m['F2-Score']:.4f} -> {chosen_m['F2-Score']:.4f}, "
        f"Specificity giữ ở {chosen_m['Specificity']*100:.2f}% (>= {spec_floor*100:.0f}%)."
    )

    strategies = {
        "default_0.50": default_m,
        "f2_unconstrained": f2_unconstrained,
        "f2_with_spec_floor": best_f2_constrained,
        "max_recall_with_spec_floor": best_rec_constrained,
        "spec_floor": spec_floor,
    }
    return df_sweep, strategies, chosen_tau, reason


def fit_locked_final_model(
    slug: str,
    chosen_cal_method: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    best_cfgs: dict,
):
    """Huấn luyện mô hình cuối cùng trên 100% X_train theo phương pháp hiệu chỉnh đã khóa từ OOF."""
    spw = round(int((y_train == 0).sum()) / float(int((y_train == 1).sum())), 4)
    base_pipe = _build_official_base_pipeline(slug, best_cfgs, spw)

    if chosen_cal_method == "Raw (Uncalibrated)":
        est = base_pipe
    elif chosen_cal_method == "Platt Scaling (Sigmoid)":
        inner_cv = build_inner_group_cv_splits(X_train, y_train, train_groups, n_splits=3, random_state=RANDOM_STATE)
        est = CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=inner_cv)
    elif chosen_cal_method == "Isotonic Regression":
        inner_cv = build_inner_group_cv_splits(X_train, y_train, train_groups, n_splits=3, random_state=RANDOM_STATE)
        est = CalibratedClassifierCV(estimator=base_pipe, method="isotonic", cv=inner_cv)
    else:
        raise ValueError(f"Phương pháp hiệu chỉnh không hợp lệ: {chosen_cal_method}")

    est.fit(X_train, y_train)
    return est


def plot_calibration_and_threshold_charts(
    cal_data: dict,
    thresh_data: dict,
    best_cfgs: dict,
):
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    m_uci = best_cfgs["Dataset1_EarlyStage"]["official_selected_model"]
    m_cdc = best_cfgs["Dataset2_CDC"]["official_selected_model"]
    n_uci = len(cal_data["Dataset1_EarlyStage"]["y_train"])
    n_cdc = len(cal_data["Dataset2_CDC"]["y_train"])

    # Chart 1: Reliability Diagrams (Calibration Curves) trên OOF cho cả 2 kịch bản
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)
    styles = {
        "Raw (Uncalibrated)": ("#0F4C81", "o", "-"),
        "Platt Scaling (Sigmoid)": ("#059669", "s", "--"),
        "Isotonic Regression": ("#D97706", "^", ":"),
    }
    for ax, (slug, title) in zip(
        axes,
        [
            ("Dataset1_EarlyStage", f"Kịch bản 1: Early Stage UCI — {m_uci} (OOF n={n_uci:,})"),
            ("Dataset2_CDC", f"Kịch bản 2: CDC BRFSS 2015 — {m_cdc} (OOF n={n_cdc:,})"),
        ],
    ):
        y_t = cal_data[slug]["y_train"]
        oof_dict = cal_data[slug]["oof_probs"]
        n_bins = 8 if slug == "Dataset1_EarlyStage" else 10
        ax.plot([0, 1], [0, 1], "k--", alpha=0.55, linewidth=1.3, label="Hiệu chỉnh hoàn hảo (y = x)")
        for m_name, p_oof in oof_dict.items():
            prob_true, prob_pred = calibration_curve(y_t, p_oof, n_bins=n_bins, strategy="quantile")
            brier = brier_score_loss(y_t, p_oof)
            ece = expected_calibration_error(y_t, p_oof, n_bins=10)
            col, mk, ls = styles[m_name]
            ax.plot(
                prob_pred, prob_true, marker=mk, linestyle=ls, linewidth=2.0, color=col,
                label=f"{m_name} (Brier={brier:.4f}, ECE={ece:.4f})",
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Xác suất dự đoán trung bình trong bin")
        ax.set_ylabel("Tỷ lệ dương tính thực tế trong bin")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="lower right", fontsize=8.3)

    plt.suptitle("Đánh giá Probability Calibration trên OOF 5-Fold GroupCV (0% dùng Test)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "calibration_curves_oof.png", dpi=300)
    plt.close()

    # Chart 2: Threshold Trade-off Curves (Recall, Specificity, Precision, F2 & FN) trên OOF
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)
    for ax, (slug, title) in zip(
        axes,
        [
            ("Dataset1_EarlyStage", f"UCI ({m_uci}): Quan hệ Ngưỡng tau vs Chỉ số OOF"),
            ("Dataset2_CDC", f"CDC ({m_cdc}): Quan hệ Ngưỡng tau vs Chỉ số OOF"),
        ],
    ):
        df_sw = thresh_data[slug]["sweep"]
        tau_star = thresh_data[slug]["chosen_tau"]
        spec_floor = thresh_data[slug]["spec_floor"]

        ax.plot(df_sw["threshold"], df_sw["Recall"], color="#DC2626", linewidth=2.2, label="Recall (Độ nhạy)")
        ax.plot(df_sw["threshold"], df_sw["Specificity"], color="#0F4C81", linewidth=2.2, label="Specificity (Độ đặc hiệu)")
        ax.plot(df_sw["threshold"], df_sw["Precision"], color="#059669", linewidth=1.8, linestyle="--", label="Precision")
        ax.plot(df_sw["threshold"], df_sw["F2-Score"], color="#D97706", linewidth=2.0, linestyle="-.", label="F2-Score")
        ax.axhline(spec_floor, color="#64748B", linestyle=":", linewidth=1.3, label=f"Sàn Specificity ({spec_floor:.2f})")
        ax.axvline(0.50, color="#94A3B8", linestyle="--", linewidth=1.3, label="Ngưỡng mặc định (0.50)")
        ax.axvline(tau_star, color="#B91C1C", linestyle="-", linewidth=2.0, label=f"Ngưỡng chọn OOF (tau*={tau_star:.2f})")

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Ngưỡng phân loại (tau)")
        ax.set_ylabel("Giá trị chỉ số")
        ax.set_xlim(0.10, 0.90)
        ax.set_ylim(0.20, 1.03)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="lower left", fontsize=8.0)

    plt.suptitle("Phân tích đánh đổi Threshold (Recall, Specificity, Precision, F2) trên OOF Train", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "threshold_tradeoff_oof.png", dpi=300)
    plt.close()

    # Chart 3: Prior Shift Curve (CDC 50/50 vs Real-World Prevalence ~14% / 10%)
    p_grid = np.linspace(0.01, 0.99, 100)
    p_real_14 = [bayes_prior_shift_prob(p, 0.50, 0.14) for p in p_grid]
    p_real_10 = [bayes_prior_shift_prob(p, 0.50, 0.10) for p in p_grid]
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
    ax.plot(p_grid, p_grid, "k--", alpha=0.55, label="Nếu tỷ lệ dân số = 50% (như tập train CDC 50/50)")
    ax.plot(p_grid, p_real_14, color="#0F4C81", linewidth=2.3, label="Xác suất hậu nghiệm nếu tỷ lệ cộng đồng = 14% (BRFSS Mỹ)")
    ax.plot(p_grid, p_real_10, color="#DC2626", linewidth=2.0, linestyle="-.", label="Xác suất hậu nghiệm nếu tỷ lệ cộng đồng = 10%")
    for p_mark in [0.50, 0.75, 0.90]:
        y_mark = bayes_prior_shift_prob(p_mark, 0.50, 0.14)
        ax.scatter([p_mark], [y_mark], color="#0F4C81", s=55, zorder=4)
        ax.annotate(f"({p_mark:.2f} -> {y_mark*100:.1f}%)", (p_mark, y_mark), xytext=(6, -12), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#0F4C81")
    ax.set_title("Ảnh hưởng của CDC cân bằng 50/50 lên diễn giải xác suất cộng đồng (Bayes Prior Shift)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Xác suất đầu ra của mô hình trên tập CDC 50/50")
    ax.set_ylabel("Xác suất mắc bệnh thực tế ước lượng sau hiệu chỉnh prior")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "cdc_prior_shift_analysis.png", dpi=300)
    plt.close()


def run_calibration_threshold_and_final_test():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_TABLES_DIR / "model_selection_best_configs.json", "r", encoding="utf-8") as f:
        best_cfgs = json.load(f)

    print("-" * 100)
    print("NHIỆM VỤ 7: HIỆU CHỈNH XÁC SUẤT, TỐI ƯU NGƯỠNG OOF & ĐÁNH GIÁ CUỐI TRÊN TEST ĐỘC LẬP")
    print("-" * 100)

    specs = [
        ("Dataset1_EarlyStage", load_and_split_early_stage, 0.85, "early_stage_final_calibrated.joblib", "early_stage_best_model.joblib"),
        ("Dataset2_CDC", load_and_split_cdc_survey, 0.60, "cdc_final_calibrated.joblib", "cdc_best_model.joblib"),
    ]

    cal_tables = []
    cal_plot_data = {}
    thresh_plot_data = {}
    final_test_rows = []
    export_cfg = {}

    # ------------------------------------------------------------------
    # GIAI ĐOẠN 1: CHỈ DÙNG OOF TRÊN X_TRAIN ĐỂ KHÓA CALIBRATION & THRESHOLD
    # ------------------------------------------------------------------
    locked_decisions = {}
    splits_cache = {}
    for slug, loader, spec_floor, final_model_file, prev_best_file in specs:
        X_tr, X_te, y_tr, y_te, g_tr, _, _ = loader()
        splits_cache[slug] = (X_tr, X_te, y_tr, y_te, g_tr, final_model_file, prev_best_file)

        oof_probs, cal_df = generate_oof_calibration_predictions(slug, X_tr, y_tr, g_tr, best_cfgs)
        cal_tables.append(cal_df)
        chosen_cal, cal_reason = select_calibration_from_oof(cal_df, slug)

        p_oof_chosen = oof_probs[chosen_cal]
        df_sweep, strategies, chosen_tau, tau_reason = analyze_and_select_threshold_oof(
            y_tr, p_oof_chosen, slug, spec_floor=spec_floor
        )
        df_sweep.to_csv(RESULTS_TABLES_DIR / f"{slug}_threshold_sweep_oof.csv", index=False, encoding="utf-8-sig")

        cal_plot_data[slug] = {"y_train": y_tr, "oof_probs": oof_probs}
        thresh_plot_data[slug] = {"sweep": df_sweep, "chosen_tau": chosen_tau, "spec_floor": spec_floor}
        locked_decisions[slug] = {
            "chosen_calibration": chosen_cal,
            "calibration_reason": cal_reason,
            "chosen_threshold": chosen_tau,
            "threshold_reason": tau_reason,
            "oof_strategies": strategies,
            "cal_oof_table": cal_df.to_dict(orient="records"),
        }

        print(f"\n[GIAI ĐOẠN 1 — OOF TRAIN ONLY | {slug}]")
        print(cal_df[["Phương pháp hiệu chỉnh", "OOF_Brier", "OOF_LogLoss", "OOF_ECE", "OOF_ROC-AUC", "OOF_Recall@0.50", "OOF_Spec@0.50"]].to_string(index=False))
        print(f"  => Khóa Calibration: {chosen_cal} | {cal_reason}")
        print(f"  => Khóa Threshold  : tau* = {chosen_tau:.2f} | {tau_reason}")

    df_cal_all = pd.concat(cal_tables, ignore_index=True)
    df_cal_all.to_csv(RESULTS_TABLES_DIR / "calibration_oof_comparison.csv", index=False, encoding="utf-8-sig")
    plot_calibration_and_threshold_charts(cal_plot_data, thresh_plot_data, best_cfgs)

    # ------------------------------------------------------------------
    # GIAI ĐOẠN 2: ĐÃ KHÓA MỌI LỰA CHỌN -> HUẤN LUYỆN TRÊN X_TRAIN & ĐÁNH GIÁ 1 LẦN TRÊN TEST
    # ------------------------------------------------------------------
    print("\n" + "-" * 100)
    print("[GIAI ĐOẠN 2 — ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST ĐỘC LẬP SAU KHI ĐÃ KHÓA MỌI LỰA CHỌN]")
    print("-" * 100)

    for slug, _, _, _, _ in specs:
        X_tr, X_te, y_tr, y_te, g_tr, final_model_file, prev_best_file = splits_cache[slug]
        dec = locked_decisions[slug]
        chosen_cal = dec["chosen_calibration"]
        chosen_tau = dec["chosen_threshold"]
        model_label = best_cfgs[slug]["official_selected_model"]

        # 1. Tham chiếu mô hình trước tối ưu (Stacking Baseline @ 0.50) để đối chiếu Trước vs Sau
        prev_est = joblib.load(MODELS_DIR / prev_best_file)
        p_prev_te = prev_est.predict_proba(X_te)[:, list(prev_est.classes_).index(1)]
        m_prev_te = evaluate_at_threshold(y_te, p_prev_te, 0.50)

        # 2. Huấn luyện mô hình cuối đã khóa (model + calibration) trên 100% X_train và lưu đĩa
        final_est = fit_locked_final_model(slug, chosen_cal, X_tr, y_tr, g_tr, best_cfgs)
        joblib.dump(final_est, MODELS_DIR / final_model_file)

        p_final_te = final_est.predict_proba(X_te)[:, list(final_est.classes_).index(1)]
        m_final_050 = evaluate_at_threshold(y_te, p_final_te, 0.50)
        m_final_star = evaluate_at_threshold(y_te, p_final_te, chosen_tau)

        for tag, res in [
            ("Baseline Stacking (tau=0.50)", m_prev_te),
            (f"{model_label} + {chosen_cal} (tau=0.50)", m_final_050),
            (f"{model_label} + {chosen_cal} (tau*={chosen_tau:.2f})", m_final_star),
        ]:
            final_test_rows.append({"Dataset": slug, "Cấu hình đánh giá (Test)": tag, **res})
            print(
                f"  [{slug}] {tag:56s} | Acc={res['Accuracy']*100:5.2f}% | Prec={res['Precision']*100:5.2f}% | "
                f"Rec={res['Recall']*100:5.2f}% | Spec={res['Specificity']*100:5.2f}% | "
                f"F1={res['F1-Score']:.4f} | F2={res['F2-Score']:.4f} | AUC={res['ROC-AUC']:.4f} | "
                f"Brier={res['Brier']:.4f} | FN={res['FN']}, FP={res['FP']}"
            )

        export_cfg[slug] = {
            "official_model": model_label,
            "final_model_file": final_model_file,
            "chosen_calibration": chosen_cal,
            "calibration_reason": dec["calibration_reason"],
            "chosen_threshold": chosen_tau,
            "threshold_reason": dec["threshold_reason"],
            "oof_strategies": dec["oof_strategies"],
            "final_test_baseline_0.50": m_prev_te,
            "final_test_locked_0.50": m_final_050,
            "final_test_locked_tau_star": m_final_star,
        }

    # Bảng quy đổi Prior Shift cho CDC 50/50 -> quần thể cộng đồng 14%
    prior_shift_table = {
        f"p_model={p:.2f}": {
            "p_real_prev_14pct": round(bayes_prior_shift_prob(p, 0.50, 0.14), 4),
            "p_real_prev_10pct": round(bayes_prior_shift_prob(p, 0.50, 0.10), 4),
        }
        for p in [0.20, 0.35, 0.50, 0.65, 0.75, 0.90]
    }
    export_cfg["cdc_prior_shift_illustration"] = prior_shift_table
    m_uci_sel = best_cfgs["Dataset1_EarlyStage"]["official_selected_model"]
    m_cdc_sel = best_cfgs["Dataset2_CDC"]["official_selected_model"]
    export_cfg["test_reuse_disclosure"] = (
        f"Mô hình chính thức ({m_uci_sel}, {m_cdc_sel}), phương pháp hiệu chỉnh và ngưỡng tau* "
        "đều được chọn 100% từ OOF/CV5 trên X_train (0% dùng Test). Tuy nhiên, tập Test này từng được "
        "xem kết quả của 8 mô hình baseline ở giai đoạn đầu dự án; vì vậy theo chuẩn khoa học, kết quả "
        "Test cuối cùng nên được bổ sung kiểm định ngoài (External Validation / Prospective Cohort) trước khi triển khai lâm sàng."
    )

    df_final_test = pd.DataFrame(final_test_rows)
    df_final_test.to_csv(RESULTS_TABLES_DIR / "final_test_evaluation_summary.csv", index=False, encoding="utf-8-sig")
    with open(RESULTS_TABLES_DIR / "final_threshold_calibration_config.json", "w", encoding="utf-8") as f:
        json.dump(export_cfg, f, ensure_ascii=False, indent=2)

    print("\n[V] Đã xuất đầy đủ bảng OOF, bảng Test cuối, 3 biểu đồ 300 DPI & 2 mô hình cuối đã khóa!")
    print("-" * 100)


if __name__ == "__main__":
    run_calibration_threshold_and_final_test()
