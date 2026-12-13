"""
Nhiệm vụ 4: Kiểm toán bổ sung quy trình Probability Calibration (Raw / Platt / Isotonic)
và xuất dữ liệu chi tiết theo từng bin đều (uniform 10 bins) khớp 1-1 với công thức ECE.

Nguyên tắc bất biến:
- CHỈ sử dụng X_train (0% dùng tập Test).
- KHÔNG ghi đè các mô hình .joblib và KHÔNG ghi đè bảng kết quả thực nghiệm gốc.
- Đối chiếu khớp với calibration_oof_comparison.csv đã lưu để xác minh khả năng tái lập.

Chạy trực tiếp: python -m src.calibration_threshold_audit
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.calibration_threshold import (
    expected_calibration_error,
    generate_oof_calibration_predictions,
)
from src.config import RANDOM_STATE, RESULTS_CHARTS_DIR, RESULTS_TABLES_DIR
from src.data_loader import (
    build_inner_group_cv_splits,
    count_feature_overlap,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)


def compute_uniform_bin_stats(slug: str, label: str, method: str, y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Tính thống kê từng bin đều trên [0, 1] khớp 100% định nghĩa ECE."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    n = len(y_t)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_p >= lo) & (y_p <= hi if i == n_bins - 1 else y_p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(y_p[mask]))
            frac_pos = float(np.mean(y_t[mask]))
            gap = abs(frac_pos - mean_p)
            ece_contrib = (cnt / n) * gap
        else:
            mean_p = np.nan
            frac_pos = np.nan
            gap = np.nan
            ece_contrib = 0.0
        rows.append({
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Phương pháp hiệu chỉnh": method,
            "Bin": i + 1,
            "Bin_Range": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
            "Bin_Count": cnt,
            "Bin_Weight": round(cnt / n, 4),
            "Mean_Predicted_Prob": round(mean_p, 4) if not np.isnan(mean_p) else np.nan,
            "Fraction_of_Positives": round(frac_pos, 4) if not np.isnan(frac_pos) else np.nan,
            "Abs_Gap": round(gap, 4) if not np.isnan(gap) else np.nan,
            "ECE_Contribution": round(ece_contrib, 5),
        })
    return pd.DataFrame(rows)


def audit_calibration_splits(slug: str, label: str, X_train, y_train, train_groups) -> pd.DataFrame:
    """Kiểm toán từng outer fold (1..5) và inner fold (1..3) của quy trình hiệu chuẩn."""
    outer_splits = build_inner_group_cv_splits(X_train, y_train, train_groups, n_splits=5, random_state=RANDOM_STATE)
    rows = []
    for out_f, (tr_i, va_i) in enumerate(outer_splits, start=1):
        X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
        X_f_va, g_f_va = X_train.iloc[va_i], train_groups[va_i]
        out_g_ov = len(set(g_f_tr) & set(g_f_va))
        out_x_ov = count_feature_overlap(X_f_tr, X_f_va)
        assert out_g_ov == 0 and out_x_ov == 0

        inner_splits = build_inner_group_cv_splits(X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=RANDOM_STATE)
        outer_va_set = set(va_i)
        outer_tr_arr = np.asarray(tr_i)
        for in_f, (itr, iva) in enumerate(inner_splits, start=1):
            in_g_ov = len(set(g_f_tr[itr]) & set(g_f_tr[iva]))
            in_x_ov = count_feature_overlap(X_f_tr.iloc[itr], X_f_tr.iloc[iva])
            disjoint = (
                set(outer_tr_arr[itr]).isdisjoint(outer_va_set)
                and set(outer_tr_arr[iva]).isdisjoint(outer_va_set)
            )
            assert in_g_ov == 0 and in_x_ov == 0 and disjoint
            rows.append({
                "Dataset": slug,
                "Tên bộ dữ liệu": label,
                "Level": "Inner (fit base / fit calibrator)",
                "Outer_Fold": out_f,
                "Inner_Fold": in_f,
                "n_fit_base": int(len(itr)),
                "n_fit_calibrator": int(len(iva)),
                "n_outer_eval": int(len(va_i)),
                "group_overlap": int(in_g_ov),
                "x_overlap": int(in_x_ov),
                "outer_eval_disjoint": bool(disjoint),
            })
        rows.append({
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Level": "Outer (đánh giá OOF ngoài mẫu)",
            "Outer_Fold": out_f,
            "Inner_Fold": 0,
            "n_fit_base": int(len(tr_i)),
            "n_fit_calibrator": int(len(tr_i)),
            "n_outer_eval": int(len(va_i)),
            "group_overlap": int(out_g_ov),
            "x_overlap": int(out_x_ov),
            "outer_eval_disjoint": True,
        })
    return pd.DataFrame(rows)


def plot_reliability_and_bins(df_bins: pd.DataFrame, cal_oof_df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2), dpi=300)
    styles = {
        "Raw (Uncalibrated)": ("#0F4C81", "o", "-"),
        "Platt Scaling (Sigmoid)": ("#059669", "s", "--"),
        "Isotonic Regression": ("#D97706", "^", ":"),
    }
    for col_i, (slug, title) in enumerate([
        ("Dataset1_EarlyStage", "Early Stage UCI — OOF (n=416, uniform 10 bins)"),
        ("Dataset2_CDC", "CDC BRFSS 2015 — OOF (n=56.552, uniform 10 bins)"),
    ]):
        # Top row: Reliability Diagram (uniform 10 bins aligned with ECE)
        ax_t = axes[0, col_i]
        ax_t.plot([0, 1], [0, 1], "k--", alpha=0.55, linewidth=1.2, label="Lý tưởng (y = x)")
        sub_c = cal_oof_df[cal_oof_df["Dataset"] == slug].set_index("Phương pháp hiệu chỉnh")
        for m_name, (col_c, mk, ls) in styles.items():
            sb = df_bins[(df_bins["Dataset"] == slug) & (df_bins["Phương pháp hiệu chỉnh"] == m_name)].dropna(subset=["Mean_Predicted_Prob"])
            brier = float(sub_c.loc[m_name, "OOF_Brier"])
            ece = float(sub_c.loc[m_name, "OOF_ECE"])
            auc = float(sub_c.loc[m_name, "OOF_ROC-AUC"])
            ax_t.plot(
                sb["Mean_Predicted_Prob"], sb["Fraction_of_Positives"],
                color=col_c, marker=mk, linestyle=ls, linewidth=2.0,
                label=f"{m_name}\n(Brier={brier:.4f}, ECE={ece:.4f}, AUC={auc:.4f})",
            )
        ax_t.set_title(f"{title}\nReliability Diagram (khớp 1-1 định nghĩa ECE)", fontsize=10.0, fontweight="bold")
        ax_t.set_xlabel("Xác suất dự đoán trung bình trong bin")
        ax_t.set_ylabel("Tỷ lệ dương thực tế trong bin")
        ax_t.set_xlim(-0.02, 1.02)
        ax_t.set_ylim(-0.02, 1.02)
        ax_t.grid(True, linestyle=":", alpha=0.65)
        ax_t.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

        # Bottom row: Bin sample count distribution
        ax_b = axes[1, col_i]
        x = np.arange(1, 11)
        w = 0.27
        for j, (m_name, (col_c, _, _)) in enumerate(styles.items()):
            sb = df_bins[(df_bins["Dataset"] == slug) & (df_bins["Phương pháp hiệu chỉnh"] == m_name)].sort_values("Bin")
            ax_b.bar(x + (j - 1) * w, sb["Bin_Count"], w, color=col_c, alpha=0.85, label=m_name)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels([f"{i/10:.1f}–{(i+1)/10:.1f}" for i in range(10)], rotation=25, ha="right", fontsize=8.0)
        ax_b.set_xlabel("Khoảng xác suất (uniform 10 bins)")
        ax_b.set_ylabel("Số mẫu OOF trong bin")
        ax_b.set_title(f"{title} — Phân bố số mẫu theo bin", fontsize=9.8, fontweight="bold")
        ax_b.grid(axis="y", linestyle=":", alpha=0.65)
        ax_b.legend(loc="upper center", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    plt.suptitle("Reliability Diagram (uniform 10 bins) & Phân bố số mẫu OOF của 3 phương pháp Calibration (0% Test)", fontsize=12.2, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_calibration_audit():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_TABLES_DIR / "model_selection_best_configs.json", "r", encoding="utf-8") as f:
        best_cfgs = json.load(f)
    saved_cal = pd.read_csv(RESULTS_TABLES_DIR / "calibration_oof_comparison.csv")

    print("-" * 90)
    print("NHIỆM VỤ 4: KIỂM TOÁN QUY TRÌNH CALIBRATION & THỐNG KÊ BIN ĐỀU (0% TEST)")
    print("-" * 90)

    bin_frames = []
    audit_frames = []
    for slug, label, loader in [
        ("Dataset1_EarlyStage", "Early Stage UCI", load_and_split_early_stage),
        ("Dataset2_CDC", "CDC BRFSS 2015", load_and_split_cdc_survey),
    ]:
        X_tr, _, y_tr, _, g_tr, _, _ = loader()
        audit_frames.append(audit_calibration_splits(slug, label, X_tr, y_tr, g_tr))
        oof_probs, regen_cal = generate_oof_calibration_predictions(slug, X_tr, y_tr, g_tr, best_cfgs)

        # Kiểm chứng tái lập khớp bảng calibration_oof_comparison.csv gốc
        ref = saved_cal[saved_cal["Dataset"] == slug].set_index("Phương pháp hiệu chỉnh")
        for _, r in regen_cal.iterrows():
            m_name = r["Phương pháp hiệu chỉnh"]
            assert abs(float(r["OOF_Brier"]) - float(ref.loc[m_name, "OOF_Brier"])) <= 1e-4, f"{slug}-{m_name}: Brier lệch!"
            assert abs(float(r["OOF_ECE"]) - float(ref.loc[m_name, "OOF_ECE"])) <= 1e-4, f"{slug}-{m_name}: ECE lệch!"
            assert abs(float(r["OOF_ROC-AUC"]) - float(ref.loc[m_name, "OOF_ROC-AUC"])) <= 1e-4, f"{slug}-{m_name}: AUC lệch!"

        for m_name, p_oof in oof_probs.items():
            b_df = compute_uniform_bin_stats(slug, label, m_name, y_tr, p_oof, n_bins=10)
            ece_sum = float(b_df["ECE_Contribution"].sum())
            ece_ref = float(expected_calibration_error(y_tr, p_oof, n_bins=10))
            assert abs(ece_sum - ece_ref) < 5e-4
            bin_frames.append(b_df)
        print(f"  [OK] {slug}: tái lập khớp 100% calibration_oof_comparison.csv & tính đủ 30 bin (3 phương pháp × 10 bins).")

    df_bins = pd.concat(bin_frames, ignore_index=True)
    df_audit = pd.concat(audit_frames, ignore_index=True)
    df_bins.to_csv(RESULTS_TABLES_DIR / "calibration_reliability_bins_oof.csv", index=False, encoding="utf-8-sig")
    df_audit.to_csv(RESULTS_TABLES_DIR / "calibration_audit_folds.csv", index=False, encoding="utf-8-sig")

    plot_reliability_and_bins(df_bins, saved_cal, RESULTS_CHARTS_DIR / "calibration_reliability_and_bins_oof.png")
    print("[V] Đã xuất calibration_reliability_bins_oof.csv, calibration_audit_folds.csv & calibration_reliability_and_bins_oof.png")
    print("-" * 90)


if __name__ == "__main__":
    run_calibration_audit()
