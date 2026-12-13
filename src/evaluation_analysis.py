"""
Nhiệm vụ 5: Group Bootstrap 95% CI cho mô hình chính thức đã khóa & phân tích theo nhóm tuổi/giới tính.

Nguyên tắc bất biến:
- CHỈ thực hiện inference bằng 2 mô hình XGBoost Tuned chính thức đã khóa (0% huấn luyện lại).
- Đối chiếu khớp chính xác Confusion Matrix & các chỉ số chính thức trước khi chạy Bootstrap.
- Lấy mẫu có hoàn lại theo NHÓM vector X (không phải mã định danh bệnh nhân), giữ nguyên toàn bộ
  bản ghi và nhãn thuộc nhóm được lấy mẫu.
- Không thay thế chỉ số không xác định thành 0 khi mẫu số bằng 0.
- KHÔNG ghi đè bất kỳ file mô hình hoặc bảng kết quả gốc/Nhiệm vụ 1–4.1 nào.

Chạy trực tiếp: python -m src.evaluation_analysis
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

from src.calibration_threshold import expected_calibration_error
from src.config import (
    CDC_FEATURES,
    EARLY_STAGE_FEATURES,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_CHARTS_DIR,
    RESULTS_TABLES_DIR,
)
from src.data_loader import (
    build_feature_group_ids,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)

N_BOOTSTRAP = 2000
WIDE_CI_THRESHOLD = 0.20  # Quy ước đánh dấu khoảng tin cậy rộng để diễn giải cẩn trọng


def _exact_weighted_roc_auc(y_true: np.ndarray, y_prob: np.ndarray, sample_weight: np.ndarray) -> float:
    """Tính ROC-AUC chính xác có trọng số nhóm bằng sklearn.metrics.roc_auc_score."""
    return float(roc_auc_score(y_true, y_prob, sample_weight=sample_weight))


def _fast_weighted_ece(
    bin_idx: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Tính ECE 10 bin đều chính xác với sample_weight nhóm (tương đương nhân bản dòng theo bội số nhóm)."""
    total_w = float(sample_weight.sum())
    if total_w <= 0:
        return np.nan
    w_cnt = np.bincount(bin_idx, weights=sample_weight, minlength=n_bins)
    w_y = np.bincount(bin_idx, weights=sample_weight * y_true, minlength=n_bins)
    w_p = np.bincount(bin_idx, weights=sample_weight * y_prob, minlength=n_bins)
    nz = w_cnt > 0
    return float(np.sum(np.abs(w_y[nz] - w_p[nz])) / total_w)


def _compute_point_metrics(y_t: np.ndarray, p_t: np.ndarray, tau: float) -> dict:
    yp = (p_t >= tau).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_t, yp, labels=[0, 1]).ravel())
    p_cnt = tp + fn
    n_cnt = tn + fp
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Accuracy": float(accuracy_score(y_t, yp)),
        "Precision": float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan,
        "Recall": float(tp / p_cnt) if p_cnt > 0 else np.nan,
        "Specificity": float(tn / n_cnt) if n_cnt > 0 else np.nan,
        "F1-Score": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else np.nan,
        "F2-Score": float(5 * tp / (5 * tp + 4 * fn + fp)) if (5 * tp + 4 * fn + fp) > 0 else np.nan,
        "ROC-AUC": float(roc_auc_score(y_t, p_t)) if (p_cnt > 0 and n_cnt > 0) else np.nan,
        "Brier": float(brier_score_loss(y_t, p_t)),
        "ECE": float(expected_calibration_error(y_t, p_t, n_bins=10)),
    }


def group_bootstrap_overall(
    slug: str,
    label: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    group_ids: np.ndarray,
    tau: float,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Thực hiện Group Bootstrap n_boot lần (lấy mẫu có hoàn lại theo nhóm vector X)."""
    y_t = np.asarray(y_true, dtype=int)
    p_t = np.asarray(y_prob, dtype=float)
    pred = (p_t >= tau).astype(int)

    uniq_g, inv_idx = np.unique(group_ids, return_inverse=True)
    n_groups = len(uniq_g)

    # Tiền tổng hợp theo từng nhóm cho tốc độ & chính xác tuyệt đối
    g_n = np.bincount(inv_idx, minlength=n_groups).astype(float)
    g_tp = np.bincount(inv_idx, weights=((y_t == 1) & (pred == 1)).astype(float), minlength=n_groups)
    g_tn = np.bincount(inv_idx, weights=((y_t == 0) & (pred == 0)).astype(float), minlength=n_groups)
    g_fp = np.bincount(inv_idx, weights=((y_t == 0) & (pred == 1)).astype(float), minlength=n_groups)
    g_fn = np.bincount(inv_idx, weights=((y_t == 1) & (pred == 0)).astype(float), minlength=n_groups)
    g_se = np.bincount(inv_idx, weights=(p_t - y_t) ** 2, minlength=n_groups)

    # Precompute bin index (uniform 10 bins matching expected_calibration_error)
    edges = np.linspace(0.0, 1.0, 11)
    bin_idx = np.clip(np.digitize(p_t, edges[1:-1], right=False), 0, 9)

    obs = _compute_point_metrics(y_t, p_t, tau)
    metric_names = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "F2-Score", "ROC-AUC", "Brier", "ECE"]
    samples = {m: [] for m in metric_names}
    invalid_cnt = {m: 0 for m in metric_names}
    invalid_reason = {
        "Accuracy": "n=0",
        "Precision": "TP+FP=0",
        "Recall": "P=TP+FN=0",
        "Specificity": "N=TN+FP=0",
        "F1-Score": "2TP+FP+FN=0",
        "F2-Score": "5TP+4FN+FP=0",
        "ROC-AUC": "Chỉ có 1 lớp (P=0 hoặc N=0)",
        "Brier": "n=0",
        "ECE": "n=0",
    }

    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        drawn_g = rng.integers(0, n_groups, size=n_groups)
        g_mult = np.bincount(drawn_g, minlength=n_groups).astype(float)

        tot = float(np.dot(g_mult, g_n))
        tp = float(np.dot(g_mult, g_tp))
        tn = float(np.dot(g_mult, g_tn))
        fp = float(np.dot(g_mult, g_fp))
        fn = float(np.dot(g_mult, g_fn))
        se = float(np.dot(g_mult, g_se))
        p_cnt = tp + fn
        n_cnt = tn + fp

        if tot > 0:
            samples["Accuracy"].append((tp + tn) / tot)
            samples["Brier"].append(se / tot)
            sw = g_mult[inv_idx]
            samples["ECE"].append(_fast_weighted_ece(bin_idx, y_t, p_t, sw, n_bins=10))
        else:
            invalid_cnt["Accuracy"] += 1
            invalid_cnt["Brier"] += 1
            invalid_cnt["ECE"] += 1

        if (tp + fp) > 0:
            samples["Precision"].append(tp / (tp + fp))
        else:
            invalid_cnt["Precision"] += 1

        if p_cnt > 0:
            samples["Recall"].append(tp / p_cnt)
        else:
            invalid_cnt["Recall"] += 1

        if n_cnt > 0:
            samples["Specificity"].append(tn / n_cnt)
        else:
            invalid_cnt["Specificity"] += 1

        if (2 * tp + fp + fn) > 0:
            samples["F1-Score"].append((2 * tp) / (2 * tp + fp + fn))
        else:
            invalid_cnt["F1-Score"] += 1

        if (5 * tp + 4 * fn + fp) > 0:
            samples["F2-Score"].append((5 * tp) / (5 * tp + 4 * fn + fp))
        else:
            invalid_cnt["F2-Score"] += 1

        if p_cnt > 0 and n_cnt > 0:
            sw = g_mult[inv_idx]
            nz = sw > 0
            samples["ROC-AUC"].append(_exact_weighted_roc_auc(y_t[nz], p_t[nz], sw[nz]))
        else:
            invalid_cnt["ROC-AUC"] += 1

    rows = []
    for m in metric_names:
        arr = np.asarray(samples[m], dtype=float)
        if len(arr) > 0:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ci_w = float(hi - lo)
            lo_r, hi_r, w_r = round(float(lo), 4), round(float(hi), 4), round(ci_w, 4)
        else:
            lo_r, hi_r, w_r = np.nan, np.nan, np.nan
        rows.append({
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Ngưỡng τ*": tau,
            "Chỉ số": m,
            "Giá trị quan sát": round(float(obs[m]), 4) if not np.isnan(obs[m]) else np.nan,
            "CI95_Lower": lo_r,
            "CI95_Upper": hi_r,
            "CI95_Width": w_r,
            "n_rows": int(len(y_t)),
            "n_groups_X": int(n_groups),
            "n_bootstrap_total": int(n_boot),
            "n_valid": int(len(arr)),
            "n_invalid": int(invalid_cnt[m]),
            "Lý do không hợp lệ": invalid_reason[m] if invalid_cnt[m] > 0 else "-",
            "seed": int(seed),
        })
    return pd.DataFrame(rows)


def group_bootstrap_subgroups(
    slug: str,
    label: str,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    probs: np.ndarray,
    group_ids: np.ndarray,
    tau: float,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Tính Group Bootstrap 95% CI cho Recall và Specificity của từng nhóm tuổi/giới tính."""
    df = X_te.copy()
    df["_y"] = y_te.to_numpy(dtype=int)
    df["_p"] = np.asarray(probs, dtype=float)
    df["_pred"] = (df["_p"] >= tau).astype(int)
    df["_gid"] = group_ids

    if slug == "Dataset1_EarlyStage":
        df["_gender_grp"] = df["Gender"].map({"Female": "Nữ (Female)", "Male": "Nam (Male)"})
        df["_age_grp"] = pd.cut(df["Age"], bins=[0, 39, 55, 120], labels=["< 40 tuổi", "40–55 tuổi", "> 55 tuổi"])
        group_specs = [("Giới tính", "_gender_grp"), ("Nhóm tuổi", "_age_grp")]
    else:
        df["_gender_grp"] = df["Sex"].map({0: "Nữ (Sex=0)", 1: "Nam (Sex=1)"})
        df["_age_grp"] = pd.cut(
            df["Age"],
            bins=[0, 5, 8, 11, 14],
            labels=["18–44 tuổi (1–5)", "45–59 tuổi (6–8)", "60–74 tuổi (9–11)", "≥ 75 tuổi (12–13)"],
        )
        group_specs = [("Giới tính", "_gender_grp"), ("Nhóm tuổi", "_age_grp")]

    rng = np.random.default_rng(seed)
    rows = []
    for axis_name, col_grp in group_specs:
        for grp_val, sub in df.groupby(col_grp, observed=False):
            if len(sub) == 0:
                continue
            yt = sub["_y"].to_numpy(dtype=int)
            yp = sub["_pred"].to_numpy(dtype=int)
            gids = sub["_gid"].to_numpy()

            tn, fp, fn, tp = (int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel())
            p_cnt = tp + fn
            n_cnt = tn + fp
            obs_rec = float(tp / p_cnt) if p_cnt > 0 else np.nan
            obs_spec = float(tn / n_cnt) if n_cnt > 0 else np.nan

            uniq_g, inv_idx = np.unique(gids, return_inverse=True)
            n_g = len(uniq_g)
            g_tp = np.bincount(inv_idx, weights=((yt == 1) & (yp == 1)).astype(float), minlength=n_g)
            g_tn = np.bincount(inv_idx, weights=((yt == 0) & (yp == 0)).astype(float), minlength=n_g)
            g_fp = np.bincount(inv_idx, weights=((yt == 0) & (yp == 1)).astype(float), minlength=n_g)
            g_fn = np.bincount(inv_idx, weights=((yt == 1) & (yp == 0)).astype(float), minlength=n_g)

            rec_b, spec_b = [], []
            rec_inv, spec_inv = 0, 0
            for _ in range(n_boot):
                drawn = rng.integers(0, n_g, size=n_g)
                mult = np.bincount(drawn, minlength=n_g).astype(float)
                tp_b = float(np.dot(mult, g_tp))
                tn_b = float(np.dot(mult, g_tn))
                fp_b = float(np.dot(mult, g_fp))
                fn_b = float(np.dot(mult, g_fn))
                if (tp_b + fn_b) > 0:
                    rec_b.append(tp_b / (tp_b + fn_b))
                else:
                    rec_inv += 1
                if (tn_b + fp_b) > 0:
                    spec_b.append(tn_b / (tn_b + fp_b))
                else:
                    spec_inv += 1

            def _ci_stats(arr, obs_v, denom):
                if denom == 0 or len(arr) == 0:
                    return np.nan, np.nan, np.nan, "Không xác định (N/A, mẫu số=0)"
                lo, hi = np.percentile(arr, [2.5, 97.5])
                w = float(hi - lo)
                flags = []
                if denom < 30:
                    flags.append(f"mẫu số nhỏ ({denom}<30)")
                if w == 0.0 and denom < 30:
                    flags.append("Bootstrap suy biến (0 biến thiên ở mẫu rất nhỏ)")
                elif w == 0.0:
                    flags.append("CI suy biến (biến thiên = 0)")
                elif w > WIDE_CI_THRESHOLD:
                    flags.append(f"CI rộng ({w:.2f}>{WIDE_CI_THRESHOLD:.2f})")
                flag_txt = "Cẩn trọng: " + ", ".join(flags) if flags else "Ổn định tương đối (không phải bảo đảm tuyệt đối)"
                return round(float(lo), 4), round(float(hi), 4), round(w, 4), flag_txt

            r_lo, r_hi, r_w, r_flag = _ci_stats(rec_b, obs_rec, p_cnt)
            s_lo, s_hi, s_w, s_flag = _ci_stats(spec_b, obs_spec, n_cnt)

            rows.append({
                "Dataset": slug,
                "Tên bộ dữ liệu": label,
                "Phân nhóm": axis_name,
                "Nhóm phụ": str(grp_val),
                "n": int(len(sub)),
                "n_groups_X": int(n_g),
                "Số dương (P)": p_cnt,
                "Số âm (N)": n_cnt,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "Recall": round(obs_rec, 4) if not np.isnan(obs_rec) else np.nan,
                "Recall_CI95_Lower": r_lo,
                "Recall_CI95_Upper": r_hi,
                "Recall_CI95_Width": r_w,
                "Recall_n_valid": int(len(rec_b)),
                "Recall_n_invalid": int(rec_inv),
                "Recall_Flag": r_flag,
                "Specificity": round(obs_spec, 4) if not np.isnan(obs_spec) else np.nan,
                "Spec_CI95_Lower": s_lo,
                "Spec_CI95_Upper": s_hi,
                "Spec_CI95_Width": s_w,
                "Spec_n_valid": int(len(spec_b)),
                "Spec_n_invalid": int(spec_inv),
                "Spec_Flag": s_flag,
            })
    return pd.DataFrame(rows)


def compute_subgroup_gaps(df_sub: pd.DataFrame) -> pd.DataFrame:
    """Tính chênh lệch lớn nhất (Max − Min) của Recall và Specificity giữa các nhóm theo từng trục."""
    rows = []
    for (slug, label, axis_name), grp in df_sub.groupby(["Dataset", "Tên bộ dữ liệu", "Phân nhóm"], sort=False):
        r_vals = grp["Recall"].dropna()
        s_vals = grp["Specificity"].dropna()
        r_gap = float(r_vals.max() - r_vals.min()) if len(r_vals) >= 2 else np.nan
        s_gap = float(s_vals.max() - s_vals.min()) if len(s_vals) >= 2 else np.nan
        r_hi_grp = grp.loc[r_vals.idxmax(), "Nhóm phụ"] if len(r_vals) >= 2 else "-"
        r_lo_grp = grp.loc[r_vals.idxmin(), "Nhóm phụ"] if len(r_vals) >= 2 else "-"
        s_hi_grp = grp.loc[s_vals.idxmax(), "Nhóm phụ"] if len(s_vals) >= 2 else "-"
        s_lo_grp = grp.loc[s_vals.idxmin(), "Nhóm phụ"] if len(s_vals) >= 2 else "-"
        rows.append({
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Phân nhóm": axis_name,
            "Recall_Gap_Max_Min": round(r_gap, 4) if not np.isnan(r_gap) else np.nan,
            "Recall_Range": f"{r_lo_grp} -> {r_hi_grp}" if len(r_vals) >= 2 else "-",
            "Spec_Gap_Max_Min": round(s_gap, 4) if not np.isnan(s_gap) else np.nan,
            "Spec_Range": f"{s_lo_grp} -> {s_hi_grp}" if len(s_vals) >= 2 else "-",
            "Lưu ý": "Chỉ là chênh lệch điểm mô tả; không kết luận công bằng/thiên lệch nếu chưa xét CI & cỡ mẫu.",
        })
    return pd.DataFrame(rows)


def plot_forest_overall(df_ci: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=300)
    for ax, (slug, title) in zip(
        axes,
        [
            ("Dataset1_EarlyStage", "Early Stage UCI — XGBoost Tuned (τ*=0.27, Test n=104)"),
            ("Dataset2_CDC", "CDC BRFSS 2015 — XGBoost Tuned (τ*=0.38, Test n=14.140)"),
        ],
    ):
        sub = df_ci[df_ci["Dataset"] == slug].iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        obs = sub["Giá trị quan sát"].to_numpy()
        lo = sub["CI95_Lower"].to_numpy()
        hi = sub["CI95_Upper"].to_numpy()
        err_lo = np.maximum(0.0, obs - lo)
        err_hi = np.maximum(0.0, hi - obs)

        ax.errorbar(obs, y, xerr=[err_lo, err_hi], fmt="o", color="#0F4C81", ecolor="#0284C7", elinewidth=2.2, capsize=4, markersize=7)
        for yi, v, l, h in zip(y, obs, lo, hi):
            ax.text(
                float(v), yi + 0.32, f"{v:.4f} [{l:.4f}, {h:.4f}]",
                va="bottom", ha="center", fontsize=7.2, color="#0F172A",
            )
        ax.set_yticks(y)
        ax.set_yticklabels(sub["Chỉ số"], fontsize=9.0, fontweight="bold")
        ax.set_xlim(-0.04, 1.06)
        ax.set_ylim(-0.6, len(sub) - 0.15)
        ax.set_xlabel("Giá trị quan sát & Khoảng tin cậy 95% (Group Bootstrap 2.000 lần)")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.7)

    plt.suptitle("Forest Plot: Khoảng tin cậy 95% trên tập Test nội bộ (Group Bootstrap theo nhóm X, seed=42)", fontsize=12.0, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_subgroup_ci(df_sub: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=300)
    for ax, (slug, title) in zip(
        axes,
        [
            ("Dataset1_EarlyStage", "Early Stage UCI — Recall & Specificity theo nhóm (CI 95%)"),
            ("Dataset2_CDC", "CDC BRFSS 2015 — Recall & Specificity theo nhóm (CI 95%)"),
        ],
    ):
        sub = df_sub[df_sub["Dataset"] == slug].iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        off = 0.16

        r_obs = sub["Recall"].to_numpy()
        r_lo = np.maximum(0.0, r_obs - sub["Recall_CI95_Lower"].to_numpy())
        r_hi = np.maximum(0.0, sub["Recall_CI95_Upper"].to_numpy() - r_obs)
        ax.errorbar(r_obs, y + off, xerr=[r_lo, r_hi], fmt="o", color="#DC2626", ecolor="#EF4444", capsize=3.5, elinewidth=2.0, label="Recall (95% CI)")

        s_obs = sub["Specificity"].to_numpy()
        s_lo = np.maximum(0.0, s_obs - sub["Spec_CI95_Lower"].to_numpy())
        s_hi = np.maximum(0.0, sub["Spec_CI95_Upper"].to_numpy() - s_obs)
        ax.errorbar(s_obs, y - off, xerr=[s_lo, s_hi], fmt="s", color="#0F4C81", ecolor="#0284C7", capsize=3.5, elinewidth=2.0, label="Specificity (95% CI)")

        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['Nhóm phụ']}\n(P={r['Số dương (P)']}, N={r['Số âm (N)']})" for _, r in sub.iterrows()], fontsize=8.3)
        ax.set_xlim(-0.04, 1.06)
        ax.set_xlabel("Giá trị chỉ số & Khoảng tin cậy 95% (Group Bootstrap)")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.7)
        ax.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#FFFFFF")

    plt.suptitle("Phân tích theo nhóm Giới tính & Tuổi kèm khoảng tin cậy 95% (Group Bootstrap 2.000 lần)", fontsize=12.0, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_evaluation_analysis():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_TABLES_DIR / "final_threshold_calibration_config.json", "r", encoding="utf-8") as f:
        cal_cfg = json.load(f)

    print("-" * 92)
    print("NHIỆM VỤ 5: GROUP BOOTSTRAP 95% CI (2.000 LẦN, SEED=42) & PHÂN TÍCH THEO NHÓM")
    print("-" * 92)

    ci_frames = []
    sub_frames = []
    specs = [
        ("Dataset1_EarlyStage", "Early Stage UCI", load_and_split_early_stage, EARLY_STAGE_FEATURES),
        ("Dataset2_CDC", "CDC BRFSS 2015", load_and_split_cdc_survey, CDC_FEATURES),
    ]

    for slug, label, loader, feat_cols in specs:
        _, X_te, _, y_te, _, _, _ = loader()
        cfg = cal_cfg[slug]
        tau = float(cfg["chosen_threshold"])
        model = joblib.load(MODELS_DIR / cfg["final_model_file"])
        pos_idx = list(model.classes_).index(1)
        probs = model.predict_proba(X_te)[:, pos_idx]
        y_arr = y_te.to_numpy(dtype=int)

        # BẮT BUỘC: Đối chiếu khớp chính xác Confusion Matrix & chỉ số chính thức trước khi Bootstrap
        obs = _compute_point_metrics(y_arr, probs, tau)
        ref = cfg["final_test_locked_tau_star"]
        for k_cm in ["TN", "FP", "FN", "TP"]:
            assert obs[k_cm] == int(ref[k_cm]), f"{slug}: Lệch {k_cm} ({obs[k_cm]} vs {ref[k_cm]})!"
        for k_m in ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "F2-Score", "ROC-AUC", "Brier", "ECE"]:
            assert abs(round(obs[k_m], 4) - float(ref[k_m])) <= 1e-4, f"{slug}: Lệch {k_m} ({obs[k_m]:.4f} vs {ref[k_m]})!"
        print(f"  [OK] {slug}: Khớp chính xác 100% Confusion Matrix (TN={obs['TN']}, FP={obs['FP']}, FN={obs['FN']}, TP={obs['TP']}) & 9 chỉ số chính thức!")

        g_ids = build_feature_group_ids(X_te, feat_cols)
        df_ci = group_bootstrap_overall(slug, label, y_arr, probs, g_ids, tau)
        df_sub = group_bootstrap_subgroups(slug, label, X_te, y_te, probs, g_ids, tau)
        ci_frames.append(df_ci)
        sub_frames.append(df_sub)

        print(f"\n  [{label}] Khoảng tin cậy 95% (n_groups_X = {int(df_ci['n_groups_X'].iloc[0])}):")
        print(df_ci[["Chỉ số", "Giá trị quan sát", "CI95_Lower", "CI95_Upper", "CI95_Width", "n_valid", "n_invalid"]].to_string(index=False))

    df_ci_all = pd.concat(ci_frames, ignore_index=True)
    df_sub_all = pd.concat(sub_frames, ignore_index=True)
    df_gaps = compute_subgroup_gaps(df_sub_all)

    df_ci_all.to_csv(RESULTS_TABLES_DIR / "bootstrap_ci95_overall.csv", index=False, encoding="utf-8-sig")
    df_sub_all.to_csv(RESULTS_TABLES_DIR / "subgroup_bootstrap_ci95.csv", index=False, encoding="utf-8-sig")
    df_gaps.to_csv(RESULTS_TABLES_DIR / "subgroup_gap_summary.csv", index=False, encoding="utf-8-sig")

    plot_forest_overall(df_ci_all, RESULTS_CHARTS_DIR / "bootstrap_forest_plot_overall.png")
    plot_subgroup_ci(df_sub_all, RESULTS_CHARTS_DIR / "subgroup_bootstrap_ci95.png")

    print("\n[V] Đã xuất 3 bảng CSV & 2 biểu đồ Forest Plot 300 DPI!")
    print("-" * 92)


if __name__ == "__main__":
    run_evaluation_analysis()
