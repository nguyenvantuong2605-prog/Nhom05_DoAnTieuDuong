"""
Nhiệm vụ 6: Nâng cấp Explainable AI (SHAP Waterfall Plot, Permutation Importance ±1 Std
& So sánh thứ hạng, So sánh hai hồ sơ A vs B).

Nguyên tắc bất biến:
- Tái sử dụng engine compute_exact_treeshap() hiện có (không cài thêm thư viện shap).
- KHÔNG huấn luyện lại mô hình, KHÔNG thay đổi ngưỡng chính thức (0.27 / 0.38).
- KHÔNG tính lại Permutation Importance trên Test (tận dụng trực tiếp bảng đã lưu).
- KHÔNG ghi đè các file kết quả gốc hoặc bảng Nhiệm vụ 1–5.

Chạy trực tiếp: python -m src.xai_demo_analysis
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

from src.config import (
    CDC_FEATURES,
    EARLY_STAGE_FEATURES,
    RESULTS_CHARTS_DIR,
    RESULTS_TABLES_DIR,
)
from src.explainability_errors import (
    CDC_VI_LABELS,
    UCI_VI_LABELS,
    compute_exact_treeshap,
)


def build_waterfall_data(
    shap_vec: np.ndarray,
    base_val: float,
    feature_names: list[str],
    vi_labels: dict[str, str],
    values_dict: dict,
    top_k: int = 8,
) -> dict:
    """
    Chuẩn bị dữ liệu vẽ SHAP Waterfall Plot chính xác trong không gian log-odds:
    - Bảo toàn tổng cộng tính: base_val + sum(top_k) + other_sum == final_logit
    - Kiểm chứng xác suất tái tạo sigmoid(final_logit).
    """
    s_arr = np.asarray(shap_vec, dtype=float)
    assert len(s_arr) == len(feature_names)
    k = max(1, min(int(top_k), len(feature_names)))

    order = np.argsort(np.abs(s_arr))[::-1]
    top_idx = order[:k]
    rest_idx = order[k:]

    items = []
    for i in top_idx:
        col = feature_names[i]
        short_lbl = vi_labels[col].split("(")[0].strip()
        items.append({
            "feature": col,
            "label": f"{short_lbl} = {values_dict[col]}",
            "shap": float(s_arr[i]),
            "is_other": False,
        })

    other_sum = float(np.sum(s_arr[rest_idx])) if len(rest_idx) > 0 else 0.0
    if len(rest_idx) > 0:
        items.append({
            "feature": "__other__",
            "label": f"Các đặc trưng còn lại ({len(rest_idx)} cột)",
            "shap": other_sum,
            "is_other": True,
        })

    total_shap = float(np.sum(s_arr))
    shown_sum = float(sum(it["shap"] for it in items))
    assert abs(total_shap - shown_sum) < 1e-10, "Tổng Top K + nhóm còn lại không khớp tổng SHAP!"

    final_logit = float(base_val) + total_shap
    prob_sigmoid = float(expit(final_logit))
    return {
        "base_value": float(base_val),
        "items": items,
        "other_count": int(len(rest_idx)),
        "other_sum": other_sum,
        "total_shap": total_shap,
        "final_logit": final_logit,
        "prob_sigmoid": prob_sigmoid,
    }


def plot_shap_waterfall(
    wf_data: dict,
    title: str,
    prob_direct: float | None = None,
    tau: float | None = None,
    figsize: tuple[float, float] = (6.8, 4.1),
):
    """Vẽ SHAP Waterfall Plot ngang (log-odds) từ base value đến final logit -> sigmoid."""
    items = wf_data["items"]
    base_v = wf_data["base_value"]
    final_v = wf_data["final_logit"]

    # Xây dựng từ trên (Base) xuống dưới (Final)
    row_labels = ["Base value (nền)"] + [it["label"] for it in items] + ["Tổng log-odds (Final)"]
    n_rows = len(row_labels)

    starts = np.zeros(n_rows)
    widths = np.zeros(n_rows)
    colors = []

    starts[0] = 0.0
    widths[0] = base_v
    colors.append("#64748B")

    cur = base_v
    for j, it in enumerate(items, start=1):
        val = it["shap"]
        starts[j] = cur
        widths[j] = val
        if it["is_other"]:
            colors.append("#94A3B8")
        else:
            colors.append("#DC2626" if val >= 0 else "#0284C7")
        cur += val

    starts[-1] = 0.0
    widths[-1] = final_v
    colors.append("#0F4C81")

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = np.arange(n_rows)[::-1]
    for y_i, st_x, w_x, col_c in zip(y_pos, starts, widths, colors):
        ax.barh(y_i, w_x, left=st_x, height=0.62, color=col_c, alpha=0.90, edgecolor="#FFFFFF", linewidth=0.6)

    # Connector dashed lines
    cum_x = base_v
    for j in range(len(items) + 1):
        y_top = y_pos[j]
        y_bot = y_pos[j + 1]
        if j > 0:
            cum_x += items[j - 1]["shap"]
        ax.plot([cum_x, cum_x], [y_top - 0.31, y_bot + 0.31], color="#94A3B8", linestyle=":", linewidth=1.0)

    # Determine x-range safely
    all_pts = [0.0, base_v, final_v]
    for st_x, w_x in zip(starts, widths):
        all_pts.extend([st_x, st_x + w_x])
    x_min, x_max = min(all_pts), max(all_pts)
    span = max(x_max - x_min, 0.5)
    ax.set_xlim(x_min - span * 0.22, x_max + span * 0.24)

    for j, (y_i, st_x, w_x) in enumerate(zip(y_pos, starts, widths)):
        end_x = st_x + w_x
        if j == 0 or j == n_rows - 1:
            txt = f"{w_x:+.3f}"
            ha = "left" if w_x >= 0 else "right"
            tx = end_x + span * 0.02 if w_x >= 0 else end_x - span * 0.02
        else:
            txt = f"{w_x:+.3f}"
            ha = "left" if w_x >= 0 else "right"
            tx = end_x + span * 0.02 if w_x >= 0 else end_x - span * 0.02
        ax.text(tx, y_i, txt, va="center", ha=ha, fontsize=7.6, fontweight="bold", color="#0F172A")

    ax.axvline(0.0, color="#334155", linewidth=0.9, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(row_labels, fontsize=7.8)
    ax.set_xlabel("Đóng góp TreeSHAP (log-odds) — Đỏ: tăng | Xanh: giảm (KHÔNG phải % xác suất)", fontsize=8.0, color="#475569")

    p_sig = wf_data["prob_sigmoid"]
    sub = f"sigmoid(logit) = {p_sig*100:.2f}%"
    if prob_direct is not None:
        sub += f" | predict_proba = {prob_direct*100:.2f}% (|Δ|={abs(p_sig - prob_direct):.1e})"
    if tau is not None:
        lbl = 1 if (prob_direct if prob_direct is not None else p_sig) >= tau else 0
        sub += f" | τ*={tau:.2f} → Nhãn {lbl}"
    ax.set_title(f"{title}\n{sub}", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", linestyle=":", color="#CBD5E1", alpha=0.7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout(pad=0.5)
    return fig


def compare_two_profiles(pipe, df_a: pd.DataFrame, df_b: pd.DataFrame, slug: str, tau: float) -> dict:
    """So sánh độ nhạy đầu ra và TreeSHAP giữa 2 hồ sơ A và B bằng cùng mô hình chính thức."""
    feats = EARLY_STAGE_FEATURES if slug == "Dataset1_EarlyStage" else CDC_FEATURES
    vi_map = UCI_VI_LABELS if slug == "Dataset1_EarlyStage" else CDC_VI_LABELS
    assert list(df_a.columns) == feats and list(df_b.columns) == feats, "Lệch schema đặc trưng!"

    pos_idx = list(pipe.classes_).index(1)
    p_a = float(pipe.predict_proba(df_a)[0, pos_idx])
    p_b = float(pipe.predict_proba(df_b)[0, pos_idx])
    lbl_a = int(p_a >= tau)  # Quyết định bằng xác suất gốc CHƯA làm tròn
    lbl_b = int(p_b >= tau)

    sv_a, bv_a, _ = compute_exact_treeshap(pipe, df_a, slug)
    sv_b, bv_b, _ = compute_exact_treeshap(pipe, df_b, slug)

    val_a = df_a.iloc[0].to_dict()
    val_b = df_b.iloc[0].to_dict()

    changed = []
    delta_rows = []
    for i, col in enumerate(feats):
        va, vb = val_a[col], val_b[col]
        is_changed = str(va) != str(vb)
        if is_changed:
            changed.append({"Đặc trưng": vi_map[col], "Tên cột": col, "Hồ sơ A": str(va), "Hồ sơ B": str(vb)})
        sa, sb = float(sv_a[0, i]), float(sv_b[0, i])
        delta_rows.append({
            "Đặc trưng": vi_map[col],
            "Tên cột": col,
            "Thay đổi?": "Có" if is_changed else "Không",
            "A": str(va),
            "B": str(vb),
            "SHAP A (log-odds)": round(sa, 4),
            "SHAP B (log-odds)": round(sb, 4),
            "Δ SHAP (B−A)": round(sb - sa, 4),
        })

    wf_a = build_waterfall_data(sv_a[0], float(bv_a[0]), feats, vi_map, val_a, top_k=8)
    wf_b = build_waterfall_data(sv_b[0], float(bv_b[0]), feats, vi_map, val_b, top_k=8)
    return {
        "prob_a": p_a,
        "prob_b": p_b,
        "delta_prob_pp": (p_b - p_a) * 100.0,
        "label_a": lbl_a,
        "label_b": lbl_b,
        "delta_logit": wf_b["final_logit"] - wf_a["final_logit"],
        "changed_features": changed,
        "delta_shap_df": pd.DataFrame(delta_rows).sort_values("Δ SHAP (B−A)", key=lambda s: s.abs(), ascending=False).reset_index(drop=True),
        "wf_a": wf_a,
        "wf_b": wf_b,
    }


def export_perm_vs_shap_comparison():
    """Đọc bảng explain_global_*.csv đã lưu (không tính lại trên Test) để xuất bảng so sánh thứ hạng & biểu đồ ±1 Std."""
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    fmap = pd.read_csv(RESULTS_TABLES_DIR / "explain_feature_mapping.csv")
    frames = []
    for slug, label, fname in [
        ("Dataset1_EarlyStage", "Early Stage UCI", "explain_global_uci.csv"),
        ("Dataset2_CDC", "CDC BRFSS 2015", "explain_global_cdc.csv"),
    ]:
        df = pd.read_csv(RESULTS_TABLES_DIR / fname)
        fm_sub = fmap[fmap["Dataset"] == slug]
        # Kiểm chứng ánh xạ 1-1 giữa đặc trưng gốc và đặc trưng sau tiền xử lý
        assert len(df) == len(fm_sub)
        assert set(df["Original_Feature"]) == set(fm_sub["Original_Feature"])
        assert set(df["Transformed_Feature"]) == set(fm_sub["Transformed_Feature"])

        df = df.copy()
        df.insert(0, "Dataset", slug)
        df.insert(1, "Tên bộ dữ liệu", label)
        df["SHAP_Rank"] = df["Mean_Abs_SHAP"].rank(ascending=False, method="min").astype(int)
        df["Perm_Rank"] = df["Perm_AUC_Mean"].rank(ascending=False, method="min").astype(int)
        df["Rank_Diff (Perm-SHAP)"] = df["Perm_Rank"] - df["SHAP_Rank"]
        df["Perm_Note"] = np.where(
            df["Perm_AUC_Mean"] < 0,
            "Âm (nhiễu / dư thừa khi xáo trộn)",
            np.where(
                (df["Perm_AUC_Mean"] == 0) & (df["Perm_AUC_Std"] == 0),
                "Bằng 0 (không ảnh hưởng AUC)",
                np.where(df["Perm_AUC_Std"] == 0, "Std = 0 qua 15 lần xáo trộn", "Dương"),
            ),
        )
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    out_csv = RESULTS_TABLES_DIR / "xai_shap_vs_perm_rank_comparison.csv"
    df_all.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Vẽ biểu đồ Permutation Importance ±1 Std (ghi rõ KHÔNG phải khoảng tin cậy 95%)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.4), dpi=300)
    for ax, (slug, title) in zip(
        axes,
        [
            ("Dataset1_EarlyStage", "Early Stage UCI — Perm Importance (±1 Std, 15 lần)"),
            ("Dataset2_CDC", "CDC BRFSS 2015 — Perm Importance (±1 Std, 15 lần)"),
        ],
    ):
        sub = df_all[df_all["Dataset"] == slug].sort_values("Perm_AUC_Mean", ascending=True).reset_index(drop=True)
        cols = ["#DC2626" if v < 0 else ("#94A3B8" if v == 0 else "#0F4C81") for v in sub["Perm_AUC_Mean"]]
        y = np.arange(len(sub))
        ax.barh(y, sub["Perm_AUC_Mean"], xerr=sub["Perm_AUC_Std"], capsize=2.8, color=cols, alpha=0.88, height=0.68)
        ax.axvline(0.0, color="#334155", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['Label_VI'].split('(')[0].strip()} (SHAP #{r['SHAP_Rank']} → Perm #{r['Perm_Rank']})" for _, r in sub.iterrows()], fontsize=7.6)
        ax.set_xlabel("Giảm ROC-AUC khi xáo trộn (±1 Std — không phải 95% CI)")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.65)

    plt.suptitle("Permutation Importance (±1 Std) & So sánh thứ hạng với Mean |TreeSHAP| (Đỏ: âm | Xanh: dương)", fontsize=12.0, fontweight="bold")
    plt.tight_layout()
    out_png = RESULTS_CHARTS_DIR / "xai_perm_vs_shap_errorbars.png"
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất {out_csv.name} ({len(df_all)} dòng) và {out_png.name}")
    return df_all


if __name__ == "__main__":
    export_perm_vs_shap_comparison()
