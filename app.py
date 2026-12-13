"""
MediLife ML — Ứng dụng Web Hỗ trợ Sàng lọc Nguy cơ Bệnh Tiểu đường (Nhóm 05 – HUIT).
Giữ nguyên nhận diện Clinical Precision (Plus Jakarta Sans + JetBrains Mono, #007F73 / #0284C7),
tổ chức 6 phân khu chuẩn học thuật: Tổng quan, Dữ liệu, Phương pháp, Thực nghiệm, Giải thích mô hình và Dự đoán.
Đồng bộ 100% với các mô hình chính thức đã chốt, bảng CSV/JSON thực nghiệm và bộ biểu đồ 300 DPI.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Wedge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.calibration_threshold import bayes_prior_shift_prob
from src.config import (
    CDC_BIN_COLS,
    CDC_FEATURES,
    CDC_NUM_COLS,
    DECISION_THRESHOLD,
    EARLY_STAGE_FEATURES,
    MODELS_DIR,
    RESULTS_CHARTS_DIR,
    RESULTS_TABLES_DIR,
)
from src.data_loader import load_and_split_cdc_survey, load_and_split_early_stage
from src.explainability_errors import (
    CDC_VI_LABELS,
    UCI_VI_LABELS,
    compute_exact_treeshap,
)
from src.preprocessing import (
    prepare_cdc_inference_df,
    prepare_early_stage_inference_df,
)
from src.xai_demo_analysis import (
    build_waterfall_data,
    compare_two_profiles,
    plot_shap_waterfall,
)
from ui.components import (
    PAGE_TITLES,
    render_kpi_card,
    render_notice_strip,
    render_page_header,
    render_sidebar_navigation,
)
from ui.pages_phase2 import render_data_page, render_method_page, render_overview_page
from ui.pages_phase3 import render_experiment_page
from ui.pages_phase4 import render_explain_page, render_predict_page
from ui.theme import get_global_css

# ------------------------------------------------------------------
# 1. CẤU HÌNH TRANG & DESIGN SYSTEM (HEALTHCARE SAAS — STAGE 1)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="MediLife ML — Hệ thống hỗ trợ sàng lọc tiểu đường",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(get_global_css(), unsafe_allow_html=True)

# ------------------------------------------------------------------
# 2. CẤU HÌNH NHÃN TIẾNG VIỆT CHUẨN Y KHOA & DỮ LIỆU CACHE
# ------------------------------------------------------------------
SCENARIO_1 = "Kịch bản 1: Triệu chứng sớm (Early Stage UCI)"
SCENARIO_2 = "Kịch bản 2: Khảo sát lối sống (CDC BRFSS 2015)"
OFFICIAL_MODE_LABEL = "Mô hình chính thức đã chọn (Khuyến nghị)"
COMPARE_ALL_LABEL = "So sánh 8 mô hình baseline (Phân tích đối chiếu)"

# Đủ 14 thuộc tính triệu chứng / yếu tố (cộng Tuổi + Giới tính = đủ 16 đặc trưng UCI)
EARLY_SYMPTOM_GROUPS = {
    "Triệu chứng chuyển hóa điển hình & thể trạng": [
        ("Polyuria", "Tiểu nhiều bất thường (Polyuria)"),
        ("Polydipsia", "Khát nước nhiều liên tục (Polydipsia)"),
        ("Polyphagia", "Ăn nhiều, mau đói (Polyphagia)"),
        ("sudden weight loss", "Sụt cân đột ngột"),
        ("Obesity", "Béo phì — yếu tố thể trạng (Obesity)"),
    ],
    "Toàn thân, thị giác & da liễu": [
        ("weakness", "Mệt mỏi, suy nhược"),
        ("visual blurring", "Mờ mắt, giảm thị lực"),
        ("Itching", "Ngứa da kéo dài"),
        ("delayed healing", "Vết thương lâu lành"),
        ("Genital thrush", "Nhiễm nấm sinh dục"),
        ("Alopecia", "Rụng tóc nhiều (Alopecia)"),
    ],
    "Thần kinh & vận động": [
        ("Irritability", "Dễ cáu gắt, bứt rứt"),
        ("partial paresis", "Yếu cơ / liệt nhẹ một phần (Partial paresis)"),
        ("muscle stiffness", "Cứng cơ (Muscle stiffness)"),
    ],
}
ALL_SYMPTOMS_FLAT = [item for grp in EARLY_SYMPTOM_GROUPS.values() for item in grp]
assert len(ALL_SYMPTOMS_FLAT) == 14, "Phải hiển thị đủ 14 thuộc tính triệu chứng/yếu tố UCI!"

CDC_GENHLTH_LABELS = {
    1: "1 — Xuất sắc (Excellent)",
    2: "2 — Rất tốt (Very good)",
    3: "3 — Tốt (Good)",
    4: "4 — Khá / Trung bình (Fair)",
    5: "5 — Kém (Poor)",
}
CDC_AGE_LABELS = {
    1: "18–24 tuổi", 2: "25–29 tuổi", 3: "30–34 tuổi", 4: "35–39 tuổi",
    5: "40–44 tuổi", 6: "45–49 tuổi", 7: "50–54 tuổi", 8: "55–59 tuổi",
    9: "60–64 tuổi", 10: "65–69 tuổi", 11: "70–74 tuổi", 12: "75–79 tuổi",
    13: "≥ 80 tuổi",
}
CDC_EDU_LABELS = {
    1: "1 — Chưa đi học / Mẫu giáo",
    2: "2 — Tiểu học / THCS (lớp 1–8)",
    3: "3 — Chưa tốt nghiệp THPT (lớp 9–11)",
    4: "4 — Tốt nghiệp THPT / GED",
    5: "5 — Cao đẳng / ĐH dang dở (1–3 năm)",
    6: "6 — Tốt nghiệp Đại học trở lên (≥4 năm)",
}
CDC_INCOME_LABELS = {
    1: "1 — Dưới 10.000 USD/năm",
    2: "2 — 10.000 – dưới 15.000 USD/năm",
    3: "3 — 15.000 – dưới 20.000 USD/năm",
    4: "4 — 20.000 – dưới 25.000 USD/năm",
    5: "5 — 25.000 – dưới 35.000 USD/năm",
    6: "6 — 35.000 – dưới 50.000 USD/năm",
    7: "7 — 50.000 – dưới 75.000 USD/năm",
    8: "8 — Từ 75.000 USD/năm trở lên",
}

EARLY_PRESET_LOW = {"Age": 34, "Gender": "Male", **{col: False for col, _ in ALL_SYMPTOMS_FLAT}}
EARLY_PRESET_HIGH = {
    "Age": 54, "Gender": "Male",
    "Polyuria": True, "Polydipsia": True, "Polyphagia": True,
    "sudden weight loss": True, "weakness": True, "visual blurring": True,
    "Itching": False, "Irritability": True, "delayed healing": True,
    "Genital thrush": False, "partial paresis": True, "muscle stiffness": False,
    "Alopecia": False, "Obesity": True,
}

CDC_PRESET_LOW = {
    "HighBP": False, "HighChol": False, "CholCheck": True, "Stroke": False,
    "HeartDiseaseorAttack": False, "DiffWalk": False, "Smoker": False,
    "PhysActivity": True, "Fruits": True, "Veggies": True, "HvyAlcoholConsump": False,
    "AnyHealthcare": True, "NoDocbcCost": False, "Sex": "Nam",
    "BMI": 23, "GenHlth": 2, "MentHlth": 1, "PhysHlth": 0, "Age": 4, "Education": 6, "Income": 7,
}
CDC_PRESET_HIGH = {
    "HighBP": True, "HighChol": True, "CholCheck": True, "Stroke": False,
    "HeartDiseaseorAttack": True, "DiffWalk": True, "Smoker": True,
    "PhysActivity": False, "Fruits": False, "Veggies": False, "HvyAlcoholConsump": False,
    "AnyHealthcare": True, "NoDocbcCost": False, "Sex": "Nam",
    "BMI": 34, "GenHlth": 4, "MentHlth": 10, "PhysHlth": 15, "Age": 10, "Education": 4, "Income": 4,
}

MODEL_MECHANISM_NOTES = {
    "Logistic Regression": "Tuyến tính cơ sở (Baseline) • Bật class_weight='balanced'",
    "Decision Tree": "Cây quyết định đơn (max_depth=6) • Bật class_weight='balanced'",
    "KNN": "Láng giềng gần nhất (n_neighbors=7) • Khoảng cách Euclid (không hỗ trợ class_weight)",
    "Random Forest": "Bagging (100 cây song song, max_depth=10) • Bật class_weight='balanced'",
    "SVM (Linear)": "Siêu phẳng lề cực đại + Platt Scaling (GroupCV=3) • Bật class_weight='balanced'",
    "XGBoost": "Gradient Boosting tuần tự (100 cây) • Cân bằng scale_pos_weight (chỉ tính trên Train)",
    "LightGBM": "Boosting Leaf-wise (100 cây, max_depth=5) • Bật class_weight='balanced'",
    "Stacking Ensemble": "Meta-learning (LR + RF + LGBM -> LR, GroupCV=3) • Bật class_weight='balanced'",
}


@st.cache_data
def load_json_artifact(filename: str) -> dict:
    with open(RESULTS_TABLES_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv_artifact(filename: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_TABLES_DIR / filename)


@st.cache_resource
def load_baseline_bundle(is_early: bool) -> dict:
    fname = "early_stage_all_models.joblib" if is_early else "cdc_all_models.joblib"
    return joblib.load(MODELS_DIR / fname)


@st.cache_resource
def load_official_model(is_early: bool):
    fname = "early_stage_final_calibrated.joblib" if is_early else "cdc_final_calibrated.joblib"
    return joblib.load(MODELS_DIR / fname)


@st.cache_data
def load_scenario_splits(is_early: bool):
    if is_early:
        _, X_te, _, y_te, _, _, stats = load_and_split_early_stage()
    else:
        _, X_te, _, y_te, _, _, stats = load_and_split_cdc_survey()
    return X_te, y_te, stats


@st.cache_data
def evaluate_single_baseline_model(is_early: bool, model_name: str):
    X_test, y_test, _ = load_scenario_splits(is_early)
    bundle = load_baseline_bundle(is_early)
    pipe = bundle[model_name]
    y_pred = pipe.predict(X_test)
    pos_idx = list(pipe.classes_).index(1)
    y_prob = pipe.predict_proba(X_test)[:, pos_idx]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    spec = float(tn) / float(tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "acc": float(accuracy_score(y_test, y_pred)),
        "prec": float(precision_score(y_test, y_pred, zero_division=0)),
        "rec": float(recall_score(y_test, y_pred, zero_division=0)),
        "spec": spec,
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_test, y_prob)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
        "fpr": fpr, "tpr": tpr, "total": len(y_test),
    }


def get_prob_class1(pipe, input_df: pd.DataFrame) -> float:
    pos_idx = list(pipe.classes_).index(1)
    return float(pipe.predict_proba(input_df)[:, pos_idx][0])


# ------------------------------------------------------------------
# 3. CÁC HÀM VẼ BIỂU ĐỒ MATPLOTLIB CHUẨN CLINICAL ANALYTICS
# ------------------------------------------------------------------
# Quy ước vùng hiển thị minh họa trên giao diện (KHÔNG phải phân tầng nguy cơ lâm sàng)
DISPLAY_MARGIN_PP = 12.0
DISPLAY_LOW_FLOOR_PCT = 10.0


def plot_risk_bar(prob_pct: float, threshold_pct: float):
    """Thanh phân tầng hiển thị động thích ứng với mọi ngưỡng tau* (0.27, 0.38, 0.50...)."""
    low_upper = max(DISPLAY_LOW_FLOOR_PCT, threshold_pct - DISPLAY_MARGIN_PP)
    fig, ax = plt.subplots(figsize=(6.4, 1.95), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.axvspan(0, low_upper, color="#DCFCE7", alpha=0.85)
    ax.axvspan(low_upper, threshold_pct, color="#FEF3C7", alpha=0.85)
    ax.axvspan(threshold_pct, 100, color="#FEE2E2", alpha=0.85)
    ax.axvline(threshold_pct, color="#B91C1C", linestyle="--", linewidth=1.8)
    ax.axvline(low_upper, color="#B45309", linestyle=":", linewidth=1.1, alpha=0.9)

    bar_color = "#15803D" if prob_pct < low_upper else ("#B45309" if prob_pct < threshold_pct else "#B91C1C")
    ax.barh([0], [prob_pct], height=0.42, color=bar_color, alpha=0.92, zorder=3)
    ax.scatter([prob_pct], [0], color="#0F172A", s=70, zorder=4)

    text_x = min(max(prob_pct, 9), 89)
    ax.text(text_x, 0.34, f"{prob_pct:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.text(
        min(max(threshold_pct, 18), 84),
        -0.42,
        f"Ngưỡng chính thức τ* = {threshold_pct:.0f}%",
        ha="center",
        va="top",
        fontsize=8.1,
        color="#B91C1C",
        fontweight="bold",
    )
    ax.text(
        max(low_upper / 2, 7),
        0.58,
        f"Thấp\n(<{low_upper:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#15803D",
    )
    ax.text(
        (low_upper + threshold_pct) / 2,
        0.58,
        f"Cận ngưỡng*\n({low_upper:.0f}–{threshold_pct:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#B45309",
    )
    ax.text(
        min((threshold_pct + 100) / 2, 90),
        0.58,
        f"Cao\n(≥{threshold_pct:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#B91C1C",
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.62, 0.86)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.5, color="#475569")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    plt.tight_layout(pad=0.35)
    return fig


def plot_local_shap_bar(pipe, input_df: pd.DataFrame, is_early: bool):
    """Vẽ giải thích cục bộ Exact TreeSHAP trực tiếp cho hồ sơ người dùng đang nhập."""
    slug = "Dataset1_EarlyStage" if is_early else "Dataset2_CDC"
    features = EARLY_STAGE_FEATURES if is_early else CDC_FEATURES
    vi_map = UCI_VI_LABELS if is_early else CDC_VI_LABELS

    shap_vals, base_vals, _ = compute_exact_treeshap(pipe, input_df, slug)
    s_row = shap_vals[0]
    row_dict = input_df.iloc[0].to_dict()

    items = []
    for i, col in enumerate(features):
        val = row_dict[col]
        short_lbl = vi_map[col].split("(")[0].strip()
        items.append((f"{short_lbl} = {val}", float(s_row[i])))
    top6 = sorted(items, key=lambda x: abs(x[1]), reverse=True)[:6][::-1]

    labels = [x[0] for x in top6]
    vals = [x[1] for x in top6]
    cols = ["#DC2626" if v >= 0 else "#0284C7" for v in vals]

    fig, ax = plt.subplots(figsize=(6.2, 3.1), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, vals, color=cols, alpha=0.9, height=0.58)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    span = max(abs(min(vals)), abs(max(vals)), 0.15)
    ax.set_xlim(-span * 1.32, span * 1.32)
    for b, v in zip(bars, vals):
        offset = span * 0.04 if v >= 0 else -span * 0.04
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=8.3, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Đóng góp TreeSHAP (log-odds) • Đỏ: tăng điểm | Xanh: giảm điểm", fontsize=8.4, color="#475569")
    ax.set_title(f"Top 6 yếu tố ảnh hưởng hồ sơ này (Base log-odds = {float(base_vals[0]):+.2f})", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", linestyle=":", color="#CBD5E1", alpha=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    return fig


def plot_8model_prob_bar(res_df: pd.DataFrame, threshold_pct: float = 50.0):
    df_s = res_df.sort_values("Điểm dự đoán (%)", ascending=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    colors = ["#B91C1C" if v >= threshold_pct else "#0284C7" for v in df_s["Điểm dự đoán (%)"]]
    bars = ax.barh(df_s["Mô hình"], df_s["Điểm dự đoán (%)"], color=colors, height=0.62)
    ax.axvline(threshold_pct, color="#B91C1C", linestyle="--", linewidth=1.4, alpha=0.8)
    for b, v in zip(bars, df_s["Điểm dự đoán (%)"]):
        ax.text(min(v + 1.8, 95), b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Điểm dự đoán P(y = 1) (%)", fontsize=8.8, color="#475569")
    ax.grid(axis="x", linestyle=":", color="#CBD5E1", alpha=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    return fig


def plot_roc_chart(fpr, tpr, auc_val: float, model_name: str):
    fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFCFF")
    ax.plot(fpr, tpr, color="#007F73", linewidth=2.4, label=f"{model_name} (AUC = {auc_val:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.14, color="#0284C7")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.3, label="Ngẫu nhiên (0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=9.2, color="#334155")
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=9.2, color="#334155")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.8)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE6F2", fontsize=8.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    return fig


def plot_gauges_grid(ev: dict):
    mcc_norm = (ev["mcc"] + 1.0) / 2.0 * 100.0
    items = [
        ("Recall", ev["rec"] * 100.0, f"{ev['rec']*100:.2f}%"),
        ("Specificity", ev["spec"] * 100.0, f"{ev['spec']*100:.2f}%"),
        ("Precision", ev["prec"] * 100.0, f"{ev['prec']*100:.2f}%"),
        ("F1-Score", ev["f1"] * 100.0, f"{ev['f1']*100:.2f}%"),
        ("ROC-AUC", ev["auc"] * 100.0, f"{ev['auc']*100:.2f}%"),
        ("MCC", mcc_norm, f"{ev['mcc']:+.3f}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.0), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    for ax, (label, pct, txt) in zip(axes.flat, items):
        pct_c = max(0.0, min(100.0, pct))
        ring_color = "#15803D" if pct_c >= 80.0 else ("#0284C7" if pct_c >= 60.0 else "#D97706")
        ax.set_facecolor("#FFFFFF")
        ax.add_patch(Wedge((0, 0), 1.0, 0, 360, width=0.22, facecolor="#E2E8F0", edgecolor="none"))
        angle = 360.0 * (pct_c / 100.0)
        ax.add_patch(Wedge((0, 0), 1.0, 90 - angle, 90, width=0.22, facecolor=ring_color, edgecolor="none"))
        ax.text(0, 0.04, txt, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F172A")
        ax.text(0, -1.25, label, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#475569")
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.48, 1.18)
        ax.set_aspect("equal")
        ax.axis("off")
    plt.tight_layout(pad=0.5)
    return fig


def plot_cm_chart(ev: dict):
    mat = np.array([[ev["tn"], ev["fp"]], [ev["fn"], ev["tp"]]])
    total = max(1, ev["total"])
    fig, ax = plt.subplots(figsize=(5.4, 3.8), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.imshow(mat, cmap="Blues", aspect="auto")
    tags = [["TN (Đúng âm)", "FP (Báo giả)"], ["FN (Bỏ sót)", "TP (Bắt đúng)"]]
    max_v = mat.max() if mat.max() > 0 else 1
    for r in range(2):
        for c in range(2):
            v = mat[r, c]
            txt_c = "#FFFFFF" if v > max_v * 0.55 else "#0F172A"
            ax.text(c, r - 0.09, f"{v:,}", ha="center", va="center", fontsize=13.5, fontweight="bold", color=txt_c)
            ax.text(c, r + 0.19, f"{tags[r][c]} • {v/total*100:.1f}%", ha="center", va="center", fontsize=8.4, color=txt_c)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Dự đoán: 0", "Dự đoán: 1"], fontsize=9)
    ax.set_yticklabels(["Thực tế: 0", "Thực tế: 1"], fontsize=9)
    ax.tick_params(length=0)
    plt.tight_layout()
    return fig


# ------------------------------------------------------------------
# 4. NẠP DỮ LIỆU, APPLICATION SHELL (SIDEBAR + HEADER) & KPI CARDS
# ------------------------------------------------------------------
cal_cfg = load_json_artifact("final_threshold_calibration_config.json")
best_cfgs = load_json_artifact("model_selection_best_configs.json")

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "overview"
if "hdr_scenario" not in st.session_state:
    st.session_state["hdr_scenario"] = SCENARIO_1

is_early_init = (st.session_state["hdr_scenario"] == SCENARIO_1)
slug_init = "Dataset1_EarlyStage" if is_early_init else "Dataset2_CDC"
_, _, stats_init = load_scenario_splits(is_early_init)

# Left Sidebar Navigation (NGHIÊN CỨU + ỨNG DỤNG, active teal pill, collapsible)
active_page = render_sidebar_navigation(
    official_name=cal_cfg[slug_init]["official_model"],
    official_cal=cal_cfg[slug_init]["chosen_calibration"],
    official_tau=float(cal_cfg[slug_init]["chosen_threshold"]),
    stats=stats_init,
)

# Clean Top Header: Page Title (left) + Dataset Selector Dropdown (right)
page_title = PAGE_TITLES.get(active_page, "Tổng quan")
header_sub_map = {
    "overview": "Hệ thống hỗ trợ sàng lọc nguy cơ tiểu đường cắt ngang · XGBoost Tuned",
    "data": "Kiểm toán dữ liệu, phân bố nhãn và trực quan hóa EDA",
    "method": "Quy trình tiền xử lý, kiểm soát rò rỉ dữ liệu và thực nghiệm đối chứng",
    "experiment": "Kết quả Cross-Validation, tối ưu mô hình, SVM, Stacking, Threshold, Calibration & Bootstrap",
    "explain": "Giải thích mô hình toàn cục, Permutation Importance, phân tích nhóm và hồ sơ FN/FP",
    "predict": "Nhập liệu theo nhóm đặc trưng, dự đoán chính thức, SHAP Waterfall và so sánh A/B",
}
scenario = render_page_header(
    page_title=page_title,
    subtitle=header_sub_map.get(active_page, ""),
    scenario_options=[SCENARIO_1, SCENARIO_2],
    scenario_key="hdr_scenario",
)
is_early = (scenario == SCENARIO_1)
slug = "Dataset1_EarlyStage" if is_early else "Dataset2_CDC"

bundle = load_baseline_bundle(is_early)
official_pipe = load_official_model(is_early)
_, _, scenario_stats = load_scenario_splits(is_early)

official_name = cal_cfg[slug]["official_model"]
official_tau = float(cal_cfg[slug]["chosen_threshold"])
official_cal = cal_cfg[slug]["chosen_calibration"]

model_options = [OFFICIAL_MODE_LABEL, COMPARE_ALL_LABEL] + list(bundle.keys())
if "sb_model_choice" not in st.session_state:
    st.session_state["sb_model_choice"] = OFFICIAL_MODE_LABEL
model_choice = st.session_state["sb_model_choice"]

# ------------------------------------------------------------------
# 5. ĐIỀU HƯỚNG 6 TRANG CHÍNH (BẢO TOÀN 100% NỘI DUNG NGHIÊN CỨU)
# ------------------------------------------------------------------
if active_page == "overview":
    df_cv5_ov = load_csv_artifact(f"{slug}_cv5_summary.csv")
    render_overview_page(is_early, slug, cal_cfg, best_cfgs, df_cv5_ov, scenario_stats)

# ------------------------------------------------------------------
# TRANG 2: DỮ LIỆU (STAGE 2 REDESIGN)
# ------------------------------------------------------------------
elif active_page == "data":
    df_audit = load_csv_artifact("data_audit_before_after.csv")
    _, _, s1 = load_scenario_splits(True)
    _, _, s2 = load_scenario_splits(False)
    render_data_page(is_early, df_audit, s1, s2)

# ------------------------------------------------------------------
# TRANG 3: PHƯƠNG PHÁP (STAGE 2 REDESIGN)
# ------------------------------------------------------------------
elif active_page == "method":
    _, _, s1 = load_scenario_splits(True)
    _, _, s2 = load_scenario_splits(False)
    exp1_df = load_csv_artifact("control_exp1_overlap_comparison.csv")
    exp2_df = load_csv_artifact("control_exp2_cdc_sample_size.csv")
    render_method_page(is_early, s1, s2, exp1_df, exp2_df)

# ------------------------------------------------------------------
# TRANG 4: THỰC NGHIỆM (SẼ REDESIGN Ở GIAI ĐOẠN 3)
# ------------------------------------------------------------------
elif active_page == "experiment":
    render_experiment_page(is_early, slug, cal_cfg, best_cfgs, load_csv_artifact, load_json_artifact)

# ------------------------------------------------------------------
# TRANG 5: GIẢI THÍCH MÔ HÌNH (SẼ REDESIGN Ở GIAI ĐOẠN 4)
# ------------------------------------------------------------------
elif active_page == "explain":
    render_explain_page(
        is_early=is_early,
        slug=slug,
        official_name=official_name,
        official_tau=official_tau,
        official_pipe=official_pipe,
        load_csv=load_csv_artifact,
        load_json=load_json_artifact,
        load_splits=load_scenario_splits,
    )

# ------------------------------------------------------------------
# TRANG 6: SÀNG LỌC VÀ DỰ ĐOÁN (STAGE 4 REDESIGN)
# ------------------------------------------------------------------
elif active_page == "predict":
    render_predict_page(
        is_early=is_early,
        slug=slug,
        official_name=official_name,
        official_tau=official_tau,
        official_pipe=official_pipe,
        bundle=bundle,
        model_options=model_options,
        early_symptom_groups=EARLY_SYMPTOM_GROUPS,
        all_symptoms_flat=ALL_SYMPTOMS_FLAT,
        early_preset_high=EARLY_PRESET_HIGH,
        early_preset_low=EARLY_PRESET_LOW,
        cdc_preset_high=CDC_PRESET_HIGH,
        cdc_preset_low=CDC_PRESET_LOW,
        cdc_genhlth_labels=CDC_GENHLTH_LABELS,
        cdc_age_labels=CDC_AGE_LABELS,
        cdc_edu_labels=CDC_EDU_LABELS,
        cdc_income_labels=CDC_INCOME_LABELS,
        official_mode_label=OFFICIAL_MODE_LABEL,
        compare_all_label=COMPARE_ALL_LABEL,
        get_prob_fn=get_prob_class1,
    )
