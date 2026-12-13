"""
Stage 2 redesigned pages for MediLife ML (Healthcare SaaS Dashboard):
- Tổng quan (Overview)
- Dữ liệu (Data Analytics)
- Phương pháp (Methodology & Control Experiments)
"""
from pathlib import Path
import pandas as pd
import streamlit as st

from ui.charts import (
    fig_ab_overlap_comparison,
    fig_baseline_models_bar,
    fig_cdc_sample_size_curve,
    fig_feature_eda_interactive,
    fig_label_donut,
    fig_train_test_split,
)
from ui.components import render_kpi_card, render_notice_strip
from ui.theme import TOKENS

RESULTS_CHARTS_DIR = Path(__file__).resolve().parent.parent / "results" / "charts"
CLEAN_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "clean"


@st.cache_data
def _load_clean_df(is_early: bool) -> pd.DataFrame:
    fname = "early_stage_clean.csv" if is_early else "cdc_survey_clean.csv"
    return pd.read_csv(CLEAN_DATA_DIR / fname)


def _pipeline_svg() -> str:
    """Uniform 6-step research pipeline SVG (2x3 layout so text stays >=13-14px on screen)."""
    p = TOKENS["action"]
    b = TOKENS["border"]
    t = TOKENS["text"]
    m = TOKENS["muted"]
    a = TOKENS["accent"]
    steps = [
        ("1", "Dữ liệu thô", "UCI 520 · CDC 70.692"),
        ("2", "Gom nhóm X", "Tách Train/Test 80/20"),
        ("3", "Tiền xử lý", "Imputer · Scaler · OHE"),
        ("4", "8 thuật toán", "5-fold GroupCV"),
        ("5", "Tối ưu & Ngưỡng", "XGBoost · OOF τ*"),
        ("6", "Giải thích & App", "TreeSHAP · Streamlit"),
    ]
    boxes = []
    coords = [(12, 14), (332, 14), (652, 14), (12, 114), (332, 114), (652, 114)]
    for i, ((num, title, sub), (x, y)) in enumerate(zip(steps, coords)):
        boxes.append(
            f'<rect x="{x}" y="{y}" width="296" height="74" rx="10" fill="#FFFFFF" stroke="{b}" stroke-width="1.5"/>'
            f'<circle cx="{x+30}" cy="{y+37}" r="15" fill="{a}"/>'
            f'<text x="{x+30}" y="{y+42}" text-anchor="middle" font-size="14" font-weight="700" fill="{p}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">{num}</text>'
            f'<text x="{x+58}" y="{y+33}" font-size="15.5" font-weight="700" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">{title}</text>'
            f'<text x="{x+58}" y="{y+55}" font-size="13.5" fill="{m}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">{sub}</text>'
        )
    arrows = [
        '<line x1="310" y1="51" x2="328" y2="51" stroke="#007F73" stroke-width="1.8" marker-end="url(#arrP)"/>',
        '<line x1="630" y1="51" x2="648" y2="51" stroke="#007F73" stroke-width="1.8" marker-end="url(#arrP)"/>',
        '<path d="M800 90 L800 101 L160 101 L160 110" fill="none" stroke="#94A3B8" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arrP)"/>',
        '<line x1="310" y1="151" x2="328" y2="151" stroke="#007F73" stroke-width="1.8" marker-end="url(#arrP)"/>',
        '<line x1="630" y1="151" x2="648" y2="151" stroke="#007F73" stroke-width="1.8" marker-end="url(#arrP)"/>',
    ]
    return (
        '<svg viewBox="0 0 960 202" width="100%" style="max-width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg">'
        f'<defs><marker id="arrP" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="{p}"/></marker></defs>'
        + "".join(boxes) + "".join(arrows) + "</svg>"
    )


def _cv_diagram_svg() -> str:
    """Stacked Outer 5-fold / Inner 3-fold SVG with uniform borders, legend & >=13.5px text."""
    p = TOKENS["action"]
    pd_ = TOKENS["action_dark"]
    a = TOKENS["accent"]
    b = TOKENS["border"]
    t = TOKENS["text"]
    m = TOKENS["muted"]
    return f"""
    <svg viewBox="0 0 920 264" width="100%" style="max-width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg">
      <!-- Legend -->
      <rect x="12" y="8" width="18" height="14" rx="3" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/>
      <text x="36" y="20" font-size="13.5" fill="{m}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Training fold</text>
      <rect x="150" y="8" width="18" height="14" rx="3" fill="{a}" stroke="{p}" stroke-width="1.2"/>
      <text x="174" y="20" font-size="13.5" fill="{pd_}" font-weight="600" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Validation / OOF fold</text>
      <text x="908" y="20" text-anchor="end" font-size="13" fill="{m}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Không đưa Outer Val hay Test vào Inner CV</text>

      <!-- Outer 5-fold -->
      <rect x="12" y="34" width="896" height="96" rx="10" fill="#FFFFFF" stroke="{b}" stroke-width="1.5"/>
      <text x="30" y="59" font-size="15" font-weight="700" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Outer 5-fold StratifiedGroupKFold (chỉ trên X_train)</text>
      <text x="30" y="79" font-size="13.5" fill="{m}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Đánh giá tổng quát hóa &amp; chọn mô hình chính thức · 0% Test · 0% chồng lặp nhóm X</text>
      <rect x="30" y="89" width="166" height="30" rx="6" fill="{a}" stroke="{p}" stroke-width="1.2"/><text x="113" y="109" text-anchor="middle" font-size="13.5" font-weight="600" fill="{pd_}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Outer Val (F1)</text>
      <rect x="204" y="89" width="166" height="30" rx="6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/><text x="287" y="109" text-anchor="middle" font-size="13.5" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Outer Train</text>
      <rect x="378" y="89" width="166" height="30" rx="6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/><text x="461" y="109" text-anchor="middle" font-size="13.5" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Outer Train</text>
      <rect x="552" y="89" width="166" height="30" rx="6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/><text x="635" y="109" text-anchor="middle" font-size="13.5" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Outer Train</text>
      <rect x="726" y="89" width="164" height="30" rx="6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/><text x="808" y="109" text-anchor="middle" font-size="13.5" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Outer Train</text>

      <!-- Connector -->
      <line x1="546" y1="130" x2="546" y2="152" stroke="{p}" stroke-width="1.8" marker-end="url(#arrCV)"/>
      <defs><marker id="arrCV" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="{p}"/></marker></defs>
      <text x="558" y="146" font-size="13" fill="{pd_}" font-weight="600" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Chỉ tách từ Outer Train</text>

      <!-- Inner 3-fold -->
      <rect x="12" y="156" width="896" height="96" rx="10" fill="#FFFFFF" stroke="{b}" stroke-width="1.5"/>
      <text x="30" y="181" font-size="15" font-weight="700" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Inner 3-fold StratifiedGroupKFold (bên trong Outer Train)</text>
      <text x="30" y="201" font-size="13.5" fill="{m}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Tạo dự đoán OOF cho Stacking Ensemble, Platt Scaling &amp; Probability Calibration</text>
      <rect x="30" y="211" width="280" height="30" rx="6" fill="{a}" stroke="{p}" stroke-width="1.2"/><text x="170" y="231" text-anchor="middle" font-size="13.5" font-weight="600" fill="{pd_}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Inner Val (OOF)</text>
      <rect x="320" y="211" width="280" height="30" rx="6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/><text x="460" y="231" text-anchor="middle" font-size="13.5" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Inner Train</text>
      <rect x="610" y="211" width="280" height="30" rx="6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/><text x="750" y="231" text-anchor="middle" font-size="13.5" fill="{t}" font-family="Be Vietnam Pro,Inter,Segoe UI,sans-serif">Inner Train</text>
    </svg>
    """


def render_overview_page(is_early: bool, slug: str, cal_cfg: dict, best_cfgs: dict, df_cv5: pd.DataFrame, stats: dict):
    off_cv = best_cfgs[slug]["selected_cv5_metrics"]
    off_test = cal_cfg[slug]["final_test_locked_tau_star"]
    official_tau = float(cal_cfg[slug]["chosen_threshold"])
    official_cal = cal_cfg[slug]["chosen_calibration"]

    # Row 1: 4 SaaS KPI Cards (matching reference layout)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("ROC-AUC", f"{off_test['ROC-AUC']:.4f}", f"Test nội bộ · CV5 {off_cv['ROC-AUC (Mean ± Std)'].split('±')[0].strip()}", "trend")
    with k2:
        render_kpi_card("Recall", f"{off_test['Recall']*100:.2f}%", f"Test nội bộ · FN = {off_test['FN']:,}", "target")
    with k3:
        render_kpi_card("Specificity", f"{off_test['Specificity']*100:.2f}%", f"Test nội bộ · FP = {off_test['FP']:,}", "shield")
    with k4:
        render_kpi_card("Threshold", f"{official_tau:.2f}", f"OOF Train · {official_cal}", "sliders")

    st.write("")

    # Row 2: 68% interactive 8-model ROC-AUC bar chart | 32% Label Donut Chart
    c_left, c_right = st.columns([2.15, 1.0], gap="medium")
    with c_left:
        with st.container(border=True):
            st.markdown("**Hiệu năng mô hình**")
            st.caption("So sánh 8 thuật toán baseline · ROC-AUC (5-fold StratifiedGroupKFold trên Train)")
            st.plotly_chart(fig_baseline_models_bar(df_cv5, highlight_name="XGBoost"), width="stretch", config={"displayModeBar": False})
    with c_right:
        with st.container(border=True):
            st.markdown("**Phân bố dữ liệu**")
            st.caption("Early Stage UCI" if is_early else "CDC BRFSS 2015")
            df_clean = _load_clean_df(is_early)
            if is_early:
                n_pos = int((df_clean["class"] == "Positive").sum())
                n_neg = int((df_clean["class"] == "Negative").sum())
                pos_lbl, neg_lbl = f"Dương tính: {n_pos:,}", f"Âm tính: {n_neg:,}"
            else:
                n_pos = int((df_clean["Diabetes_binary"] == 1).sum())
                n_neg = int((df_clean["Diabetes_binary"] == 0).sum())
                pos_lbl, neg_lbl = f"Tiền TĐ / TĐ: {n_pos:,}", f"Không bệnh: {n_neg:,}"
            st.plotly_chart(fig_label_donut(n_pos, n_neg, pos_lbl, neg_lbl), width="stretch", config={"displayModeBar": False})

    # Row 3: Official evaluation summary table (UCI & CDC)
    with st.container(border=True):
        st.markdown("**Kết quả đánh giá cuối cùng**")
        st.caption("Mô hình chính thức (XGBoost Tuned) · Tập Test nội bộ tách theo nhóm X")
        rows = []
        for s_key, lbl in [("Dataset1_EarlyStage", "Early Stage UCI"), ("Dataset2_CDC", "CDC BRFSS 2015")]:
            cj = cal_cfg[s_key]
            te = cj["final_test_locked_tau_star"]
            rows.append({
                "Dataset": lbl,
                "Mô hình chính thức": cj["official_model"],
                "Threshold (τ*)": f"{cj['chosen_threshold']:.2f}",
                "Accuracy": f"{te['Accuracy']*100:.2f}%",
                "Recall": f"{te['Recall']*100:.2f}%",
                "Specificity": f"{te['Specificity']*100:.2f}%",
                "ROC-AUC": f"{te['ROC-AUC']:.4f}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # Row 4: Research Pipeline summary + Goals/Scope + Scientific Limitations
    with st.container(border=True):
        st.markdown("**Tóm tắt quy trình nghiên cứu**")
        st.markdown(_pipeline_svg(), unsafe_allow_html=True)

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True):
            st.markdown("**Mục tiêu & phạm vi**")
            st.markdown(
                "- Sàng lọc **tình trạng tiểu đường hiện tại** trên dữ liệu cắt ngang (không dùng `Glucose`/`HbA1c`).\n"
                "- Đối sánh 8 thuật toán, kiểm soát rò rỉ bằng `StratifiedGroupKFold` (`0%` trùng nhóm `X`).\n"
                "- Minh bạch hóa bằng `Exact TreeSHAP`, `Permutation Importance` và `Group Bootstrap`."
            )
    with g2:
        with st.container(border=True):
            st.markdown("**Hạn chế khoa học chính**")
            st.markdown(
                "- **Chưa kiểm định ngoài / lâm sàng**; không thay thế chẩn đoán bác sĩ.\n"
                "- **UCI nhỏ (`520` dòng):** `Specificity` Test CI rất rộng (`[0.2000, 0.9048]`).\n"
                "- **CDC `50/50`:** cân bằng nhân tạo, cần lưu ý *Prior Shift* và *Test Set Reuse*."
            )


def render_data_page(is_early: bool, df_audit: pd.DataFrame, s1: dict, s2: dict):
    s = s1 if is_early else s2
    df_clean = _load_clean_df(is_early)
    n_feat = 16 if is_early else 21
    pos_rate = float(s.get("sampled_pos_rate", s.get("raw_pos_rate", 0.0)))
    if is_early:
        n_pos = int((df_clean["class"] == "Positive").sum())
        n_neg = int((df_clean["class"] == "Negative").sum())
        pos_rate = n_pos / len(df_clean)
        tr_pos = int(round(s["train_rows"] * pos_rate))
        te_pos = n_pos - tr_pos
    else:
        n_pos = int((df_clean["Diabetes_binary"] == 1).sum())
        n_neg = int((df_clean["Diabetes_binary"] == 0).sum())
        pos_rate = n_pos / len(df_clean)
        tr_pos = int(round(s["train_rows"] * pos_rate))
        te_pos = n_pos - tr_pos

    # 4 Data KPIs
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Số bản ghi", f"{s['raw_rows']:,}", "Giữ đủ 100% nguồn", "database")
    with k2:
        render_kpi_card("Số đặc trưng", f"{n_feat}", "Không dùng HbA1c / Glucose", "sliders")
    with k3:
        render_kpi_card("Số nhóm vector X", f"{s['unique_x_groups']:,}", "Không phải ID bệnh nhân", "target")
    with k4:
        render_kpi_card("Tỷ lệ dương tính", f"{pos_rate*100:.2f}%", f"{n_pos:,} dương / {n_neg:,} âm", "trend")

    st.write("")

    # Charts Row: Label Donut + Train/Test Split
    c1, c2 = st.columns([1.0, 1.45], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Phân bố nhãn**")
            st.caption("Early Stage UCI" if is_early else "CDC BRFSS 2015 (bản 50/50)")
            st.plotly_chart(
                fig_label_donut(n_pos, n_neg, f"Dương tính: {n_pos:,}", f"Âm tính: {n_neg:,}"),
                width="stretch",
                config={"displayModeBar": False},
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Phân chia Train / Test nội bộ (80/20)**")
            st.caption(f"StratifiedGroupKFold · 0% chồng lặp vector X · Train {s['train_rows']:,} / Test {s['test_rows']:,}")
            st.plotly_chart(
                fig_train_test_split(tr_pos, s["train_rows"] - tr_pos, te_pos, s["test_rows"] - te_pos),
                width="stretch",
                config={"displayModeBar": False},
            )

    # Interactive EDA chart
    with st.container(border=True):
        st.markdown("**Phân tích khám phá dữ liệu (EDA tương tác)**")
        st.caption(
            "Tỷ lệ xuất hiện các triệu chứng tiêu biểu giữa hai nhóm nhãn (UCI)"
            if is_early
            else "Tỷ lệ tự khai tiền tiểu đường / tiểu đường theo sức khỏe tổng quát GenHlth (CDC)"
        )
        st.plotly_chart(fig_feature_eda_interactive(df_clean, is_early), width="stretch", config={"displayModeBar": False})

    # Data Audit strip
    a1, a2, a3 = st.columns(3, gap="medium")
    with a1:
        render_kpi_card("Dữ liệu thiếu", f"{s['missing_cells']}", f"Sai miền: {s['invalid_rows']}", "shield")
    with a2:
        render_kpi_card("Bản ghi trùng vector X", f"{s['feature_duplicates_detected']:,}", f"Trùng toàn bộ (X+y): {s['exact_duplicates_detected']:,}", "database")
    with a3:
        render_kpi_card("Nhóm xung đột nhãn", f"{s['conflict_feature_groups']:,}", "Cùng X nhưng khác nhãn y", "info")

    render_notice_strip(
        "<strong>Lưu ý:</strong> <em>Nhóm vector X</em> chỉ gom các bản ghi có cùng tổ hợp giá trị đặc trưng đầu vào để tránh rò rỉ dữ liệu khi chia tập; "
        "<strong>không phải mã định danh bệnh nhân duy nhất</strong>."
    )

    with st.expander("Xem bảng kiểm toán dữ liệu chi tiết & biểu đồ EDA 300 DPI gốc"):
        st.dataframe(df_audit, hide_index=True, width="stretch")
        e1, e2 = st.columns(2)
        p_d1 = RESULTS_CHARTS_DIR / "eda_d1_distribution.png"
        p_d2 = RESULTS_CHARTS_DIR / "eda_d2_lifestyle.png"
        p_c1 = RESULTS_CHARTS_DIR / "eda_d1_correlation.png"
        if p_d1.exists():
            e1.image(str(p_d1), caption="Phân bố nhãn & triệu chứng — Early Stage UCI", width="stretch")
        if p_d2.exists():
            e2.image(str(p_d2), caption="Huyết áp cao & GenHlth — CDC BRFSS 2015", width="stretch")
        if p_c1.exists():
            st.image(str(p_c1), caption="Ma trận tương quan Pearson 16 đặc trưng — Early Stage UCI", width="stretch")


def render_method_page(is_early: bool, s1: dict, s2: dict, exp1_df: pd.DataFrame, exp2_df: pd.DataFrame):
    ds_label = "Early Stage UCI" if is_early else "CDC BRFSS 2015"
    e1_sub = exp1_df[exp1_df["Dataset"] == ds_label]
    ov_rate = float(e1_sub["Overlap_A_rate (%)"].iloc[0])
    ov_n = int(e1_sub["Overlap_A_rows"].iloc[0])
    tot_n = int(e1_sub["Val_total_rows"].iloc[0])

    # 1. End-to-end Pipeline
    with st.container(border=True):
        st.markdown("**1. Sơ đồ quy trình nghiên cứu**")
        st.markdown(_pipeline_svg(), unsafe_allow_html=True)

    # 2. Group X & Overlap Highlight
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_kpi_card("Trùng X trong Phương pháp A", f"{ov_rate:.2f}%", f"{ov_n:,} / {tot_n:,} dòng Validation", "info")
    with k2:
        render_kpi_card("Trùng X trong Phương pháp B", "0.00%", "StratifiedGroupKFold", "shield")
    with k3:
        render_kpi_card("Nhóm xung đột bảo toàn", f"{s2['sampled_conflict_groups']}", f"CDC: {s2['sampled_conflict_rows']:,} dòng", "database")

    st.write("")

    # 3. Side-by-side Preprocessing cards
    p1, p2 = st.columns(2, gap="medium")
    with p1:
        with st.container(border=True):
            st.markdown("**2. Tiền xử lý — Early Stage UCI (16 đặc trưng)**")
            st.markdown(
                "- **Cột số (`Age`):** điền thiếu bằng `median` + chuẩn hóa `StandardScaler`.\n"
                "- **15 cột phân loại:** điền thiếu bằng `most_frequent` + `OneHotEncoder(drop='first', handle_unknown='error')`.\n"
                "- Toàn bộ phép fit chỉ chạy bên trong từng fold huấn luyện."
            )
    with p2:
        with st.container(border=True):
            st.markdown("**3. Tiền xử lý — CDC BRFSS 2015 (21 đặc trưng)**")
            st.markdown(
                "- **7 cột số / thứ bậc:** điền thiếu bằng `median` + chuẩn hóa `StandardScaler`.\n"
                "- **14 cột nhị phân `0/1`:** điền thiếu bằng `most_frequent`, giữ nguyên `0/1`.\n"
                "- Cân bằng trọng số lớp áp dụng cho 7/8 mô hình (trừ KNN)."
            )

    # 4. Outer 5-fold / Inner 3-fold diagram
    with st.container(border=True):
        st.markdown("**4. Kiến trúc Outer 5-fold & Inner 3-fold `StratifiedGroupKFold`**")
        st.markdown(_cv_diagram_svg(), unsafe_allow_html=True)

    # 5 & 6. Interactive Control Experiments
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**5. Thực nghiệm đối chứng A vs B**")
            st.caption(f"{ds_label} · So sánh ROC-AUC giữa StratifiedKFold (A) và StratifiedGroupKFold (B)")
            st.plotly_chart(fig_ab_overlap_comparison(exp1_df, ds_label), width="stretch", config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            st.markdown("**6. Độ nhạy cỡ mẫu CDC (Fixed Val, 0% overlap)**")
            st.caption("ROC-AUC trên tập Validation nội bộ cố định (11.312 mẫu, 0% Test)")
            st.plotly_chart(fig_cdc_sample_size_curve(exp2_df), width="stretch", config={"displayModeBar": False})

    # 7. Technical details expander
    with st.expander("7. Chi tiết kỹ thuật, mã hàm & biểu đồ đối chứng 300 DPI gốc"):
        st.markdown(
            "- **Tạo nhóm đặc trưng:** `groupby(FEATURES, dropna=False)` nhằm bảo đảm các hồ sơ thiếu giá trị không bị gộp sai.\n"
            "- **Đồng nhất Train ↔ Inference:** `prepare_early_stage_inference_df()` và `prepare_cdc_inference_df()`.\n"
            "- **Giới hạn cần lưu ý:** Tách nhóm `X` kiểm soát tốt rò rỉ trùng lặp đặc trưng nhưng không thay thế kiểm định ngoài (*External Validation*) hay loại bỏ hoàn toàn *Test Set Reuse* ở giai đoạn khảo sát baseline ban đầu."
        )
        st.dataframe(e1_sub, hide_index=True, width="stretch")
        g1, g2 = st.columns(2)
        for col_t, fname, cap in [
            (g1, "control_exp1_method_a_vs_b.png", "Đối chứng A vs B (300 DPI)"),
            (g2, "control_exp1_overlap_mechanism.png", "Cơ chế thổi phồng trên dòng trùng X (300 DPI)"),
        ]:
            fp = RESULTS_CHARTS_DIR / fname
            if fp.exists():
                col_t.image(str(fp), caption=cap, width="stretch")
        fp_sz = RESULTS_CHARTS_DIR / "control_exp2_cdc_sample_size.png"
        if fp_sz.exists():
            st.image(str(fp_sz), caption="Đường cong cỡ mẫu CDC (300 DPI)", width="stretch")
