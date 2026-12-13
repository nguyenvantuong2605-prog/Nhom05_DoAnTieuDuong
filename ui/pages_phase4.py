"""
Stage 4 redesigned pages for MediLife ML (Healthcare SaaS Dashboard):
- Trang 5: Giải thích mô hình (4 sub-pages: Tổng quan SHAP, Permutation Importance, Phân tích theo nhóm, Khám phá FN/FP)
- Trang 6: Sàng lọc và dự đoán (2 sub-modes: Phân tích một hồ sơ, So sánh hai hồ sơ A/B)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from src.calibration_threshold import bayes_prior_shift_prob
from src.config import CDC_FEATURES, DECISION_THRESHOLD, EARLY_STAGE_FEATURES
from src.explainability_errors import CDC_VI_LABELS, UCI_VI_LABELS, compute_exact_treeshap
from src.preprocessing import prepare_cdc_inference_df, prepare_early_stage_inference_df
from src.xai_demo_analysis import build_waterfall_data, compare_two_profiles
from ui.charts_phase4 import (
    fig_8model_prob_plotly,
    fig_delta_shap_bar,
    fig_global_shap_bar,
    fig_perm_importance_errbar,
    fig_risk_gauge_plotly,
    fig_shap_waterfall_plotly,
    fig_subgroup_bars,
    fig_subgroup_forest_plotly,
)
from ui.components import render_kpi_card, render_notice_strip

RESULTS_CHARTS_DIR = Path(__file__).resolve().parent.parent / "results" / "charts"

EXPLAIN_SUBPAGES = [
    "Tổng quan SHAP",
    "Permutation Importance",
    "Phân tích theo nhóm",
    "Khám phá FN/FP",
]

PREDICT_MODES = [
    "Phân tích một hồ sơ",
    "So sánh hai hồ sơ A/B",
]


def _sync_x_range(wf_a: dict, wf_b: dict) -> tuple[float, float]:
    pts = [0.0, wf_a["base_value"], wf_a["final_logit"], wf_b["base_value"], wf_b["final_logit"]]
    for wf in (wf_a, wf_b):
        cur = wf["base_value"]
        for it in wf["items"]:
            cur += it["shap"]
            pts.append(cur)
    lo, hi = min(pts), max(pts)
    pad = max((hi - lo) * 0.22, 0.4)
    return (lo - pad, hi + pad)


# ------------------------------------------------------------------
# TRANG 5: GIẢI THÍCH MÔ HÌNH (4 NHÓM CON)
# ------------------------------------------------------------------
def render_explain_page(
    is_early: bool,
    slug: str,
    official_name: str,
    official_tau: float,
    official_pipe,
    load_csv,
    load_json,
    load_splits,
):
    ds_name = "Early Stage UCI" if is_early else "CDC BRFSS 2015"
    feats = EARLY_STAGE_FEATURES if is_early else CDC_FEATURES
    vi_map = UCI_VI_LABELS if is_early else CDC_VI_LABELS

    sub = st.radio(
        "Chọn nhóm giải thích mô hình",
        EXPLAIN_SUBPAGES,
        horizontal=True,
        key="explain_subpage",
        label_visibility="collapsed",
    )
    st.write("")

    # --- Nhóm 1: Tổng quan SHAP ---
    if sub == EXPLAIN_SUBPAGES[0]:
        df_glob = load_csv("explain_global_uci.csv" if is_early else "explain_global_cdc.csv")
        df_fmap = load_csv("explain_feature_mapping.csv")
        top1 = df_glob.sort_values("Mean_Abs_SHAP", ascending=False).iloc[0]

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            render_kpi_card("Phương pháp", "Exact TreeSHAP", official_name, "target")
        with k2:
            render_kpi_card("Số đặc trưng", f"{len(df_glob)}", "Ánh xạ 1-1 sau tiền xử lý", "database")
        with k3:
            render_kpi_card("Mean |SHAP| cao nhất", f"{top1['Mean_Abs_SHAP']:.4f}", str(top1["Label_VI"]).split("(")[0].strip(), "trend")

        st.write("")
        with st.container(border=True):
            c1, c2 = st.columns([2.2, 1.0], vertical_alignment="center")
            c1.markdown(f"**Độ lớn đóng góp toàn cục — {ds_name}**")
            max_k = len(df_glob)
            top_k = c2.slider("Số đặc trưng hiển thị", 5, max_k, min(10, max_k), key=f"shap_topk_{slug}")
            st.plotly_chart(fig_global_shap_bar(df_glob, top_k=top_k), width="stretch", config={"displayModeBar": False})

        render_notice_strip(
            "<strong>Lưu ý:</strong> <code>Mean |TreeSHAP|</code> chỉ phản ánh độ lớn đóng góp trung bình vào log-odds đầu ra của mô hình "
            "(không phải hướng tác động, không phải tỷ lệ gây bệnh hay quan hệ nhân quả)."
        )

        # Keep existing local TP/TN showcase inside clean card/expander
        with st.expander("Xem bảng Mean |TreeSHAP| đầy đủ, giải thích cục bộ TP/TN gốc & kiểm toán ánh xạ 37/37 cột"):
            st.dataframe(
                df_glob[["Label_VI", "Original_Feature", "Mean_Abs_SHAP", "Direction_Note", "Native_Importance (%)"]],
                hide_index=True,
                width="stretch",
            )
            p_loc = RESULTS_CHARTS_DIR / "explain_local_cases_uci_cdc.png"
            if p_loc.exists():
                st.image(str(p_loc), caption="Giải thích cục bộ 4 hồ sơ tiêu biểu (TP & TN trên UCI và CDC)", width="stretch")
            st.dataframe(df_fmap[df_fmap["Dataset"] == slug], hide_index=True, width="stretch")

    # --- Nhóm 2: Permutation Importance ---
    elif sub == EXPLAIN_SUBPAGES[1]:
        df_rk = load_csv("xai_shap_vs_perm_rank_comparison.csv")
        df_sub = df_rk[df_rk["Dataset"] == slug].copy()
        n_neg = int((df_sub["Perm_AUC_Mean"] < 0).sum())
        n_std0 = int((df_sub["Perm_AUC_Std"] == 0).sum())
        max_shift = int(df_sub["Rank_Diff (Perm-SHAP)"].abs().max())

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            render_kpi_card("Số lần xáo trộn", "15", "±1 Std (không phải 95% CI)", "sliders")
        with k2:
            render_kpi_card("Giá trị âm / Std = 0", f"{n_neg} / {n_std0}", f"Trên {len(df_sub)} đặc trưng", "info")
        with k3:
            render_kpi_card("Lệch thứ hạng tối đa", f"{max_shift} bậc", "SHAP vs Permutation", "trend")

        st.write("")
        with st.container(border=True):
            st.markdown(f"**Permutation Importance (±1 Std) — {ds_name}**")
            st.caption("Đỏ: giá trị âm · Xám: bằng 0 · Teal: dương · Đường thẳng tại 0")
            st.plotly_chart(fig_perm_importance_errbar(df_sub), width="stretch", config={"displayModeBar": False})

        render_notice_strip(
            "<strong>Giải thích khác biệt:</strong> <code>±1 Std</code> qua 15 lần xáo trộn <strong>không phải khoảng tin cậy 95%</strong>. "
            "Hai phương pháp đo lường theo cơ chế khác nhau nên thứ hạng có thể khác biệt; tương quan/dư thừa đặc trưng là một <em>giả thuyết hợp lý</em> chứ chưa phải nguyên nhân chắc chắn duy nhất."
        )

        with st.container(border=True):
            st.markdown("**Bảng so sánh thứ hạng SHAP vs Permutation**")
            st.dataframe(
                df_sub[["Label_VI", "Original_Feature", "Mean_Abs_SHAP", "SHAP_Rank", "Perm_AUC_Mean", "Perm_AUC_Std", "Perm_Rank", "Rank_Diff (Perm-SHAP)", "Perm_Note"]],
                hide_index=True,
                width="stretch",
            )

    # --- Nhóm 3: Phân tích theo nhóm ---
    elif sub == EXPLAIN_SUBPAGES[2]:
        df_sub_ci = load_csv("subgroup_bootstrap_ci95.csv")
        df_gap = load_csv("subgroup_gap_summary.csv")
        axis = st.radio("Chọn trục phân nhóm:", ["Giới tính", "Nhóm tuổi"], horizontal=True, key=f"sg_axis_{slug}")
        sf = df_sub_ci[(df_sub_ci["Dataset"] == slug) & (df_sub_ci["Phân nhóm"] == axis)].copy()
        gf = df_gap[(df_gap["Dataset"] == slug) & (df_gap["Phân nhóm"] == axis)]

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown(f"**Recall & Specificity theo {axis} — {ds_name}**")
                st.plotly_chart(fig_subgroup_bars(sf), width="stretch", config={"displayModeBar": False})
        with c2:
            with st.container(border=True):
                st.markdown(f"**Forest Plot CI 95% theo {axis} (Group Bootstrap)**")
                st.plotly_chart(fig_subgroup_forest_plotly(sf), width="stretch", config={"displayModeBar": False})

        render_notice_strip(
            "<strong>Cảnh báo khoa học:</strong> Không khẳng định mô hình công bằng hay thiên lệch chỉ dựa trên chênh lệch giá trị điểm. "
            + ("Trên UCI, nhóm Nữ chỉ có <code>N = 4</code> mẫu âm (<code>0/4</code> đúng âm) → Bootstrap suy biến <code>[0.0000, 0.0000]</code>."
               if is_early else "Trên CDC, cần xét đồng thời cả độ nhạy nhóm tuổi trẻ (<code>18–44</code>) và độ đặc hiệu nhóm cao tuổi (<code>≥75</code>).")
        )

        with st.expander("Xem bảng chi tiết cỡ mẫu, P, N, TP, TN, FP, FN, cảnh báo & biểu đồ 300 DPI gốc"):
            st.dataframe(
                sf[["Nhóm phụ", "n", "n_groups_X", "Số dương (P)", "Số âm (N)", "TP", "TN", "FP", "FN", "Recall", "Recall_CI95_Lower", "Recall_CI95_Upper", "Recall_Flag", "Specificity", "Spec_CI95_Lower", "Spec_CI95_Upper", "Spec_Flag"]],
                hide_index=True,
                width="stretch",
            )
            st.dataframe(gf, hide_index=True, width="stretch")
            for fn in ["subgroup_fairness_age_gender.png", "subgroup_bootstrap_ci95.png"]:
                fp = RESULTS_CHARTS_DIR / fn
                if fp.exists():
                    st.image(str(fp), caption=fn, width="stretch")

    # --- Nhóm 4: Khám phá FN/FP ---
    else:
        X_te_cur, y_te_cur, _ = load_splits(is_early)
        pos_i = list(official_pipe.classes_).index(1)
        p_te = official_pipe.predict_proba(X_te_cur)[:, pos_i]
        y_arr = y_te_cur.to_numpy(dtype=int)
        pred_arr = (p_te >= official_tau).astype(int)
        fn_pos = np.where((y_arr == 1) & (pred_arr == 0))[0]
        fp_pos = np.where((y_arr == 0) & (pred_arr == 1))[0]

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            render_kpi_card("Tổng False Negative (FN)", f"{len(fn_pos):,}", "Bỏ sót người bệnh", "target")
        with k2:
            render_kpi_card("Tổng False Positive (FP)", f"{len(fp_pos):,}", "Báo động giả", "info")
        with k3:
            render_kpi_card("Ngưỡng chính thức (τ*)", f"{official_tau:.2f}", "Chưa làm tròn khi phân loại", "sliders")

        st.write("")
        err_kind = st.radio("Loại sai sót:", ["False Negative (FN)", "False Positive (FP)"], horizontal=True, key=f"exp_err_kind_{slug}")
        is_fn = err_kind.startswith("False Negative")
        arr_pos = fn_pos if is_fn else fp_pos

        if len(arr_pos) == 0:
            st.info("Không có hồ sơ thuộc loại sai sót này trên tập Test nội bộ.")
        else:
            order = np.argsort(np.abs(p_te[arr_pos] - official_tau))
            sorted_pos = arr_pos[order]
            labels = [
                f"Hồ sơ #{int(X_te_cur.index[p])} · p = {p_te[p]:.5f} · |p − τ*| = {abs(p_te[p] - official_tau):.5f}"
                for p in sorted_pos[:200]
            ]
            chosen = st.selectbox("Chọn hồ sơ (gần ngưỡng τ* nhất xếp trước):", labels, key=f"exp_err_sel_{slug}_{'fn' if is_fn else 'fp'}")
            cp = int(sorted_pos[labels.index(chosen)])
            x_df = X_te_cur.iloc[[cp]]
            p_val = float(p_te[cp])

            m1, m2, m3, m4 = st.columns(4, gap="small")
            m1.metric("Thực tế / Dự đoán", f"{int(y_arr[cp])} / {int(pred_arr[cp])}")
            m2.metric("Xác suất gốc (p)", f"{p_val:.6f}")
            m3.metric("Ngưỡng chính thức (τ*)", f"{official_tau:.2f}")
            m4.metric("Khoảng cách (p − τ*)", f"{p_val - official_tau:+.6f}")

            sv, bv, _ = compute_exact_treeshap(official_pipe, x_df, slug)
            wf = build_waterfall_data(sv[0], float(bv[0]), feats, vi_map, x_df.iloc[0].to_dict(), top_k=8)
            with st.container(border=True):
                st.plotly_chart(
                    fig_shap_waterfall_plotly(wf, f"SHAP Waterfall — {'FN' if is_fn else 'FP'} #{int(X_te_cur.index[cp])}", p_val, official_tau),
                    width="stretch",
                    config={"displayModeBar": False},
                )

            render_notice_strip(
                "<strong>Giới hạn diễn giải:</strong> SHAP giải thích đóng góp vào <em>đầu ra mô hình</em>, không chứng minh nguyên nhân mắc bệnh và không tự xác định nguyên nhân gốc gây dự đoán sai. Không dùng hồ sơ FN/FP để chọn lại ngưỡng hay sửa mô hình."
            )
            with st.expander("Xem bảng đặc trưng đầu vào của hồ sơ"):
                rows = [{"Đặc trưng": vi_map[c], "Tên cột": c, "Giá trị": str(x_df.iloc[0][c]), "SHAP (log-odds)": round(float(sv[0, i]), 5)} for i, c in enumerate(feats)]
                st.dataframe(pd.DataFrame(rows).sort_values("SHAP (log-odds)", key=lambda s: s.abs(), ascending=False), hide_index=True, width="stretch")


# ------------------------------------------------------------------
# TRANG 6: SÀNG LỌC VÀ DỰ ĐOÁN (2 CHẾ ĐỘ CON)
# ------------------------------------------------------------------
def render_predict_page(
    is_early: bool,
    slug: str,
    official_name: str,
    official_tau: float,
    official_pipe,
    bundle: dict,
    model_options: list[str],
    early_symptom_groups: dict,
    all_symptoms_flat: list,
    early_preset_high: dict,
    early_preset_low: dict,
    cdc_preset_high: dict,
    cdc_preset_low: dict,
    cdc_genhlth_labels: dict,
    cdc_age_labels: dict,
    cdc_edu_labels: dict,
    cdc_income_labels: dict,
    official_mode_label: str,
    compare_all_label: str,
    get_prob_fn,
):
    feats = EARLY_STAGE_FEATURES if is_early else CDC_FEATURES
    vi_map = UCI_VI_LABELS if is_early else CDC_VI_LABELS

    def _apply_es(preset: dict):
        st.session_state["es_Age"] = preset["Age"]
        st.session_state["es_Gender"] = preset["Gender"]
        for col, _ in all_symptoms_flat:
            st.session_state[f"es_{col}"] = preset[col]

    def _apply_cdc(preset: dict):
        for k, v in preset.items():
            st.session_state[f"cdc_{k}"] = v

    if is_early and "es_Age" not in st.session_state:
        _apply_es(early_preset_high)
    if not is_early and "cdc_BMI" not in st.session_state:
        _apply_cdc(cdc_preset_low)

    # Top controls row: Mode selector + Inference model selector
    c_m1, c_m2 = st.columns([1.45, 1.35], vertical_alignment="center")
    mode = c_m1.radio("Chế độ sàng lọc", PREDICT_MODES, horizontal=True, key="pred_mode", label_visibility="collapsed")
    model_choice = c_m2.selectbox("Chế độ suy luận", model_options, key="sb_model_choice", label_visibility="collapsed")
    st.write("")

    def _build_current_row_early(prefix: str = "es_") -> dict:
        row = {"Age": int(st.session_state[f"{prefix}Age"]), "Gender": st.session_state[f"{prefix}Gender"]}
        for ck, _ in all_symptoms_flat:
            row[ck] = "Yes" if st.session_state[f"{prefix}{ck}"] else "No"
        return row

    def _build_current_row_cdc(prefix: str = "cdc_") -> dict:
        return {
            "BMI": int(st.session_state[f"{prefix}BMI"]),
            "GenHlth": int(st.session_state[f"{prefix}GenHlth"]),
            "MentHlth": int(st.session_state[f"{prefix}MentHlth"]),
            "PhysHlth": int(st.session_state[f"{prefix}PhysHlth"]),
            "Age": int(st.session_state[f"{prefix}Age"]),
            "Education": int(st.session_state[f"{prefix}Education"]),
            "Income": int(st.session_state[f"{prefix}Income"]),
            "HighBP": int(st.session_state[f"{prefix}HighBP"]),
            "HighChol": int(st.session_state[f"{prefix}HighChol"]),
            "CholCheck": int(st.session_state[f"{prefix}CholCheck"]),
            "Smoker": int(st.session_state[f"{prefix}Smoker"]),
            "Stroke": int(st.session_state[f"{prefix}Stroke"]),
            "HeartDiseaseorAttack": int(st.session_state[f"{prefix}HeartDiseaseorAttack"]),
            "PhysActivity": int(st.session_state[f"{prefix}PhysActivity"]),
            "Fruits": int(st.session_state[f"{prefix}Fruits"]),
            "Veggies": int(st.session_state[f"{prefix}Veggies"]),
            "HvyAlcoholConsump": int(st.session_state[f"{prefix}HvyAlcoholConsump"]),
            "AnyHealthcare": int(st.session_state[f"{prefix}AnyHealthcare"]),
            "NoDocbcCost": int(st.session_state[f"{prefix}NoDocbcCost"]),
            "DiffWalk": int(st.session_state[f"{prefix}DiffWalk"]),
            "Sex": 1 if st.session_state[f"{prefix}Sex"] == "Nam" else 0,
        }

    # --- Chế độ 1: Phân tích một hồ sơ (bố cục 55% / 45%) ---
    if mode == PREDICT_MODES[0]:
        col_in, col_out = st.columns([1.22, 1.0], gap="large")
        with col_in:
            with st.container(border=True):
                if is_early:
                    st.markdown("**Phiếu nhập liệu — 16 đặc trưng Early Stage UCI**")
                    p1, p2, p3 = st.columns(3)
                    p1.button("Mẫu nguy cơ cao", key="btn_es_high", on_click=_apply_es, args=(early_preset_high,), width="stretch")
                    p2.button("Mẫu nguy cơ thấp", key="btn_es_low", on_click=_apply_es, args=(early_preset_low,), width="stretch")
                    p3.button("Khôi phục mặc định", key="btn_es_reset", on_click=_apply_es, args=(early_preset_low,), width="stretch")
                    g1, g2 = st.columns([1.4, 1.0])
                    g1.slider("Tuổi (16–90)", 16, 90, key="es_Age")
                    g2.radio("Giới tính", ["Male", "Female"], format_func=lambda x: "Nam" if x == "Male" else "Nữ", horizontal=True, key="es_Gender")
                    for grp_title, items in early_symptom_groups.items():
                        st.markdown(f"**{grp_title}**")
                        tc = st.columns(2)
                        for i, (ck, lbl) in enumerate(items):
                            tc[i % 2].toggle(lbl, key=f"es_{ck}")
                    st.button("Phân tích hồ sơ", type="primary", key="btn_predict_early", width="stretch")
                else:
                    st.markdown("**Phiếu nhập liệu — 21 chỉ số CDC BRFSS 2015**")
                    p1, p2, p3 = st.columns(3)
                    p1.button("Mẫu nguy cơ cao", key="btn_cdc_high", on_click=_apply_cdc, args=(cdc_preset_high,), width="stretch")
                    p2.button("Mẫu nguy cơ thấp", key="btn_cdc_low", on_click=_apply_cdc, args=(cdc_preset_low,), width="stretch")
                    p3.button("Khôi phục mặc định", key="btn_cdc_reset", on_click=_apply_cdc, args=(cdc_preset_low,), width="stretch")
                    st.markdown("**Bệnh nền & Thể trạng**")
                    c1, c2 = st.columns(2)
                    c1.toggle("Tăng huyết áp (HighBP)", key="cdc_HighBP")
                    c2.toggle("Mỡ máu cao (HighChol)", key="cdc_HighChol")
                    c1.toggle("Kiểm tra cholesterol 5 năm qua", key="cdc_CholCheck")
                    c2.toggle("Tiền sử đột quỵ (Stroke)", key="cdc_Stroke")
                    c1.toggle("Bệnh tim mạch", key="cdc_HeartDiseaseorAttack")
                    c2.toggle("Khó khăn đi bộ (DiffWalk)", key="cdc_DiffWalk")
                    n1, n2 = st.columns(2)
                    n1.number_input("BMI (12–98)", 12, 98, step=1, key="cdc_BMI")
                    n2.slider("Sức khỏe chung (1–5)", 1, 5, key="cdc_GenHlth")
                    n1.slider("Ngày thể chất kém / 30 ngày", 0, 30, key="cdc_PhysHlth")
                    n2.slider("Ngày tinh thần kém / 30 ngày", 0, 30, key="cdc_MentHlth")
                    st.markdown("**Lối sống & Nhân khẩu học**")
                    l1, l2 = st.columns(2)
                    l1.toggle("Hút ≥ 100 điếu thuốc", key="cdc_Smoker")
                    l2.toggle("Vận động thể chất", key="cdc_PhysActivity")
                    l1.toggle("Ăn trái cây hằng ngày", key="cdc_Fruits")
                    l2.toggle("Ăn rau xanh hằng ngày", key="cdc_Veggies")
                    l1.toggle("Uống rượu bia nặng", key="cdc_HvyAlcoholConsump")
                    l2.toggle("Có bảo hiểm y tế", key="cdc_AnyHealthcare")
                    l1.toggle("Từng bỏ khám vì chi phí", key="cdc_NoDocbcCost")
                    l2.radio("Giới tính", ["Nam", "Nữ"], horizontal=True, key="cdc_Sex")
                    d1, d2, d3 = st.columns(3)
                    d1.slider("Nhóm tuổi (1–13)", 1, 13, key="cdc_Age")
                    d2.slider("Học vấn (1–6)", 1, 6, key="cdc_Education")
                    d3.slider("Thu nhập (1–8)", 1, 8, key="cdc_Income")
                    st.button("Phân tích hồ sơ CDC", type="primary", key="btn_predict_cdc", width="stretch")

        row_cur = _build_current_row_early() if is_early else _build_current_row_cdc()
        input_df = prepare_early_stage_inference_df(row_cur) if is_early else prepare_cdc_inference_df(row_cur)

        # Evaluate selected inference mode (never using rounded prob for label!)
        is_off = (model_choice == official_mode_label)
        is_cmp8 = (model_choice == compare_all_label)
        rows_8 = None
        if is_off:
            prob = get_prob_fn(official_pipe, input_df)
            active_tau = official_tau
            active_lbl = official_name
        elif is_cmp8:
            probs_8, rows_8 = [], []
            for mn, mp in bundle.items():
                p_m = get_prob_fn(mp, input_df)
                probs_8.append(p_m)
                rows_8.append({"Mô hình": mn, "Điểm dự đoán (%)": round(p_m * 100.0, 2), "Nhãn (τ=0.50)": 1 if p_m >= DECISION_THRESHOLD else 0})
            prob = float(np.mean(probs_8))
            active_tau = DECISION_THRESHOLD
            active_lbl = "Trung bình 8 mô hình baseline"
        else:
            prob = get_prob_fn(bundle[model_choice], input_df)
            active_tau = DECISION_THRESHOLD
            active_lbl = model_choice

        pred_cls = 1 if prob >= active_tau else 0

        with col_out:
            with st.container(border=True):
                st.markdown("**Kết quả phân tích mô hình**")
                st.plotly_chart(fig_risk_gauge_plotly(prob * 100.0, active_tau * 100.0), width="stretch", config={"displayModeBar": False})
                cls_css = "risk-banner-high" if pred_cls == 1 else "risk-banner-low"
                cls_txt = "Vượt ngưỡng phân loại chính thức (Nhãn 1)" if pred_cls == 1 else "Dưới ngưỡng phân loại (Nhãn 0 — không khẳng định an toàn)"
                st.markdown(f'<div class="risk-banner {cls_css}"><div class="risk-banner-title">{cls_txt}</div><div class="risk-banner-desc">Mô hình: {active_lbl} · Điểm gốc: {prob:.5f} · τ = {active_tau:.2f} · Δ = {prob - active_tau:+.5f}</div></div>', unsafe_allow_html=True)

                if not is_early:
                    p_sim14 = bayes_prior_shift_prob(prob, 0.50, 0.14)
                    st.caption(f"Quy đổi mô phỏng Bayes Prior Shift (giả định cộng đồng 14%, Label Shift): **{p_sim14*100:.1f}%** — không phải xác suất lâm sàng.")
                else:
                    st.caption("Điểm phản ánh phân phối mẫu bệnh viện UCI (`61.5%` dương tính) — không đồng nhất với xác suất cộng đồng.")

                if is_off:
                    sv_loc, bv_loc, _ = compute_exact_treeshap(official_pipe, input_df, slug)
                    wf_loc = build_waterfall_data(sv_loc[0], float(bv_loc[0]), feats, vi_map, input_df.iloc[0].to_dict(), top_k=8)
                    top3 = sorted(zip(feats, sv_loc[0]), key=lambda x: abs(x[1]), reverse=True)[:3]
                    st.markdown("**3 đặc trưng tác động mạnh nhất (log-odds)**")
                    for ck, sv_v in top3:
                        st.markdown(f"- {vi_map[ck].split('(')[0].strip()}: `{sv_v:+.3f}`")

                render_notice_strip(
                    "Kết quả chỉ phục vụ học thuật trên dữ liệu cắt ngang; <strong>không phải chẩn đoán y khoa</strong> và không thay thế xét nghiệm FPG/HbA1c."
                )

        # Below row: Interactive SHAP Waterfall or 8-model comparison
        if is_off:
            with st.container(border=True):
                st.plotly_chart(
                    fig_shap_waterfall_plotly(wf_loc, f"SHAP Waterfall — {official_name}", prob, active_tau),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            with st.expander("Xem bảng đóng góp TreeSHAP đầy đủ (log-odds)"):
                st.dataframe(
                    pd.DataFrame([{"Đặc trưng": vi_map[c], "Tên cột": c, "Giá trị": str(input_df.iloc[0][c]), "SHAP (log-odds)": round(float(sv_loc[0, i]), 5)} for i, c in enumerate(feats)]).sort_values("SHAP (log-odds)", key=lambda s: s.abs(), ascending=False),
                    hide_index=True,
                    width="stretch",
                )
        elif is_cmp8 and rows_8 is not None:
            with st.container(border=True):
                st.markdown("**Đối chiếu 8 mô hình baseline (không thay thế mô hình chính thức)**")
                df8 = pd.DataFrame(rows_8)
                st.plotly_chart(fig_8model_prob_plotly(df8, active_tau * 100.0), width="stretch", config={"displayModeBar": False})
                st.latex(r"\bar{p} = \frac{1}{8}\sum_{i=1}^{8} p_i")
                st.dataframe(df8, hide_index=True, width="stretch")

    # --- Chế độ 2: So sánh hai hồ sơ A/B ---
    else:
        cur_a_dict = _build_current_row_early() if is_early else _build_current_row_cdc()
        df_a = prepare_early_stage_inference_df(cur_a_dict) if is_early else prepare_cdc_inference_df(cur_a_dict)
        b_key = f"profile_b_{slug}"
        if b_key not in st.session_state:
            st.session_state[b_key] = dict(cur_a_dict)

        def _copy_ab(k=b_key, src=dict(cur_a_dict)):
            st.session_state[k] = dict(src)

        c_b1, c_b2 = st.columns(2)
        c_b1.button("Sao chép hồ sơ A → Hồ sơ B", key=f"btn_copy_ab_{slug}", on_click=_copy_ab, width="stretch")
        c_b2.button("Khôi phục Hồ sơ B về A", key=f"btn_reset_ab_{slug}", on_click=_copy_ab, width="stretch")

        b_cur = dict(st.session_state[b_key])
        with st.container(border=True):
            st.markdown("**Điều chỉnh đặc trưng Hồ sơ B (giả định mô phỏng)**")
            if is_early:
                r1 = st.columns(4)
                b_cur["Age"] = int(r1[0].number_input("Tuổi (B)", 16, 90, int(b_cur["Age"]), key="ab_es_age"))
                b_cur["Gender"] = r1[1].selectbox("Giới tính (B)", ["Male", "Female"], index=0 if b_cur["Gender"] == "Male" else 1, key="ab_es_gender")
                b_cur["Polyuria"] = r1[2].selectbox("Polyuria (B)", ["No", "Yes"], index=0 if b_cur["Polyuria"] == "No" else 1, key="ab_es_polyu")
                b_cur["Polydipsia"] = r1[3].selectbox("Polydipsia (B)", ["No", "Yes"], index=0 if b_cur["Polydipsia"] == "No" else 1, key="ab_es_polyd")
                r2 = st.columns(4)
                b_cur["sudden weight loss"] = r2[0].selectbox("Sụt cân đột ngột (B)", ["No", "Yes"], index=0 if b_cur["sudden weight loss"] == "No" else 1, key="ab_es_swl")
                b_cur["Itching"] = r2[1].selectbox("Ngứa da (B)", ["No", "Yes"], index=0 if b_cur["Itching"] == "No" else 1, key="ab_es_itch")
                b_cur["Irritability"] = r2[2].selectbox("Dễ cáu gắt (B)", ["No", "Yes"], index=0 if b_cur["Irritability"] == "No" else 1, key="ab_es_irr")
                b_cur["Obesity"] = r2[3].selectbox("Béo phì (B)", ["No", "Yes"], index=0 if b_cur["Obesity"] == "No" else 1, key="ab_es_obe")
                st.session_state[b_key] = dict(b_cur)
                df_b = prepare_early_stage_inference_df(b_cur)
            else:
                r1 = st.columns(4)
                b_cur["BMI"] = int(r1[0].number_input("BMI (B)", 12, 98, int(b_cur["BMI"]), key="ab_cdc_bmi"))
                b_cur["GenHlth"] = int(r1[1].slider("GenHlth 1–5 (B)", 1, 5, int(b_cur["GenHlth"]), key="ab_cdc_gen"))
                b_cur["Age"] = int(r1[2].slider("Nhóm tuổi 1–13 (B)", 1, 13, int(b_cur["Age"]), key="ab_cdc_age"))
                b_cur["HighBP"] = int(r1[3].toggle("HighBP (B)", value=bool(b_cur["HighBP"]), key="ab_cdc_bp"))
                r2 = st.columns(4)
                b_cur["HighChol"] = int(r2[0].toggle("HighChol (B)", value=bool(b_cur["HighChol"]), key="ab_cdc_chol"))
                b_cur["PhysActivity"] = int(r2[1].toggle("PhysActivity (B)", value=bool(b_cur["PhysActivity"]), key="ab_cdc_pa"))
                b_cur["DiffWalk"] = int(r2[2].toggle("DiffWalk (B)", value=bool(b_cur["DiffWalk"]), key="ab_cdc_dw"))
                b_cur["HeartDiseaseorAttack"] = int(r2[3].toggle("Tim mạch (B)", value=bool(b_cur["HeartDiseaseorAttack"]), key="ab_cdc_hd"))
                st.session_state[b_key] = dict(b_cur)
                df_b = prepare_cdc_inference_df(b_cur)

        cmp_res = compare_two_profiles(official_pipe, df_a, df_b, slug, official_tau)
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Hồ sơ A", f"{cmp_res['prob_a']*100:.2f}%", f"Nhãn {cmp_res['label_a']} (chưa làm tròn)", "sliders")
        with k2:
            render_kpi_card("Hồ sơ B", f"{cmp_res['prob_b']*100:.2f}%", f"Nhãn {cmp_res['label_b']} (chưa làm tròn)", "target")
        with k3:
            render_kpi_card("Chênh lệch (B − A)", f"{cmp_res['delta_prob_pp']:+.2f} đpt", f"{len(cmp_res['changed_features'])} đặc trưng thay đổi", "trend")
        with k4:
            render_kpi_card("Ngưỡng chính thức", f"{official_tau:.2f}", official_name, "shield")

        render_notice_strip(
            "Đây là <strong>mô phỏng độ nhạy đầu ra của mô hình</strong> (giả định thay đổi đặc trưng), không phải hồ sơ bệnh nhân thật và không chứng minh hiệu quả điều trị hay quan hệ nhân quả."
        )

        if cmp_res["changed_features"]:
            with st.container(border=True):
                st.markdown("**Danh sách đặc trưng đã thay đổi (A → B)**")
                st.dataframe(pd.DataFrame(cmp_res["changed_features"]), hide_index=True, width="stretch")

        xr = _sync_x_range(cmp_res["wf_a"], cmp_res["wf_b"])
        w1, w2 = st.columns(2, gap="medium")
        with w1:
            with st.container(border=True):
                st.plotly_chart(fig_shap_waterfall_plotly(cmp_res["wf_a"], "Hồ sơ A (đồng bộ thang đo)", cmp_res["prob_a"], official_tau, x_range=xr), width="stretch", config={"displayModeBar": False})
        with w2:
            with st.container(border=True):
                st.plotly_chart(fig_shap_waterfall_plotly(cmp_res["wf_b"], "Hồ sơ B (đồng bộ thang đo)", cmp_res["prob_b"], official_tau, x_range=xr), width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("**Thay đổi đóng góp TreeSHAP theo đặc trưng (Δ SHAP = B − A)**")
            st.plotly_chart(fig_delta_shap_bar(cmp_res["delta_shap_df"], top_k=10), width="stretch", config={"displayModeBar": False})
        with st.expander("Xem bảng Δ SHAP đầy đủ"):
            st.dataframe(cmp_res["delta_shap_df"], hide_index=True, width="stretch")
