"""
Stage 3 redesigned Experiment page (Machine Learning Research Dashboard) for MediLife ML.
Replaces the long scrolling page with 7 crisp sub-views (rendering ONLY the active sub-view):
  1. So sánh mô hình (8 baseline)
  2. Tối ưu và lựa chọn
  3. SVM và Platt Scaling
  4. Stacking và OOF
  5. Threshold Optimization
  6. Calibration và Prior Shift
  7. Đánh giá Test và Bootstrap
"""
from pathlib import Path
import pandas as pd
import streamlit as st

from src.calibration_threshold import bayes_prior_shift_prob
from ui.charts_phase3 import (
    fig_bayes_prior_shift_curve,
    fig_bin_counts_uniform10,
    fig_bootstrap_forest_plotly,
    fig_calibration_comparison,
    fig_confusion_heatmap,
    fig_cv5_metric_selector,
    fig_meta_coefs,
    fig_reliability_uniform10,
    fig_stacking_ablation,
    fig_svm_c_sensitivity,
    fig_svm_oof_calibration,
    fig_svm_platt_sigmoids,
    fig_threshold_tradeoff,
    fig_tuning_9_options,
)
from ui.components import render_kpi_card, render_notice_strip

RESULTS_CHARTS_DIR = Path(__file__).resolve().parent.parent / "results" / "charts"

EXP_SUBPAGES = [
    "So sánh mô hình",
    "Tối ưu và lựa chọn",
    "SVM và Platt Scaling",
    "Stacking và OOF",
    "Threshold Optimization",
    "Calibration và Prior Shift",
    "Đánh giá Test và Bootstrap",
]


def render_experiment_page(
    is_early: bool,
    slug: str,
    cal_cfg: dict,
    best_cfgs: dict,
    load_csv,
    load_json,
):
    ds_name = "Early Stage UCI" if is_early else "CDC BRFSS 2015"
    official_name = cal_cfg[slug]["official_model"]
    official_tau = float(cal_cfg[slug]["chosen_threshold"])
    official_cal = cal_cfg[slug]["chosen_calibration"]

    sub_choice = st.radio(
        "Chọn nhóm kết quả thực nghiệm",
        EXP_SUBPAGES,
        horizontal=True,
        key="exp_subpage",
        label_visibility="collapsed",
    )
    st.write("")

    # ------------------------------------------------------------------
    # 1. SO SÁNH 8 MÔ HÌNH BASELINE
    # ------------------------------------------------------------------
    if sub_choice == EXP_SUBPAGES[0]:
        df_cv5 = load_csv(f"{slug}_cv5_summary.csv")
        top_auc_row = df_cv5.sort_values("ROC-AUC (Mean)", ascending=False).iloc[0]
        top_f1_row = df_cv5.sort_values("F1-Score (Mean)", ascending=False).iloc[0]

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Số mô hình", "8", "Baseline chuẩn hóa", "database")
        with k2:
            render_kpi_card("Số fold CV", "5", "StratifiedGroupKFold (Train)", "sliders")
        with k3:
            render_kpi_card("AUC cao nhất (CV5)", f"{top_auc_row['ROC-AUC (Mean)']:.4f}", str(top_auc_row["Mô hình"]), "trend")
        with k4:
            render_kpi_card("F1 cao nhất (CV5)", f"{top_f1_row['F1-Score (Mean)']:.4f}", str(top_f1_row["Mô hình"]), "target")

        st.write("")
        with st.container(border=True):
            c_h1, c_h2 = st.columns([2.2, 1.0], vertical_alignment="center")
            c_h1.markdown(f"**So sánh 8 mô hình baseline — {ds_name}**")
            metric_sel = c_h2.selectbox(
                "Chọn chỉ số",
                ["ROC-AUC", "Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "MCC"],
                index=0,
                key="exp_cv5_metric",
                label_visibility="collapsed",
            )
            st.plotly_chart(fig_cv5_metric_selector(df_cv5, metric_sel, highlight_model="XGBoost"), width="stretch", config={"displayModeBar": False})
            st.caption(
                f"Lưu ý: mô hình có `ROC-AUC` baseline cao nhất (`{top_auc_row['Mô hình']}`) **có thể khác** mô hình chính thức "
                f"được chọn sau bước tối ưu siêu tham số bằng `Screening_Score` (`{official_name}`)."
            )

        with st.expander("Xem bảng kết quả CV 5-fold chi tiết (Mean ± Std & thời gian chạy)"):
            cols = [
                "Mô hình", "ROC-AUC (Mean ± Std)", "F1-Score (Mean ± Std)", "Recall (Mean ± Std)",
                "Specificity (Mean ± Std)", "Accuracy (Mean ± Std)", "MCC (Mean ± Std)",
                "Gap ROC-AUC (Tr-Va)", "Tổng thời gian 5-fold (s)",
            ]
            st.dataframe(df_cv5[cols], hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # 2. TỐI ƯU VÀ LỰA CHỌN MÔ HÌNH
    # ------------------------------------------------------------------
    elif sub_choice == EXP_SUBPAGES[1]:
        df_tune = load_csv(f"{slug}_tuning_cv5.csv")
        sel_row = df_tune[df_tune["Phương án"] == official_name].iloc[0]

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Mô hình chính thức", official_name.replace(" (Tuned)", ""), "Chốt từ CV5 Train", "shield")
        with k2:
            render_kpi_card("Screening_Score", f"{sel_row['Screening_Score (CV5)']:.5f}", "Cao nhất trong 9 phương án", "trend")
        with k3:
            render_kpi_card("CV5 ROC-AUC", f"{sel_row['ROC-AUC (Mean)']:.4f}", f"Delta: {sel_row['Delta AUC (Sau-Trước)']:+.4f}", "target")
        with k4:
            render_kpi_card("CV5 F1-Score", f"{sel_row['F1-Score (Mean)']:.4f}", f"Gap AUC: {sel_row['Gap AUC (Tr-Va)']:+.4f}", "sliders")

        st.write("")
        with st.container(border=True):
            st.markdown(f"**So sánh 9 phương án sau tối ưu siêu tham số — {ds_name}**")
            st.caption("0% dùng tập Test · sắp xếp theo Screening_Score (CV5)")
            st.plotly_chart(fig_tuning_9_options(df_tune, official_name), width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("**Công thức `Screening_Score` & lý do chọn**")
            st.latex(r"\text{Screening\_Score} = 0.35\,\text{AUC} + 0.25\,\text{F1} + 0.25\,\text{Recall} + 0.15\,\text{Spec} - 0.10\,\max(0, \text{Gap}_{\text{AUC}}) - 0.10\,\text{Std}_{\text{AUC}}")
            hp_dict = best_cfgs[slug]["tuned_hyperparameters"].get("XGBoost", {}).get("best_params", {})
            hp_df = pd.DataFrame([{"Siêu tham số": k, "Giá trị tối ưu": str(v)} for k, v in hp_dict.items()])
            st.dataframe(hp_df, hide_index=True, width="stretch")

        with st.expander("Xem bảng chi tiết 9 phương án (trước & sau tối ưu)"):
            st.dataframe(
                df_tune[["Phương án", "Recall (Mean ± Std)", "Specificity (Mean ± Std)", "F1-Score (Mean ± Std)", "ROC-AUC (Mean ± Std)", "Gap AUC (Tr-Va)", "Delta AUC (Sau-Trước)", "Screening_Score (CV5)"]],
                hide_index=True,
                width="stretch",
            )

    # ------------------------------------------------------------------
    # 3. SVM VÀ PLATT SCALING
    # ------------------------------------------------------------------
    elif sub_choice == EXP_SUBPAGES[2]:
        df_svm = load_csv("svm_c_sensitivity_summary.csv")
        df_svm_sub = df_svm[df_svm["Dataset"] == slug].sort_values("C")
        pl_info = load_json("svm_platt_params.json")[slug]
        df_cal_bins = load_csv("svm_platt_oof_calibration.csv")
        df_cal_sub = df_cal_bins[df_cal_bins["Dataset"] == slug]
        base_c1 = df_svm_sub[df_svm_sub["C"] == 1.0].iloc[0]
        best_c = df_svm_sub.sort_values("ROC-AUC (Mean)", ascending=False).iloc[0]
        om = pl_info["oof_metrics_c1"]

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Baseline C = 1.0", f"{base_c1['ROC-AUC (Mean)']:.4f}", f"F1 {base_c1['F1-Score (Mean)']:.4f} · 0 lỗi hội tụ", "sliders")
        with k2:
            render_kpi_card(f"AUC cao nhất (C={best_c['C']})", f"{best_c['ROC-AUC (Mean)']:.4f}", f"Gap {best_c['Gap AUC Tr-Va (Mean)']:+.4f}", "trend")
        with k3:
            render_kpi_card("OOF Brier (Platt)", f"{om['OOF_Brier_Prob']:.4f}", f"ECE = {om['OOF_ECE_10bin_Prob']:.4f}", "shield")
        with k4:
            render_kpi_card("Số bộ hiệu chuẩn", f"{pl_info['n_calibrators']}", "Inner 3-fold _Sigmoid", "target")

        st.write("")
        with st.container(border=True):
            c_h1, c_h2 = st.columns([2.2, 1.0], vertical_alignment="center")
            c_h1.markdown(f"**Độ nhạy tham số C (thang log) — {ds_name} (0% Test)**")
            svm_m = c_h2.selectbox("Chỉ số SVM", ["ROC-AUC", "F1-Score", "F2-Score", "Recall", "Specificity"], key="svm_metric", label_visibility="collapsed")
            st.plotly_chart(fig_svm_c_sensitivity(df_svm_sub, svm_m), width="stretch", config={"displayModeBar": False})

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**3 đường sigmoid Platt Scaling theo fold**")
                st.caption("P(y=1 | s_k) = 1 / (1 + exp(a_k·s_k + b_k)) · trung bình 3 fold")
                st.plotly_chart(fig_svm_platt_sigmoids(pl_info), width="stretch", config={"displayModeBar": False})
        with c2:
            with st.container(border=True):
                st.markdown("**OOF Calibration Curve (SVM C = 1.0)**")
                st.caption(f"AUC (Prob) = {om['OOF_ROC_AUC_Prob']:.4f} · AUC (Raw Score) = {om['OOF_ROC_AUC_RawDecisionScore']:.4f}")
                st.plotly_chart(fig_svm_oof_calibration(df_cal_sub), width="stretch", config={"displayModeBar": False})

        render_notice_strip(
            "<strong>Nhận xét trung thực:</strong> "
            + ("Trên UCI (`416` mẫu Train), `C = 1.0` không phải tối ưu (`C = 0.01` cao AUC nhất, `C = 0.10` cao F1 nhất), nhưng độ lệch chuẩn 5-fold còn lớn nên không khẳng định khác biệt có ý nghĩa thống kê." if is_early
               else "Trên CDC (`56.552` mẫu Train), mô hình tuyến tính gần như bất biến theo `C` (`AUC = 0.8240–0.8241`, `Gap = +0.0004`).")
        )

        with st.expander("Xem bảng chi tiết theo C, tham số (a_, b_), hồ sơ minh họa & biểu đồ 300 DPI gốc"):
            st.dataframe(df_svm_sub[["C", "ROC-AUC (Mean ± Std)", "F1-Score (Mean ± Std)", "F2-Score (Mean ± Std)", "Recall (Mean ± Std)", "Specificity (Mean ± Std)", "Gap AUC Tr-Va (Mean ± Std)", "Tổng thời gian 5-fold (s)", "Số cảnh báo hội tụ"]], hide_index=True, width="stretch")
            st.markdown("**Tham số hiệu chuẩn 3 fold (`_SigmoidCalibration`)**")
            st.dataframe(pd.DataFrame(pl_info["folds"])[["fold", "a", "b", "n_iter", "C", "loss", "penalty"]], hide_index=True, width="stretch")
            ex = pl_info["worked_train_example"]
            st.markdown(f"**Minh họa hồ sơ `X_train` #{ex['original_df_index']} (y = {ex['actual_label']}) → trung bình `p = {ex['mean_prob']:.4f}`**")
            st.dataframe(pd.DataFrame(ex["fold_trace"]), hide_index=True, width="stretch")
            for fn in ["svm_c_sensitivity_log.png", "svm_platt_scaling_analysis.png"]:
                fp = RESULTS_CHARTS_DIR / fn
                if fp.exists():
                    st.image(str(fp), caption=fn, width="stretch")

    # ------------------------------------------------------------------
    # 4. STACKING VÀ OOF
    # ------------------------------------------------------------------
    elif sub_choice == EXP_SUBPAGES[3]:
        df_st_sum = load_csv("stacking_ablation_summary.csv")
        df_st_sub = df_st_sum[df_st_sum["Dataset"] == slug]
        df_st_delta = load_csv("stacking_ablation_delta_vs_a.csv")
        df_st_audit = load_csv("stacking_oof_audit.csv")
        m_info = load_json("stacking_meta_learner_analysis.json")[slug]
        ex = m_info["worked_train_example"]

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Base Learners", "3", "LR · RF (d=8) · LGBM (d=5)", "database")
        with k2:
            render_kpi_card("Meta Learner", "LR", "class_weight='balanced'", "sliders")
        with k3:
            render_kpi_card("Cấu hình Ablation", "4", "A / B / C / D (5-fold CV)", "target")
        with k4:
            render_kpi_card("Chồng lặp OOF", "0", "40/40 fold sạch nhóm X", "shield")

        st.write("")
        p_arch = RESULTS_CHARTS_DIR / "stacking_architecture_diagram.png"
        if p_arch.exists():
            with st.container(border=True):
                st.markdown("**Sơ đồ kiến trúc Stacking 2 tầng**")
                st.image(str(p_arch), width="stretch")

        c1, c2 = st.columns([1.45, 1.0], gap="medium")
        with c1:
            with st.container(border=True):
                sh1, sh2 = st.columns([1.9, 1.0], vertical_alignment="center")
                sh1.markdown(f"**Ablation Study 4 cấu hình — {ds_name}**")
                st_m = sh2.selectbox("Chỉ số Ablation", ["ROC-AUC", "F1-Score", "F2-Score", "Recall", "Specificity"], key="st_metric", label_visibility="collapsed")
                st.plotly_chart(fig_stacking_ablation(df_st_sub, st_m), width="stretch", config={"displayModeBar": False})
                st.caption("Lưu ý: thời gian là tổng thời gian wall-clock 5-fold (tái sử dụng Base Learner trong cùng 1 outer fold).")
        with c2:
            with st.container(border=True):
                st.markdown("**Hệ số Meta Learner (`coef_`)**")
                st.caption("Không diễn giải hệ số thành % đóng góp (đa cộng tuyến cao)")
                st.plotly_chart(fig_meta_coefs(m_info), width="stretch", config={"displayModeBar": False})

        with st.expander("Xem minh họa tính tay, tương quan Base Learner, kiểm toán OOF & Δ từng fold"):
            st.markdown(f"**Minh họa hồ sơ `X_train` #{ex['original_df_index']} (y = {ex['actual_label']}): `z = {ex['meta_logit_z']:+.6f}` → `sigmoid = {ex['manual_sigmoid_prob']:.6f}` (`|Δ| = {ex['abs_diff']:.2e}`)**")
            st.dataframe(pd.DataFrame(ex["base_trace"]), hide_index=True, width="stretch")
            st.markdown("**Tương quan cặp dự đoán Base Learner trên `X_train`**")
            st.dataframe(pd.DataFrame(m_info["base_prediction_correlation_train"]), width="stretch")
            st.markdown("**Kiểm toán cấu trúc OOF (Outer 5-fold)**")
            st.dataframe(
                df_st_audit[(df_st_audit["Dataset"] == slug) & (df_st_audit["Level"] == "Outer")][
                    ["Outer_Fold", "n_train", "n_val", "n_groups_train", "n_groups_val", "group_overlap", "x_overlap", "oof_count_min", "oof_count_max", "oof_missing", "oof_invalid", "meta_matrix_shape", "label_aligned"]
                ],
                hide_index=True,
                width="stretch",
            )
            st.markdown("**Chênh lệch từng fold so với cấu hình A**")
            st.dataframe(df_st_delta[df_st_delta["Dataset"] == slug], hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # 5. THRESHOLD OPTIMIZATION
    # ------------------------------------------------------------------
    elif sub_choice == EXP_SUBPAGES[4]:
        df_sw = load_csv(f"{slug}_threshold_sweep_oof.csv")
        df_gap = load_csv("oof_vs_test_specificity_gap.csv")
        spec_floor = float(cal_cfg[slug]["oof_strategies"]["spec_floor"])
        thr_key = f"thr_explore_{slug}"
        if thr_key not in st.session_state:
            st.session_state[thr_key] = round(official_tau, 2)

        def _reset_thr(k=thr_key, v=round(official_tau, 2)):
            st.session_state[k] = v

        with st.container(border=True):
            s1, s2 = st.columns([3.0, 1.0], vertical_alignment="bottom")
            with s1:
                t_exp = st.slider(
                    "Ngưỡng khảo sát tương tác (OOF X_train, không thay đổi ngưỡng chính thức):",
                    min_value=0.10, max_value=0.90, step=0.01, key=thr_key,
                )
            with s2:
                st.button(f"Khôi phục τ* = {official_tau:.2f}", key=f"btn_reset_thr_{slug}", on_click=_reset_thr, width="stretch")

        row_sw = df_sw.iloc[(df_sw["threshold"] - float(t_exp)).abs().argmin()]
        meets = float(row_sw["Specificity"]) >= spec_floor
        k1, k2, k3, k4, k5, k6 = st.columns(6, gap="small")
        for col, lbl, val in [
            (k1, "Accuracy", f"{float(row_sw['Accuracy'])*100:.2f}%"),
            (k2, "Precision", f"{float(row_sw['Precision'])*100:.2f}%"),
            (k3, "Recall", f"{float(row_sw['Recall'])*100:.2f}%"),
            (k4, "Specificity", f"{float(row_sw['Specificity'])*100:.2f}%"),
            (k5, "F1-Score", f"{float(row_sw['F1-Score']):.4f}"),
            (k6, "F2-Score", f"{float(row_sw['F2-Score']):.4f}"),
        ]:
            with col:
                render_kpi_card(lbl, val, f"τ = {float(row_sw['threshold']):.2f} (OOF)", "sliders")

        render_notice_strip(
            f"Sàn Specificity OOF yêu cầu <strong>≥ {spec_floor*100:.0f}%</strong> → "
            + ("<strong>Đạt sàn trên OOF</strong>." if meets else "<strong>Không đạt sàn trên OOF</strong>.")
            + f" Đây là ngưỡng khảo sát OOF tương tác; ngưỡng chính thức đã khóa là <strong>τ* = {official_tau:.2f}</strong>."
        )

        c1, c2 = st.columns([1.6, 1.0], gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**Đánh đổi Recall, Specificity và F2-Score theo ngưỡng (OOF)**")
                st.plotly_chart(fig_threshold_tradeoff(df_sw, spec_floor, official_tau, float(row_sw["threshold"])), width="stretch", config={"displayModeBar": False})
        with c2:
            with st.container(border=True):
                st.markdown("**Confusion Matrix (OOF tại τ khảo sát)**")
                st.plotly_chart(fig_confusion_heatmap(int(row_sw["TN"]), int(row_sw["FP"]), int(row_sw["FN"]), int(row_sw["TP"])), width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("**Đối chiếu ràng buộc sàn Specificity: OOF (Train) vs Tập Test nội bộ**")
            st.dataframe(
                df_gap[["Tên bộ dữ liệu", "Ngưỡng τ* (OOF)", "Sàn Specificity (%)", "Specificity OOF (%)", "Specificity Test (%)", "Test - Sàn (đpt)", "Test - OOF (đpt)", "Trạng thái trên OOF", "Trạng thái trên Test"]],
                hide_index=True,
                width="stretch",
            )

    # ------------------------------------------------------------------
    # 6. CALIBRATION VÀ BAYES PRIOR SHIFT
    # ------------------------------------------------------------------
    elif sub_choice == EXP_SUBPAGES[5]:
        df_cal = load_csv("calibration_oof_comparison.csv")
        df_cal_sub = df_cal[df_cal["Dataset"] == slug]
        df_bins = load_csv("calibration_reliability_bins_oof.csv")
        df_bins_sub = df_bins[df_bins["Dataset"] == slug]
        df_cal_aud = load_csv("calibration_audit_folds.csv")
        raw_r = df_cal_sub[df_cal_sub["Phương pháp hiệu chỉnh"] == "Raw (Uncalibrated)"].iloc[0]

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Phương pháp chọn", "Raw", "Theo quy tắc Brier ≥ 0.001", "shield")
        with k2:
            render_kpi_card("OOF Brier (Raw)", f"{raw_r['OOF_Brier']:.4f}", "Càng gần 0 càng tốt", "trend")
        with k3:
            render_kpi_card("OOF ECE (Raw)", f"{raw_r['OOF_ECE']:.4f}", "Uniform 10 bins", "target")
        with k4:
            render_kpi_card("OOF ROC-AUC", f"{raw_r['OOF_ROC-AUC']:.4f}", f"LogLoss: {raw_r['OOF_LogLoss']:.4f}", "sliders")

        st.write("")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**So sánh Raw, Platt Scaling và Isotonic (OOF)**")
                st.plotly_chart(fig_calibration_comparison(df_cal_sub), width="stretch", config={"displayModeBar": False})
        with c2:
            with st.container(border=True):
                st.markdown("**Reliability Diagram tương tác (uniform 10 bins)**")
                st.plotly_chart(fig_reliability_uniform10(df_bins_sub), width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("**Phân bố số mẫu OOF trong từng bin (uniform 10 bins)**")
            st.plotly_chart(fig_bin_counts_uniform10(df_bins_sub), width="stretch", config={"displayModeBar": False})

        render_notice_strip(
            "<strong>Tiêu chí chọn Raw (trung thực số liệu):</strong> Trên CDC, <em>Isotonic</em> đạt ECE thấp hơn (<code>0.0027</code> so với <code>0.0056</code>), "
            "nhưng <code>Raw</code> được giữ theo đúng quy tắc đặt trước do Isotonic không cải thiện Brier ≥ <code>0.0010</code>."
        )

        # Bayes Prior Shift Simulator (CDC 50/50)
        with st.container(border=True):
            st.markdown("**Mô phỏng Bayes Prior Shift (giả định cho tập CDC cân bằng 50/50)**")
            ps1, ps2 = st.columns(2, gap="medium")
            with ps1:
                p_in_sim = st.slider("Xác suất đầu vào từ mô hình (p_model):", 0.00, 1.00, 0.70, 0.01, key="ps_p_in")
            with ps2:
                pi_pop_sim = st.slider("Tỷ lệ nền giả định (π_pop):", 0.01, 0.99, 0.14, 0.01, key="ps_pi_pop")
            p_out_sim = bayes_prior_shift_prob(float(p_in_sim), 0.50, float(pi_pop_sim))
            b1, b2 = st.columns(2, gap="medium")
            with b1:
                render_kpi_card("Trước quy đổi (π_train = 50%)", f"{p_in_sim*100:.2f}%", "Đầu ra mô hình", "sliders")
            with b2:
                render_kpi_card(f"Sau quy đổi mô phỏng (π_pop = {pi_pop_sim*100:.0f}%)", f"{p_out_sim*100:.2f}%", "Giả định Label Shift", "trend")
            st.plotly_chart(fig_bayes_prior_shift_curve(0.50, float(pi_pop_sim), float(p_in_sim)), width="stretch", config={"displayModeBar": False})
            st.caption("Chỉ là mô phỏng dưới giả định Label Shift P(X|Y) không đổi; không phải xác suất mắc bệnh thực tế và không thay thế kết quả phân loại chính thức.")

        with st.expander("Xem bảng kiểm toán Calibration (fold & 10 bin đều)"):
            st.dataframe(df_cal_sub, hide_index=True, width="stretch")
            st.dataframe(df_cal_aud[df_cal_aud["Dataset"] == slug], hide_index=True, width="stretch")
            st.dataframe(df_bins_sub, hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # 7. ĐÁNH GIÁ TEST VÀ GROUP BOOTSTRAP
    # ------------------------------------------------------------------
    else:
        df_te = load_csv("final_test_evaluation_summary.csv")
        df_bci = load_csv("bootstrap_ci95_overall.csv")
        df_bci_sub = df_bci[df_bci["Dataset"] == slug]
        te_off = cal_cfg[slug]["final_test_locked_tau_star"]
        n_grp = int(df_bci_sub["n_groups_X"].iloc[0])

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Test ROC-AUC", f"{te_off['ROC-AUC']:.4f}", f"τ* = {official_tau:.2f}", "trend")
        with k2:
            render_kpi_card("Test Recall", f"{te_off['Recall']*100:.2f}%", f"FN = {te_off['FN']:,}", "target")
        with k3:
            render_kpi_card("Test Specificity", f"{te_off['Specificity']*100:.2f}%", f"FP = {te_off['FP']:,}", "shield")
        with k4:
            render_kpi_card("Nhóm vector X (Test)", f"{n_grp:,}", "2.000 lần Bootstrap", "database")

        st.write("")
        c1, c2 = st.columns([1.6, 1.0], gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown(f"**Forest Plot tương tác — Khoảng tin cậy 95% ({ds_name})**")
                st.caption("Group Bootstrap 2.000 lần theo nhóm vector X (không phải ID bệnh nhân) · seed = 42")
                st.plotly_chart(fig_bootstrap_forest_plotly(df_bci_sub), width="stretch", config={"displayModeBar": False})
        with c2:
            with st.container(border=True):
                st.markdown("**Confusion Matrix (Test chính thức)**")
                st.plotly_chart(fig_confusion_heatmap(int(te_off["TN"]), int(te_off["FP"]), int(te_off["FN"]), int(te_off["TP"])), width="stretch", config={"displayModeBar": False})

        if is_early:
            render_notice_strip(
                "<strong>Hạn chế nổi bật trên UCI:</strong> Do cỡ mẫu Test nhỏ (<code>49</code> nhóm <code>X</code>, <code>N = 40</code> mẫu âm), "
                "<code>Specificity</code> trên Test đạt <strong>65.00%</strong> (<em>không đạt sàn 85%</em>) với khoảng tin cậy 95% rất rộng <strong>[0.2000, 0.9048]</strong>."
            )
        else:
            render_notice_strip(
                "<strong>Ghi nhận minh bạch trên CDC:</strong> <code>Specificity</code> trên Test đạt <strong>59.90%</strong> "
                "(thấp hơn sàn <code>60.00%</code> là <code>−0.10 đpt</code>, CI 95% <strong>[0.5870, 0.6109]</strong>)."
            )

        with st.container(border=True):
            st.markdown("**Bảng đầy đủ 9 chỉ số & khoảng tin cậy 95% (Group Bootstrap)**")
            st.dataframe(
                df_bci_sub[["Chỉ số", "Giá trị quan sát", "CI95_Lower", "CI95_Upper", "CI95_Width", "n_groups_X", "n_valid", "n_invalid"]],
                hide_index=True,
                width="stretch",
            )

        with st.expander("Xem so sánh cấu hình baseline vs chính thức trên Test & biểu đồ Forest Plot 300 DPI"):
            st.dataframe(
                df_te[df_te["Dataset"] == slug][["Cấu hình đánh giá (Test)", "Accuracy", "Recall", "Specificity", "F1-Score", "F2-Score", "ROC-AUC", "Brier", "ECE", "FN", "FP"]],
                hide_index=True,
                width="stretch",
            )
            st.warning(f"**Công bố minh bạch (Test Set Reuse):** {cal_cfg['test_reuse_disclosure']}")
            fp_f = RESULTS_CHARTS_DIR / "bootstrap_forest_plot_overall.png"
            if fp_f.exists():
                st.image(str(fp_f), caption="Forest Plot 300 DPI gốc", width="stretch")
