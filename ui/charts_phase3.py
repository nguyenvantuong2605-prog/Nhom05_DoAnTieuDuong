"""
Plotly chart components for MediLife ML — Stage 3 (Experiment Dashboard).
Palette strictly follows the Medical SaaS Design System (#00A995, #99DDD3, #E2E8F0, #0F172A, #64748B).
All charts consume strictly verified CSV/JSON artifacts — zero synthetic data.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.special import expit

from src.calibration_threshold import bayes_prior_shift_prob
from ui.charts import (
    FONT_FAMILY,
    GRID_COLOR,
    PRIMARY,
    SLATE_DARK,
    SLATE_LIGHT,
    SLATE_MID,
    SOFT_TEAL,
    TEXT_MAIN,
    TEXT_MUTED,
    _apply_base_layout,
)


def fig_cv5_metric_selector(df_cv5: pd.DataFrame, metric_name: str, highlight_model: str = "XGBoost") -> go.Figure:
    """8 baseline models with non-overlapping right-hand Mean ± Std label column."""
    mean_col = f"{metric_name} (Mean)"
    std_col = f"{metric_name} (Std)"
    df_s = df_cv5.sort_values(mean_col, ascending=True).reset_index(drop=True)
    vals = df_s[mean_col].astype(float)
    stds = df_s[std_col].astype(float)
    # Uniform Brand Teal for baseline models (do NOT highlight XGBoost baseline as if it were Tuned)
    colors = [PRIMARY] * len(df_s)

    fig = go.Figure(go.Bar(
        x=vals,
        y=df_s["Mô hình"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        error_x=dict(type="data", array=stds, visible=True, color=SLATE_DARK, thickness=1.5, width=5),
        customdata=list(zip(stds.tolist(), df_s["ROC-AUC (Mean)"].tolist())),
        hovertemplate=(
            "<b>%{y}</b> (Baseline)<br>"
            f"{metric_name}: %{{x:.4f}} ± %{{customdata[0]:.4f}}<br>"
            "CV5 ROC-AUC: %{customdata[1]:.4f}<extra></extra>"
        ),
        showlegend=False,
    ))
    # Origin 0 for non-negative metrics; allow negative domain (e.g. MCC)
    x_lo = float(min(0.0, (vals - stds).min() - 0.05))
    data_max = float((vals + stds).max())
    x_text = data_max + 0.03
    x_hi = x_text + 0.28
    # Place Mean ± Std in a dedicated non-overlapping column on the right
    annotations = [
        dict(
            x=x_text,
            y=m,
            xref="x",
            yref="y",
            text=f"{v:.4f} ± {s:.4f}",
            showarrow=False,
            xanchor="left",
            font=dict(size=12.5, color=TEXT_MAIN, family=FONT_FAMILY),
        )
        for m, v, s in zip(df_s["Mô hình"].tolist(), vals.tolist(), stds.tolist())
    ]
    fig.update_layout(annotations=annotations)
    fig.update_xaxes(
        range=[x_lo, x_hi],
        title=f"{metric_name} (Mean ± 1 Std, 5-fold CV)",
        gridcolor=GRID_COLOR,
        tickfont=dict(size=12.5),
        zeroline=True,
        zerolinecolor=SLATE_MID,
    )
    fig.update_yaxes(showgrid=False, tickfont=dict(size=13, color=TEXT_MAIN))
    return _apply_base_layout(fig, height=370, margin=dict(l=12, r=24, t=20, b=46))


def fig_tuning_9_options(df_tune: pd.DataFrame, official_name: str) -> go.Figure:
    """9 candidate models; Action Teal highlights ONLY the official CV5-selected model."""
    df_s = df_tune.sort_values("Screening_Score (CV5)", ascending=True).reset_index(drop=True)
    colors = ["#007F73" if m == official_name else SOFT_TEAL for m in df_s["Phương án"]]
    fig = go.Figure(go.Bar(
        x=df_s["Screening_Score (CV5)"].astype(float),
        y=df_s["Phương án"],
        orientation="h",
        marker=dict(color=colors),
        text=[f"  {v:.5f}" for v in df_s["Screening_Score (CV5)"]],
        textposition="outside",
        textfont=dict(size=12.5, color=TEXT_MAIN),
        cliponaxis=False,
        customdata=list(zip(df_s["ROC-AUC (Mean)"].tolist(), df_s["F1-Score (Mean)"].tolist(), df_s["Recall (Mean)"].tolist())),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Screening_Score: %{x:.5f}<br>"
            "AUC: %{customdata[0]:.4f} | F1: %{customdata[1]:.4f} | Recall: %{customdata[2]:.4f}<extra></extra>"
        ),
        showlegend=False,
    ))
    hi = float(df_s["Screening_Score (CV5)"].max()) + 0.16
    fig.update_xaxes(range=[0.0, hi], title="Screening_Score (CV5 Train, 0% Test)", gridcolor=GRID_COLOR, tickfont=dict(size=12.5))
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5, color=TEXT_MAIN))
    return _apply_base_layout(fig, height=380, margin=dict(l=12, r=42, t=20, b=46))


def fig_svm_c_sensitivity(df_svm_sub: pd.DataFrame, metric_name: str = "ROC-AUC") -> go.Figure:
    sub = df_svm_sub.sort_values("C")
    mu_col = f"{metric_name} (Mean)"
    sd_col = f"{metric_name} (Std)"
    fig = go.Figure()
    if metric_name == "ROC-AUC" and "Train_AUC (Mean)" in sub.columns:
        fig.add_trace(go.Scatter(
            x=sub["C"], y=sub["Train_AUC (Mean)"],
            mode="lines+markers", name="Train ROC-AUC",
            line=dict(color=SLATE_MID, width=1.8, dash="dash"), marker=dict(size=6),
            hovertemplate="C = %{x}<br>Train AUC: %{y:.4f}<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=sub["C"], y=sub[mu_col],
        mode="lines+markers", name=f"Val {metric_name} (Mean ± Std)",
        line=dict(color=PRIMARY, width=2.5), marker=dict(size=8),
        error_y=dict(type="data", array=sub[sd_col], visible=True, color=PRIMARY, thickness=1.4, width=5),
        hovertemplate=f"C = %{{x}}<br>Val {metric_name}: %{{y:.4f}}<extra></extra>",
    ))
    fig.add_vline(x=1.0, line_dash="dot", line_color="#B45309", line_width=1.6,
                  annotation_text="Baseline C = 1", annotation_position="top right", annotation_font=dict(size=12.5, color="#B45309"))
    fig.update_xaxes(type="log", tickvals=[0.01, 0.1, 1, 10, 100], ticktext=["0.01", "0.1", "1", "10", "100"],
                     title="Tham số C (thang log — C nhỏ = regularization mạnh)", gridcolor=GRID_COLOR)
    fig.update_yaxes(title=metric_name, gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=320, margin=dict(l=12, r=20, t=38, b=42))


def fig_svm_platt_sigmoids(pl_info: dict) -> go.Figure:
    s_grid = np.linspace(-3.0, 3.0, 220)
    palette = [PRIMARY, "#0F766E", SLATE_DARK]
    fig = go.Figure()
    ex = pl_info["worked_train_example"]
    for i, f_inf in enumerate(pl_info["folds"]):
        p_grid = expit(-(f_inf["a"] * s_grid + f_inf["b"]))
        fig.add_trace(go.Scatter(
            x=s_grid, y=p_grid, mode="lines",
            name=f"Fold {f_inf['fold']} (a={f_inf['a']:.2f}, b={f_inf['b']:+.2f})",
            line=dict(color=palette[i % 3], width=2.2),
            hovertemplate=f"Fold {f_inf['fold']}<br>s = %{{x:.2f}}<br>p = %{{y:.4f}}<extra></extra>",
        ))
        tr = ex["fold_trace"][i]
        fig.add_trace(go.Scatter(
            x=[tr["decision_score_s"]], y=[tr["sigmoid_prob"]],
            mode="markers", showlegend=False,
            marker=dict(color=palette[i % 3], size=10, line=dict(color="#FFFFFF", width=1.6)),
            hovertemplate=f"<b>Hồ sơ minh họa — Fold {f_inf['fold']}</b><br>s = {tr['decision_score_s']:.4f}<br>p = {tr['sigmoid_prob']:.4f}<extra></extra>",
        ))
    fig.add_hline(y=0.5, line_dash="dash", line_color=SLATE_MID, line_width=1.0)
    fig.update_xaxes(title="Decision Score s_k (chưa hiệu chuẩn)", gridcolor=GRID_COLOR)
    fig.update_yaxes(title="P(y = 1 | s_k)", range=[-0.03, 1.03], gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=310, margin=dict(l=12, r=18, t=40, b=40))


def fig_svm_oof_calibration(df_cal_bins_sub: pd.DataFrame) -> go.Figure:
    sub = df_cal_bins_sub.sort_values("Mean_Predicted_Prob")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Lý tưởng (y = x)",
                             line=dict(color=SLATE_MID, dash="dash", width=1.3)))
    fig.add_trace(go.Scatter(
        x=sub["Mean_Predicted_Prob"], y=sub["Fraction_of_Positives"],
        mode="lines+markers", name="SVM OOF (C = 1.0)",
        line=dict(color=PRIMARY, width=2.4), marker=dict(size=7),
        hovertemplate="p dự đoán: %{x:.4f}<br>Tỷ lệ dương: %{y:.4f}<extra></extra>",
    ))
    fig.update_xaxes(title="Xác suất dự đoán trung bình", range=[-0.02, 1.02], gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Tỷ lệ dương thực tế", range=[-0.02, 1.02], gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=310, margin=dict(l=12, r=18, t=40, b=40))


def fig_stacking_ablation(df_st_sub: pd.DataFrame, metric_name: str = "ROC-AUC") -> go.Figure:
    mu_col = f"{metric_name} (Mean)"
    sd_col = f"{metric_name} (Std)"
    colors = [PRIMARY if "A:" in c else SOFT_TEAL for c in df_st_sub["Cấu hình"]]
    fig = go.Figure(go.Bar(
        x=df_st_sub["Cấu hình"],
        y=df_st_sub[mu_col].astype(float),
        marker=dict(color=colors),
        error_x=None,
        error_y=dict(type="data", array=df_st_sub[sd_col].astype(float), visible=True, color=SLATE_DARK, thickness=1.4, width=5),
        text=[f"{v:.4f}" for v in df_st_sub[mu_col]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate=f"<b>%{{x}}</b><br>{metric_name}: %{{y:.4f}}<extra></extra>",
    ))
    lo = max(0.0, float(df_st_sub[mu_col].min() - df_st_sub[sd_col].max() - 0.04))
    hi = min(1.08, float(df_st_sub[mu_col].max() + df_st_sub[sd_col].max() + 0.04))
    fig.update_yaxes(range=[lo, hi], title=f"{metric_name} (Mean ± 1 Std)", gridcolor=GRID_COLOR)
    fig.update_xaxes(showgrid=False)
    return _apply_base_layout(fig, height=310, margin=dict(l=12, r=18, t=22, b=36))


def fig_meta_coefs(m_info: dict) -> go.Figure:
    order = m_info["estimator_order"]
    vals = [m_info["coefficients"][k] for k in order]
    labels = {"lr": "Logistic Regression", "rf": "Random Forest (d=8)", "lgbm": "LightGBM (d=5)"}
    fig = go.Figure(go.Bar(
        x=[labels.get(k, k) for k in order],
        y=vals,
        marker=dict(color=[PRIMARY, SOFT_TEAL, "#0F766E"]),
        text=[f"{v:.4f}" for v in vals],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Hệ số coef_: %{y:.6f}<extra></extra>",
    ))
    fig.update_yaxes(title="Hệ số w (coef_)", range=[0, max(vals) * 1.25], gridcolor=GRID_COLOR)
    fig.update_xaxes(showgrid=False)
    return _apply_base_layout(fig, height=270, margin=dict(l=12, r=18, t=18, b=32))


def fig_threshold_tradeoff(df_sw: pd.DataFrame, spec_floor: float, tau_official: float, tau_explore: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_sw["threshold"], y=df_sw["Recall"], mode="lines", name="Recall (Độ nhạy)",
                             line=dict(color="#DC2626", width=2.3)))
    fig.add_trace(go.Scatter(x=df_sw["threshold"], y=df_sw["Specificity"], mode="lines", name="Specificity (Độ đặc hiệu)",
                             line=dict(color=PRIMARY, width=2.3)))
    fig.add_trace(go.Scatter(x=df_sw["threshold"], y=df_sw["F2-Score"], mode="lines", name="F2-Score",
                             line=dict(color="#D97706", width=2.1, dash="dashdot")))
    fig.add_hline(y=spec_floor, line_dash="dot", line_color=SLATE_MID, line_width=1.3,
                  annotation_text=f"Sàn Spec {spec_floor:.2f}", annotation_position="bottom right")
    fig.add_vline(x=0.50, line_dash="dash", line_color=SLATE_MID, line_width=1.2,
                  annotation_text="0.50", annotation_position="top")
    fig.add_vline(x=tau_official, line_dash="solid", line_color="#B91C1C", line_width=1.6,
                  annotation_text=f"τ*={tau_official:.2f}", annotation_position="top left")
    fig.add_vline(x=tau_explore, line_dash="solid", line_color="#0F766E", line_width=2.0,
                  annotation_text=f"τ={tau_explore:.2f}", annotation_position="bottom left")
    fig.update_xaxes(title="Ngưỡng phân loại τ (OOF X_train)", range=[0.10, 0.90], gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Giá trị chỉ số", range=[0.15, 1.04], gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=340, margin=dict(l=12, r=18, t=42, b=40))


def fig_confusion_heatmap(tn: int, fp: int, fn: int, tp: int, title: str = "") -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    total = max(1, tn + fp + fn + tp)
    texts = [
        [f"<b>TN</b><br>{tn:,}<br>({tn/total*100:.1f}%)", f"<b>FP</b><br>{fp:,}<br>({fp/total*100:.1f}%)"],
        [f"<b>FN</b><br>{fn:,}<br>({fn/total*100:.1f}%)", f"<b>TP</b><br>{tp:,}<br>({tp/total*100:.1f}%)"],
    ]
    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=["Dự đoán: 0", "Dự đoán: 1"],
        y=["Thực tế: 0", "Thực tế: 1"],
        colorscale=[[0.0, "#F1F5F9"], [0.5, "#99DDD3"], [1.0, PRIMARY]],
        showscale=False,
        text=texts,
        texttemplate="%{text}",
        textfont=dict(size=12.5, family=FONT_FAMILY),
        hovertemplate="%{y} | %{x}<br>Số mẫu: %{z:,}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=12, color=TEXT_MUTED), x=0.0))
    return _apply_base_layout(fig, height=250, margin=dict(l=16, r=16, t=32 if title else 14, b=24))


def fig_calibration_comparison(df_cal_sub: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, lbl, clr in [
        ("OOF_Brier", "Brier Score", PRIMARY),
        ("OOF_ECE", "ECE (10 bins)", "#0F766E"),
        ("OOF_LogLoss", "LogLoss", SLATE_MID),
    ]:
        fig.add_trace(go.Bar(
            name=lbl, x=df_cal_sub["Phương pháp hiệu chỉnh"], y=df_cal_sub[col].astype(float),
            marker=dict(color=clr),
            text=[f"{v:.4f}" for v in df_cal_sub[col]],
            textposition="outside",
            cliponaxis=False,
        ))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Sai số (càng thấp càng tốt)", gridcolor=GRID_COLOR)
    fig.update_xaxes(showgrid=False)
    return _apply_base_layout(fig, height=300, margin=dict(l=12, r=18, t=40, b=32))


def fig_reliability_uniform10(df_bins_sub: pd.DataFrame) -> go.Figure:
    styles = {
        "Raw (Uncalibrated)": (PRIMARY, "solid"),
        "Platt Scaling (Sigmoid)": ("#0F766E", "dash"),
        "Isotonic Regression": ("#D97706", "dot"),
    }
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Lý tưởng (y = x)",
                             line=dict(color=SLATE_MID, dash="dash", width=1.2)))
    for m_name, (clr, dash) in styles.items():
        sb = df_bins_sub[df_bins_sub["Phương pháp hiệu chỉnh"] == m_name].dropna(subset=["Mean_Predicted_Prob"])
        fig.add_trace(go.Scatter(
            x=sb["Mean_Predicted_Prob"], y=sb["Fraction_of_Positives"],
            mode="lines+markers", name=m_name,
            line=dict(color=clr, width=2.2, dash=dash), marker=dict(size=7),
            customdata=sb["Bin_Count"].tolist(),
            hovertemplate=f"<b>{m_name}</b><br>p dự đoán: %{{x:.4f}}<br>Tỷ lệ dương: %{{y:.4f}}<br>Số mẫu bin: %{{customdata:,}}<extra></extra>",
        ))
    fig.update_xaxes(title="Xác suất dự đoán trung bình (uniform 10 bins)", range=[-0.02, 1.02], gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Tỷ lệ dương thực tế", range=[-0.02, 1.02], gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=320, margin=dict(l=12, r=18, t=40, b=40))


def fig_bin_counts_uniform10(df_bins_sub: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for m_name, clr in [
        ("Raw (Uncalibrated)", PRIMARY),
        ("Platt Scaling (Sigmoid)", "#0F766E"),
        ("Isotonic Regression", "#D97706"),
    ]:
        sb = df_bins_sub[df_bins_sub["Phương pháp hiệu chỉnh"] == m_name].sort_values("Bin")
        fig.add_trace(go.Bar(name=m_name, x=sb["Bin_Range"], y=sb["Bin_Count"], marker=dict(color=clr)))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Khoảng xác suất (uniform 10 bins)", showgrid=False, tickangle=-25)
    fig.update_yaxes(title="Số mẫu OOF", gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=290, margin=dict(l=12, r=18, t=38, b=48))


def fig_bayes_prior_shift_curve(pi_train: float, pi_pop: float, p_in: float) -> go.Figure:
    grid = np.linspace(0.01, 0.99, 99)
    y_pop = [bayes_prior_shift_prob(float(p), pi_train, pi_pop) for p in grid]
    p_cur = bayes_prior_shift_prob(p_in, pi_train, pi_pop)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=grid, mode="lines", name=f"Giữ nguyên π = {pi_train*100:.0f}%",
                             line=dict(color=SLATE_MID, dash="dash", width=1.3)))
    fig.add_trace(go.Scatter(x=grid, y=y_pop, mode="lines", name=f"Mô phỏng π_pop = {pi_pop*100:.0f}%",
                             line=dict(color=PRIMARY, width=2.4)))
    fig.add_trace(go.Scatter(
        x=[p_in], y=[p_cur], mode="markers", name=f"Điểm đang chọn ({p_in*100:.0f}% → {p_cur*100:.1f}%)",
        marker=dict(color="#B91C1C", size=10, line=dict(color="#FFFFFF", width=1.6)),
    ))
    fig.update_xaxes(title="Xác suất đầu vào (p_model)", range=[0, 1], gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Xác suất sau quy đổi mô phỏng", range=[0, 1], gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=300, margin=dict(l=12, r=18, t=42, b=40))


def fig_bootstrap_forest_plotly(df_bci_sub: pd.DataFrame) -> go.Figure:
    sub = df_bci_sub.iloc[::-1].reset_index(drop=True)
    obs = sub["Giá trị quan sát"].astype(float)
    lo = sub["CI95_Lower"].astype(float)
    hi = sub["CI95_Upper"].astype(float)
    err_plus = np.maximum(0.0, hi - obs)
    err_minus = np.maximum(0.0, obs - lo)

    fig = go.Figure(go.Scatter(
        x=obs, y=sub["Chỉ số"], mode="markers",
        marker=dict(color=PRIMARY, size=10),
        error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color="#0F766E", thickness=2.2, width=5),
        customdata=list(zip(lo.tolist(), hi.tolist(), sub["CI95_Width"].tolist(), sub["n_valid"].tolist())),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Quan sát: %{x:.4f}<br>"
            "95% CI: [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<br>"
            "Độ rộng: %{customdata[2]:.4f} | Hợp lệ: %{customdata[3]}/2000<extra></extra>"
        ),
    ))
    fig.update_xaxes(title="Giá trị quan sát & Khoảng tin cậy 95% (Group Bootstrap 2.000 lần)", range=[-0.02, 1.04], gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5))
    return _apply_base_layout(fig, height=360, margin=dict(l=12, r=24, t=18, b=42))
