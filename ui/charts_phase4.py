"""
Plotly chart components for MediLife ML — Stage 4 (Explainable AI & Screening/Prediction).
Design palette: #00A995 (primary teal), #99DDD3 (soft teal), #E2E8F0 (muted neutral),
#0F172A (text), #64748B (secondary), Be Vietnam Pro / Inter.
All charts preserve exact mathematical values from models/CSVs — zero synthetic data.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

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


def fig_global_shap_bar(df_glob: pd.DataFrame, top_k: int = 10) -> go.Figure:
    sub = df_glob.sort_values("Mean_Abs_SHAP", ascending=False).head(top_k).iloc[::-1].reset_index(drop=True)
    short_lbl = [str(x).split("(")[0].strip() for x in sub["Label_VI"]]
    vals = sub["Mean_Abs_SHAP"].astype(float)
    colors = [PRIMARY if i == len(sub) - 1 else SOFT_TEAL for i in range(len(sub))]
    fig = go.Figure(go.Bar(
        x=vals,
        y=short_lbl,
        orientation="h",
        marker=dict(color=colors),
        text=[f" {v:.4f}" for v in vals],
        textposition="outside",
        cliponaxis=False,
        customdata=list(zip(sub["Label_VI"].tolist(), sub["Original_Feature"].tolist())),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Cột gốc: %{customdata[1]}<br>"
            "Mean |TreeSHAP|: %{x:.4f} (log-odds)<extra></extra>"
        ),
    ))
    fig.update_xaxes(range=[0, float(vals.max()) * 1.22], title="Mean |TreeSHAP| (log-odds — độ lớn đóng góp, không phải hướng tác động)", gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5))
    height = max(290, 28 * len(sub) + 70)
    return _apply_base_layout(fig, height=height, margin=dict(l=12, r=58, t=18, b=42))


def fig_perm_importance_errbar(df_rank: pd.DataFrame) -> go.Figure:
    sub = df_rank.sort_values("Perm_AUC_Mean", ascending=True).reset_index(drop=True)
    short_lbl = [f"{str(r['Label_VI']).split('(')[0].strip()} (#{r['SHAP_Rank']}→#{r['Perm_Rank']})" for _, r in sub.iterrows()]
    vals = sub["Perm_AUC_Mean"].astype(float)
    stds = sub["Perm_AUC_Std"].astype(float)
    colors = ["#DC2626" if v < 0 else (SLATE_MID if v == 0 else PRIMARY) for v in vals]

    fig = go.Figure(go.Bar(
        x=vals,
        y=short_lbl,
        orientation="h",
        marker=dict(color=colors),
        error_x=dict(type="data", array=stds, visible=True, color=SLATE_DARK, thickness=1.3, width=3.5),
        customdata=list(zip(sub["Original_Feature"].tolist(), stds.tolist(), sub["SHAP_Rank"].tolist(), sub["Perm_Rank"].tolist())),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Cột gốc: %{customdata[0]}<br>"
            "Perm AUC Mean: %{x:.4f} ± %{customdata[1]:.4f} (15 lần)<br>"
            "Thứ hạng: SHAP #%{customdata[2]} → Perm #%{customdata[3]}<extra></extra>"
        ),
    ))
    fig.add_vline(x=0.0, line_color=SLATE_DARK, line_width=1.2)
    fig.update_xaxes(title="Giảm ROC-AUC khi xáo trộn (±1 Std qua 15 lần — không phải 95% CI)", gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5))
    height = max(360, 24 * len(sub) + 80)
    return _apply_base_layout(fig, height=height, margin=dict(l=12, r=28, t=18, b=46))


def fig_subgroup_bars(df_sub: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Recall (Độ nhạy)", x=df_sub["Nhóm phụ"], y=df_sub["Recall"].astype(float),
        marker=dict(color="#DC2626"),
        text=[f"{v*100:.1f}%" if pd.notna(v) else "N/A" for v in df_sub["Recall"]],
        textposition="outside", cliponaxis=False,
    ))
    fig.add_trace(go.Bar(
        name="Specificity (Độ đặc hiệu)", x=df_sub["Nhóm phụ"], y=df_sub["Specificity"].astype(float),
        marker=dict(color=PRIMARY),
        text=[f"{v*100:.1f}%" if pd.notna(v) else "N/A" for v in df_sub["Specificity"]],
        textposition="outside", cliponaxis=False,
    ))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0.0, 1.15], title="Giá trị chỉ số", gridcolor=GRID_COLOR)
    fig.update_xaxes(showgrid=False)
    return _apply_base_layout(fig, height=310, margin=dict(l=12, r=18, t=40, b=36))


def fig_subgroup_forest_plotly(df_sub: pd.DataFrame) -> go.Figure:
    sub = df_sub.iloc[::-1].reset_index(drop=True)
    y_lbl = [f"{r['Nhóm phụ']} (P={r['Số dương (P)']}, N={r['Số âm (N)']})" for _, r in sub.iterrows()]
    fig = go.Figure()

    r_obs = sub["Recall"].astype(float)
    r_lo = np.maximum(0.0, r_obs - sub["Recall_CI95_Lower"].astype(float))
    r_hi = np.maximum(0.0, sub["Recall_CI95_Upper"].astype(float) - r_obs)
    fig.add_trace(go.Scatter(
        x=r_obs, y=y_lbl, mode="markers", name="Recall (95% CI)",
        marker=dict(color="#DC2626", size=9),
        error_x=dict(type="data", symmetric=False, array=r_hi, arrayminus=r_lo, color="#EF4444", thickness=2.0, width=5),
        customdata=list(zip(sub["Recall_CI95_Lower"].tolist(), sub["Recall_CI95_Upper"].tolist(), sub["Recall_n_valid"].tolist())),
        hovertemplate="<b>%{y}</b><br>Recall: %{x:.4f}<br>95% CI: [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<br>Hợp lệ: %{customdata[2]}/2000<extra></extra>",
    ))

    s_obs = sub["Specificity"].astype(float)
    s_lo = np.maximum(0.0, s_obs - sub["Spec_CI95_Lower"].astype(float))
    s_hi = np.maximum(0.0, sub["Spec_CI95_Upper"].astype(float) - s_obs)
    fig.add_trace(go.Scatter(
        x=s_obs, y=y_lbl, mode="markers", name="Specificity (95% CI)",
        marker=dict(color=PRIMARY, size=9, symbol="square"),
        error_x=dict(type="data", symmetric=False, array=s_hi, arrayminus=s_lo, color="#0F766E", thickness=2.0, width=5),
        customdata=list(zip(sub["Spec_CI95_Lower"].tolist(), sub["Spec_CI95_Upper"].tolist(), sub["Spec_n_valid"].tolist())),
        hovertemplate="<b>%{y}</b><br>Specificity: %{x:.4f}<br>95% CI: [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<br>Hợp lệ: %{customdata[2]}/2000<extra></extra>",
    ))

    fig.update_xaxes(range=[-0.04, 1.06], title="Giá trị chỉ số & CI 95% (Group Bootstrap 2.000 lần)", gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5))
    return _apply_base_layout(fig, height=max(290, 58 * len(sub) + 80), margin=dict(l=12, r=24, t=40, b=42))


def fig_shap_waterfall_plotly(
    wf_data: dict,
    title: str,
    prob_direct: float | None = None,
    tau: float | None = None,
    x_range: tuple[float, float] | None = None,
) -> go.Figure:
    """Interactive mathematically exact SHAP Waterfall Plot (log-odds space)."""
    items = wf_data["items"]
    base_v = float(wf_data["base_value"])
    final_v = float(wf_data["final_logit"])

    y_labels = ["Base value (nền)"] + [it["label"] for it in items] + ["Tổng log-odds (Final)"]
    measures = ["absolute"] + ["relative"] * len(items) + ["total"]
    x_vals = [base_v] + [float(it["shap"]) for it in items] + [final_v]
    texts = [f"{base_v:+.3f}"] + [f"{float(it['shap']):+.3f}" for it in items] + [f"{final_v:+.3f}"]

    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=measures,
        y=y_labels,
        x=x_vals,
        text=texts,
        textposition="outside",
        connector=dict(line=dict(color=SLATE_LIGHT, width=1.2, dash="dot")),
        increasing=dict(marker=dict(color="#DC2626")),
        decreasing=dict(marker=dict(color=PRIMARY)),
        totals=dict(marker=dict(color="#0F172A")),
        hovertemplate="<b>%{y}</b><br>Đóng góp / Tổng: %{x:+.4f} (log-odds)<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    p_sig = float(wf_data["prob_sigmoid"])
    sub = f"sigmoid(logit) = {p_sig*100:.2f}%"
    if prob_direct is not None:
        sub += f" · predict_proba = {prob_direct*100:.2f}% (|Δ|={abs(p_sig - prob_direct):.1e})"
    if tau is not None:
        lbl = 1 if (prob_direct if prob_direct is not None else p_sig) >= tau else 0
        sub += f" · τ*={tau:.2f} → Nhãn {lbl}"
    fig.update_layout(title=dict(text=f"<b>{title}</b><br><span style='font-size:12.5px;color:{TEXT_MUTED}'>{sub}</span>", x=0.0, font=dict(size=12.5)))
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    fig.update_xaxes(title="Không gian log-odds (không phải % xác suất trực tiếp)", gridcolor=GRID_COLOR, zeroline=True, zerolinecolor=SLATE_DARK)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5))
    return _apply_base_layout(fig, height=max(330, 28 * len(y_labels) + 80), margin=dict(l=12, r=58, t=58, b=42))


def fig_risk_gauge_plotly(prob_pct: float, threshold_pct: float) -> go.Figure:
    """Clean Healthcare SaaS Gauge indicator showing model score relative to official threshold."""
    low_upper = max(10.0, threshold_pct - 12.0)
    bar_color = "#DC2626" if prob_pct >= threshold_pct else ("#D97706" if prob_pct >= low_upper else PRIMARY)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number=dict(suffix="%", valueformat=".2f", font=dict(size=28, color=TEXT_MAIN, family=FONT_FAMILY)),
        gauge=dict(
            axis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100], tickfont=dict(size=12.5, color=TEXT_MUTED)),
            bar=dict(color=bar_color, thickness=0.30),
            bgcolor="#F1F5F9",
            borderwidth=0,
            steps=[
                dict(range=[0, low_upper], color="#E8F7F5"),
                dict(range=[low_upper, threshold_pct], color="#FEF3C7"),
                dict(range=[threshold_pct, 100], color="#FEE2E2"),
            ],
            threshold=dict(line=dict(color="#B91C1C", width=3), thickness=0.85, value=threshold_pct),
        ),
    ))
    return _apply_base_layout(fig, height=225, margin=dict(l=22, r=22, t=22, b=10))


def fig_delta_shap_bar(delta_df: pd.DataFrame, top_k: int = 10) -> go.Figure:
    sub = delta_df.head(top_k).iloc[::-1].reset_index(drop=True)
    short_lbl = [str(x).split("(")[0].strip() for x in sub["Đặc trưng"]]
    vals = sub["Δ SHAP (B−A)"].astype(float)
    colors = ["#DC2626" if v > 0 else (PRIMARY if v < 0 else SLATE_LIGHT) for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=short_lbl, orientation="h",
        marker=dict(color=colors),
        text=[f" {v:+.4f}" for v in vals],
        textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Δ SHAP (B−A): %{x:+.4f} (log-odds)<extra></extra>",
    ))
    fig.add_vline(x=0.0, line_color=SLATE_DARK, line_width=1.0)
    span = max(float(vals.abs().max()), 0.1)
    fig.update_xaxes(range=[-span * 1.32, span * 1.32], title="Thay đổi đóng góp TreeSHAP (B − A, log-odds)", gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5))
    return _apply_base_layout(fig, height=max(290, 26 * len(sub) + 70), margin=dict(l=12, r=52, t=18, b=42))


def fig_8model_prob_plotly(res_df: pd.DataFrame, threshold_pct: float = 50.0) -> go.Figure:
    df_s = res_df.sort_values("Điểm dự đoán (%)", ascending=True)
    colors = ["#DC2626" if v >= threshold_pct else PRIMARY for v in df_s["Điểm dự đoán (%)"]]
    fig = go.Figure(go.Bar(
        x=df_s["Điểm dự đoán (%)"], y=df_s["Mô hình"], orientation="h",
        marker=dict(color=colors),
        text=[f" {v:.2f}%" for v in df_s["Điểm dự đoán (%)"]],
        textposition="outside", cliponaxis=False,
    ))
    fig.add_vline(x=threshold_pct, line_dash="dash", line_color="#B91C1C", line_width=1.5)
    fig.update_xaxes(range=[0, 112], title="Điểm dự đoán P(y=1) (%)", gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12.5))
    return _apply_base_layout(fig, height=300, margin=dict(l=12, r=52, t=18, b=40))
