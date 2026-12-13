"""
Reusable Healthcare SaaS Plotly chart library for MediLife ML (Stage 2).
Design palette: #00A995 (primary teal), #99DDD3 (soft teal), #E2E8F0 (muted neutral),
#0F172A (heading text), #64748B (secondary text), Be Vietnam Pro / Inter.
All charts read strictly from verified CSV/JSON artifacts — zero synthetic data.
"""
import pandas as pd
import plotly.graph_objects as go

from ui.theme import TOKENS

FONT_FAMILY = "Be Vietnam Pro, Inter, system-ui, sans-serif"
PRIMARY = TOKENS["primary"]
SOFT_TEAL = "#99DDD3"
SLATE_LIGHT = "#E2E8F0"
SLATE_MID = "#94A3B8"
SLATE_DARK = "#475569"
TEXT_MAIN = TOKENS["text"]
TEXT_MUTED = TOKENS["muted"]
GRID_COLOR = "#F1F5F9"


def _apply_base_layout(fig: go.Figure, height: int = 340, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        font=dict(family=FONT_FAMILY, color=TEXT_MAIN, size=13),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=margin or dict(l=12, r=24, t=20, b=20),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(family=FONT_FAMILY, color="#FFFFFF", size=13),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=12.5, color=TEXT_MUTED),
        ),
    )
    return fig


def fig_baseline_models_bar(df_cv5: pd.DataFrame, highlight_name: str = "XGBoost") -> go.Figure:
    """Horizontal rounded bar chart comparing 8 baseline models by CV5 ROC-AUC (matching reference)."""
    df_s = df_cv5.sort_values("ROC-AUC (Mean)", ascending=True).reset_index(drop=True)
    short_names = {
        "Logistic Regression": "LR",
        "Decision Tree": "DT",
        "KNN": "KNN",
        "Random Forest": "RF",
        "SVM (Linear)": "SVM",
        "XGBoost": "XGBoost",
        "LightGBM": "LightGBM",
        "Stacking Ensemble": "Stacking",
    }
    labels = [short_names.get(m, m) for m in df_s["Mô hình"]]
    vals = df_s["ROC-AUC (Mean)"].astype(float).tolist()
    stds = df_s["ROC-AUC (Std)"].astype(float).tolist()
    # Uniform Brand Teal for all 8 baseline models (do NOT conflate XGBoost baseline with XGBoost Tuned)
    colors = [PRIMARY] * len(labels)

    # Background track to mirror the subtle pill track in the reference image
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[1.0] * len(labels),
        y=labels,
        orientation="h",
        marker=dict(color="#F1F5F9", line=dict(width=0)),
        hoverinfo="skip",
        showlegend=False,
        width=0.58,
    ))
    fig.add_trace(go.Bar(
        x=vals,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"  {v:.4f}" for v in vals],
        textposition="outside",
        textfont=dict(size=13, color=TEXT_MAIN, family=FONT_FAMILY),
        cliponaxis=False,
        customdata=list(zip(df_s["Mô hình"].tolist(), stds, df_s["F1-Score (Mean)"].tolist())),
        hovertemplate=(
            "<b>%{customdata[0]}</b> (Baseline)<br>"
            "CV5 ROC-AUC: %{x:.4f} ± %{customdata[1]:.4f}<br>"
            "CV5 F1-Score: %{customdata[2]:.4f}<extra></extra>"
        ),
        showlegend=False,
        width=0.58,
    ))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[0.0, 1.18], visible=False)
    fig.update_yaxes(
        tickfont=dict(size=13, color=TEXT_MAIN),
        showgrid=False,
        zeroline=False,
    )
    return _apply_base_layout(fig, height=340, margin=dict(l=8, r=58, t=10, b=10))


def fig_label_donut(n_pos: int, n_neg: int, pos_label: str = "Dương tính", neg_label: str = "Âm tính") -> go.Figure:
    """Clean Donut Chart matching the Medical SaaS reference card."""
    total = n_pos + n_neg
    fig = go.Figure(data=[go.Pie(
        labels=[pos_label, neg_label],
        values=[n_pos, n_neg],
        hole=0.68,
        direction="clockwise",
        sort=False,
        marker=dict(colors=[PRIMARY, SLATE_LIGHT], line=dict(color="#FFFFFF", width=2)),
        textinfo="none",
        hovertemplate="<b>%{label}</b><br>Số lượng: %{value:,} (%{percent})<extra></extra>",
    )])
    fig.update_layout(
        annotations=[dict(
            text=f"<b style='font-size:25px;color:{TEXT_MAIN}'>{total:,}</b><br>"
                 f"<span style='font-size:13px;color:{TEXT_MUTED}'>Bản ghi</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(family=FONT_FAMILY),
        )],
        legend=dict(
            orientation="v",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=13, color=TEXT_MAIN),
        ),
    )
    return _apply_base_layout(fig, height=295, margin=dict(l=8, r=8, t=8, b=56))


def fig_train_test_split(train_pos: int, train_neg: int, test_pos: int, test_neg: int) -> go.Figure:
    """Stacked horizontal bar chart comparing Train (80%) and Test (20%) class counts."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Dương tính (1)",
        y=["Test nội bộ (20%)", "Train (80%)"],
        x=[test_pos, train_pos],
        orientation="h",
        marker=dict(color=PRIMARY),
        text=[f"{test_pos:,}", f"{train_pos:,}"],
        textposition="inside",
        textfont=dict(color="#FFFFFF", size=12.5),
        hovertemplate="<b>%{y}</b><br>Dương tính: %{x:,}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Âm tính (0)",
        y=["Test nội bộ (20%)", "Train (80%)"],
        x=[test_neg, train_neg],
        orientation="h",
        marker=dict(color=SLATE_LIGHT),
        text=[f"{test_neg:,}", f"{train_neg:,}"],
        textposition="inside",
        textfont=dict(color=TEXT_MAIN, size=12.5),
        hovertemplate="<b>%{y}</b><br>Âm tính: %{x:,}<extra></extra>",
    ))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, title="Số bản ghi")
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12, color=TEXT_MAIN))
    return _apply_base_layout(fig, height=230, margin=dict(l=12, r=18, t=34, b=38))


def fig_feature_eda_interactive(df_clean: pd.DataFrame, is_early: bool) -> go.Figure:
    """Interactive EDA bar chart computed directly from clean dataset (no fabricated values)."""
    fig = go.Figure()
    if is_early:
        cols = ["Polyuria", "Polydipsia", "sudden weight loss", "Polyphagia", "partial paresis", "Irritability", "visual blurring"]
        vi_names = ["Tiểu nhiều", "Khát nhiều", "Sụt cân", "Ăn nhiều", "Yếu cơ", "Dễ cáu gắt", "Mờ mắt"]
        pos_df = df_clean[df_clean["class"] == "Positive"]
        neg_df = df_clean[df_clean["class"] == "Negative"]
        pos_rates = [(pos_df[c] == "Yes").mean() * 100 for c in cols]
        neg_rates = [(neg_df[c] == "Yes").mean() * 100 for c in cols]
        fig.add_trace(go.Bar(name="Nhóm Dương tính (%)", x=vi_names, y=pos_rates, marker=dict(color=PRIMARY),
                             hovertemplate="<b>%{x}</b><br>Dương tính: %{y:.1f}%<extra></extra>"))
        fig.add_trace(go.Bar(name="Nhóm Âm tính (%)", x=vi_names, y=neg_rates, marker=dict(color=SLATE_LIGHT),
                             hovertemplate="<b>%{x}</b><br>Âm tính: %{y:.1f}%<extra></extra>"))
        fig.update_yaxes(title="Tỷ lệ xuất hiện triệu chứng (%)", range=[0, 100], gridcolor=GRID_COLOR)
    else:
        grp = df_clean.groupby("GenHlth")["Diabetes_binary"].agg(["count", "mean"]).reset_index()
        labels = ["1: Xuất sắc", "2: Rất tốt", "3: Tốt", "4: Khá", "5: Kém"]
        fig.add_trace(go.Bar(
            name="Tỷ lệ nhãn 1 (%)",
            x=labels,
            y=(grp["mean"] * 100).tolist(),
            marker=dict(color=PRIMARY),
            text=[f"{v*100:.1f}%" for v in grp["mean"]],
            textposition="outside",
            customdata=grp["count"].tolist(),
            hovertemplate="<b>%{x}</b><br>Tỷ lệ nhãn 1: %{y:.1f}%<br>Số mẫu: %{customdata:,}<extra></extra>",
        ))
        fig.update_yaxes(title="Tỷ lệ tiền TĐ / TĐ tự khai (%)", range=[0, 100], gridcolor=GRID_COLOR)
    fig.update_layout(barmode="group")
    fig.update_xaxes(showgrid=False, tickfont=dict(size=12.5))
    return _apply_base_layout(fig, height=300, margin=dict(l=12, r=18, t=34, b=36))


def fig_ab_overlap_comparison(exp1_df: pd.DataFrame, dataset_label: str) -> go.Figure:
    """Interactive grouped bar chart comparing Method A (StratifiedKFold) vs Method B (StratifiedGroupKFold)."""
    sub = exp1_df[exp1_df["Dataset"] == dataset_label].sort_values("B_ROC-AUC_Mean", ascending=True)
    short = {"Logistic Regression": "LR", "Decision Tree": "DT", "KNN": "KNN", "Random Forest": "RF",
             "SVM (Linear)": "SVM", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Stacking Ensemble": "Stacking"}
    names = [short.get(m, m) for m in sub["Mô hình"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Phương pháp A (StratifiedKFold — có trùng X)",
        x=names,
        y=sub["A_ROC-AUC_Mean"].astype(float),
        marker=dict(color=SLATE_MID),
        hovertemplate="<b>%{x} (A)</b><br>ROC-AUC: %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Phương pháp B (StratifiedGroupKFold — 0% trùng X)",
        x=names,
        y=sub["B_ROC-AUC_Mean"].astype(float),
        marker=dict(color=PRIMARY),
        hovertemplate="<b>%{x} (B)</b><br>ROC-AUC: %{y:.4f}<extra></extra>",
    ))
    y_lo = 0.75 if dataset_label == "CDC BRFSS 2015" else 0.80
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="ROC-AUC (Mean 5-fold)", range=[y_lo, 1.02], gridcolor=GRID_COLOR)
    fig.update_xaxes(showgrid=False)
    return _apply_base_layout(fig, height=320, margin=dict(l=12, r=16, t=42, b=32))


def fig_cdc_sample_size_curve(exp2_df: pd.DataFrame) -> go.Figure:
    """Interactive line chart of CDC sample size sensitivity on fixed internal validation set."""
    fig = go.Figure()
    focus = ["XGBoost", "LightGBM", "Stacking Ensemble", "Logistic Regression", "Random Forest"]
    palette = [PRIMARY, "#0F766E", "#334155", "#64748B", "#94A3B8"]
    for m_name, col_c in zip(focus, palette):
        sub = exp2_df[exp2_df["Mô hình"] == m_name].sort_values("n_train")
        fig.add_trace(go.Scatter(
            x=sub["n_train"].astype(int),
            y=sub["ROC-AUC"].astype(float),
            mode="lines+markers",
            name=m_name,
            line=dict(color=col_c, width=2.4 if m_name in ("XGBoost", "LightGBM") else 1.8),
            marker=dict(size=7),
            hovertemplate=f"<b>{m_name}</b><br>n_train: %{{x:,}}<br>ROC-AUC: %{{y:.4f}}<extra></extra>",
        ))
    fig.update_xaxes(title="Số mẫu huấn luyện (CDC nội bộ X_train)", gridcolor=GRID_COLOR, tickformat=",")
    fig.update_yaxes(title="ROC-AUC (Fixed Val, 0% overlap)", gridcolor=GRID_COLOR)
    return _apply_base_layout(fig, height=320, margin=dict(l=12, r=18, t=42, b=40))
