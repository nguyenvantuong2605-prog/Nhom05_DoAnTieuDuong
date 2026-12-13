"""
Design System tokens, global CSS, and Lucide-style inline SVG icons for MediLife ML.
Reference palette: Medical SaaS Light (#00A995 primary, #E8F7F5 accent, #F6F8FA canvas).
"""

TOKENS = {
    "primary": "#00A995",       # Brand Teal (brand mark, charts)
    "action": "#007F73",        # Action Teal (WCAG AA 4.90:1 with #FFFFFF)
    "action_dark": "#00695F",   # Action Teal hover/active (6.59:1 with #FFFFFF)
    "primary_dark": "#00695F",
    "accent": "#E8F7F5",
    "bg": "#F6F8FA",
    "card": "#FFFFFF",
    "text": "#0F172A",
    "muted": "#475569",         # Secondary Text (7.12:1 on #F6F8FA, 7.58:1 on #FFFFFF)
    "border": "#E2E8F0",
    "ok_fg": "#00695F",
    "ok_bg": "#E8F7F5",
    "warn_fg": "#92400E",       # 6.84:1 on #FFFBEB
    "warn_bg": "#FFFBEB",
    "risk_fg": "#B91C1C",       # 5.91:1 on #FEF2F2
    "risk_bg": "#FEF2F2",
}

# Crisp Lucide-style 24x24 stroke icons (no emojis used as UI icons)
_ICONS = {
    "brand": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/><path d="M7.5 11.5h2l1.2-2.5 1.8 5 1.3-2.5h2.7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "trend": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><polyline points="16 7 22 7 22 13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "target": '<circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="5" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="m9 12 2 2 4-4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="4" y1="10" x2="4" y2="3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="12" y1="21" x2="12" y2="12" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="12" y1="8" x2="12" y2="3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="20" y1="21" x2="20" y2="16" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="20" y1="12" x2="20" y2="3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="1" y1="14" x2="7" y2="14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="9" y1="8" x2="15" y2="8" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="17" y1="16" x2="23" y2="16" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
    "info": '<circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><line x1="12" y1="16" x2="12" y2="12" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="12" y1="8" x2="12.01" y2="8" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3" fill="none" stroke="currentColor" stroke-width="2"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3" fill="none" stroke="currentColor" stroke-width="2"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" fill="none" stroke="currentColor" stroke-width="2"/>',
}


def svg_icon(name: str, size: int = 18, color: str = "#00A995") -> str:
    body = _ICONS.get(name, _ICONS["info"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'style="color:{color};flex-shrink:0;display:inline-block;vertical-align:middle;" '
        f'xmlns="http://www.w3.org/2000/svg">{body}</svg>'
    )


def get_global_css() -> str:
    t = TOKENS
    return f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --ml-primary: {t['primary']};
            --ml-action: {t['action']};
            --ml-action-dark: {t['action_dark']};
            --ml-primary-dark: {t['primary_dark']};
            --ml-accent: {t['accent']};
            --ml-bg: {t['bg']};
            --ml-card: {t['card']};
            --ml-text: {t['text']};
            --ml-muted: {t['muted']};
            --ml-border: {t['border']};
            --ml-radius: 12px;
        }}

        html, body, [class*="css"] {{
            font-family: 'Be Vietnam Pro', 'Inter', 'Segoe UI', 'Roboto', system-ui, -apple-system, sans-serif !important;
            color: var(--ml-text);
        }}

        .stApp {{
            background-color: var(--ml-bg);
        }}

        /* Hide noisy Streamlit default chrome while keeping sidebar collapse toggle */
        #MainMenu, footer, [data-testid="stDeployButton"] {{
            visibility: hidden;
        }}
        header[data-testid="stHeader"] {{
            background-color: transparent;
            height: 2.2rem;
        }}

        .block-container {{
            padding-top: 1.0rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1400px;
        }}

        .katex-mathml, .katex-mathml * {{
            display: none !important;
        }}

        /* Sidebar shell matching Medical SaaS reference */
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid var(--ml-border);
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.1rem;
        }}

        .ml-brand {{
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding: 0.25rem 0.2rem 1.05rem 0.2rem;
            margin-bottom: 0.5rem;
        }}
        .ml-brand-mark {{
            width: 40px;
            height: 40px;
            border-radius: 10px;
            background-color: var(--ml-action);
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .ml-brand-title {{
            font-size: 1.0625rem;
            font-weight: 700;
            color: var(--ml-text);
            line-height: 1.25;
        }}
        .ml-brand-sub {{
            font-size: 0.8125rem;
            font-weight: 500;
            color: var(--ml-muted);
            line-height: 1.3;
            margin-top: 0.1rem;
        }}

        .ml-nav-group {{
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: var(--ml-muted);
            text-transform: uppercase;
            padding: 0.8rem 0.35rem 0.35rem 0.35rem;
        }}

        /* Sidebar navigation buttons: ghost vs active Action Teal pill (4.90:1 AA) */
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 0.56rem 0.85rem !important;
            font-size: 0.90rem !important;
            font-weight: 500 !important;
            box-shadow: none !important;
            margin-bottom: 0.2rem !important;
            transition: background-color 0.15s ease, color 0.15s ease !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: #1E293B !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: var(--ml-accent) !important;
            color: var(--ml-action-dark) !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: var(--ml-action) !important;
            border: 1px solid var(--ml-action) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: none !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
            background-color: var(--ml-action-dark) !important;
            border-color: var(--ml-action-dark) !important;
        }}
        button:focus-visible {{
            outline: 2px solid var(--ml-action) !important;
            outline-offset: 2px !important;
        }}

        .ml-sidebar-footer {{
            margin-top: 1.4rem;
            padding-top: 0.9rem;
            border-top: 1px solid var(--ml-border);
            font-size: 0.8125rem;
            color: var(--ml-muted);
            line-height: 1.55;
        }}

        /* Main content primary buttons */
        .stMain button[kind="primary"] {{
            background-color: var(--ml-action) !important;
            border: 1px solid var(--ml-action) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            color: #FFFFFF !important;
        }}
        .stMain button[kind="primary"]:hover {{
            background-color: var(--ml-action-dark) !important;
            border-color: var(--ml-action-dark) !important;
        }}

        /* Page header */
        .ml-page-title {{
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--ml-text);
            line-height: 1.24;
            margin: 0;
            text-wrap: balance;
        }}
        .ml-page-sub {{
            font-size: 0.94rem;
            color: var(--ml-muted);
            margin-top: 0.3rem;
            margin-bottom: 0;
            max-width: 72ch;
            line-height: 1.5;
            text-wrap: pretty;
        }}

        /* Flat SaaS KPI Cards (no nested heavy shadows) */
        .ml-kpi-card {{
            background: var(--ml-card);
            border: 1px solid var(--ml-border);
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: none;
            height: 100%;
        }}
        .ml-kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.55rem;
        }}
        .ml-kpi-icon {{
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background: var(--ml-accent);
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .ml-kpi-label {{
            font-size: 0.875rem;
            font-weight: 600;
            color: var(--ml-muted);
            text-wrap: balance;
        }}
        .ml-kpi-value {{
            font-size: 1.625rem;
            font-weight: 700;
            color: var(--ml-text);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            letter-spacing: -0.02em;
        }}
        .ml-kpi-sub {{
            font-size: 0.8125rem;
            color: var(--ml-muted);
            margin-top: 0.3rem;
            line-height: 1.4;
        }}

        /* Clean flat notice (no side-tab border-left accent; comfortable 60-72ch measure) */
        .ml-notice {{
            display: flex;
            align-items: flex-start;
            gap: 0.65rem;
            background: #FFFFFF;
            border: 1px solid var(--ml-border);
            border-radius: 10px;
            padding: 0.78rem 1rem;
            font-size: 0.875rem;
            line-height: 1.55;
            color: var(--ml-muted);
            max-width: 78ch;
            margin: 0.65rem 0 1.05rem 0;
            text-wrap: pretty;
        }}
        .ml-notice strong {{
            color: var(--ml-text);
        }}

        /* Streamlit bordered containers as subtle flat SaaS cards */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--ml-card);
            border: 1px solid var(--ml-border) !important;
            border-radius: 12px !important;
            box-shadow: none;
        }}

        /* Flatten radio pills & typography consistency */
        div[role="radiogroup"] label {{
            font-size: 0.90rem !important;
            color: var(--ml-text) !important;
        }}
        .stMarkdown p, .stMarkdown li {{
            font-size: 0.9375rem;
            line-height: 1.58;
            text-wrap: pretty;
        }}
        .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {{
            text-wrap: balance;
        }}

        /* Risk banners (neutral slate for below-threshold — never green "safe" claim) */
        .risk-banner {{
            padding: 0.95rem 1.15rem;
            border-radius: 10px;
            margin-bottom: 0.8rem;
        }}
        .risk-banner-high {{
            background: {t['risk_bg']};
            border: 1px solid #FECACA;
            color: {t['risk_fg']};
        }}
        .risk-banner-mid {{
            background: {t['warn_bg']};
            border: 1px solid #FDE68A;
            color: {t['warn_fg']};
        }}
        .risk-banner-low {{
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
            color: #1E293B;
        }}
        .risk-banner-title {{
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }}
        .risk-banner-desc {{
            font-size: 0.85rem;
            opacity: 0.95;
        }}

        [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
            font-size: 1.24rem !important;
            font-weight: 700 !important;
            color: var(--ml-text);
        }}

        /* Selectbox in header styled cleanly */
        div[data-baseweb="select"] > div {{
            background-color: #FFFFFF !important;
            border-color: var(--ml-border) !important;
            border-radius: 10px !important;
        }}

        /* Consistent SaaS polish for expanders, radio pills, secondary buttons, and wide tables */
        [data-testid="stExpander"] {{
            background-color: var(--ml-card);
            border: 1px solid var(--ml-border) !important;
            border-radius: 12px !important;
            overflow: hidden;
        }}
        [data-testid="stExpander"] summary {{
            font-weight: 600 !important;
            color: var(--ml-text) !important;
            font-size: 0.90rem !important;
        }}
        .stMain button[kind="secondary"] {{
            border-radius: 10px !important;
            border: 1px solid var(--ml-border) !important;
            background-color: #FFFFFF !important;
            color: var(--ml-text) !important;
            font-weight: 500 !important;
        }}
        .stMain button[kind="secondary"]:hover {{
            border-color: var(--ml-primary) !important;
            color: var(--ml-primary-dark) !important;
            background-color: var(--ml-accent) !important;
        }}
        [data-testid="stDataFrame"], .stPlotlyChart {{
            max-width: 100%;
            overflow-x: auto;
        }}

        /* Responsive breakpoints (1366, 1024, compact viewports) */
        @media (max-width: 1366px) {{
            .block-container {{
                padding-left: 1.4rem;
                padding-right: 1.4rem;
            }}
            .ml-page-title {{
                font-size: 1.52rem;
            }}
            .ml-kpi-value {{
                font-size: 1.42rem;
            }}
        }}
        @media (max-width: 1024px) {{
            .block-container {{
                padding-left: 1.0rem;
                padding-right: 1.0rem;
            }}
            .ml-page-title {{
                font-size: 1.38rem;
            }}
            .ml-kpi-card {{
                padding: 0.85rem 0.95rem;
            }}
            .ml-kpi-value {{
                font-size: 1.28rem;
            }}
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 0.75rem;
                padding-right: 0.75rem;
                padding-top: 0.75rem;
            }}
            .ml-page-title {{
                font-size: 1.25rem;
            }}
            .ml-page-sub {{
                font-size: 0.82rem;
            }}
        }}

        @media (prefers-reduced-motion: reduce) {{
            * {{ transition: none !important; animation: none !important; }}
        }}
    </style>
    """
