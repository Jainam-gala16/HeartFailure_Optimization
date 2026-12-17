"""
Heart Failure Survival — Reproducibility Dashboard
==================================================

    streamlit run app.py

Pages
  1. Overview            – the project at a glance + headline findings
  2. Data explorer       – descriptive statistics, distributions, correlations, raw data
  3. Model comparison    – paper vs authors' code vs our code, full vs two-feature model
  4. Feature importance  – permutation, Gini, coefficients, statistical tests, rank agreement
  5. Prediction tool     – enter a patient, compare the full model with the two-feature model

Educational research demonstration only – not for clinical use.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import hf_core as core

# ==========================================================================
# Page setup & theme
# ==========================================================================
# ---- Project name: change it here and it updates everywhere ----------------------
APP_NAME = "HeartSight"
APP_TAGLINE = "Seeing survival in two blood-test values"

st.set_page_config(
    page_title=f"{APP_NAME} · Heart Failure Survival",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Palette (validated for colour-blind separation & contrast on dark surface) ----
SURFACE = "#0b1220"
C_SURVIVED = "#338ced"     # blue
C_DECEASED = "#e76624"     # orange
C_FULL = C_SURVIVED
C_TWO = C_DECEASED
C_TEAL = "#00a888"
C_GOLD = "#d28e05"
C_VIOLET = "#9887ef"
C_NEUTRAL = "#56627a"
GOOD, WARN, CRIT = "#22c55e", "#f5b83d", "#f25f5c"
REF_LINE = "rgba(255,255,255,.35)"
SOURCE_COLORS = {"Paper": "#8b97ad", "Authors' protocol": C_GOLD, "Our code": C_TEAL}
OUTCOME_COLORS = {"Survived": C_SURVIVED, "Deceased": C_DECEASED}
FS_COLORS = {"Full Model": C_FULL, "Two-Feature Model": C_TWO}
MODEL_COLORS = [C_SURVIVED, C_DECEASED, C_TEAL, C_GOLD]
DIVERGING = [[0.0, C_SURVIVED], [0.5, "#1c2538"], [1.0, C_DECEASED]]
SEQUENTIAL = [[0.0, "#121a2b"], [0.45, "#7a3414"], [1.0, "#ff9b5e"]]
SEQUENTIAL_R = [[0.0, "#ff9b5e"], [0.55, "#7a3414"], [1.0, "#121a2b"]]

# ---- Global CSS ---------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"], .stApp, button, input, textarea, select {
        font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    }
    h1, h2, h3, h4 {font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important; letter-spacing: -.02em;}

    /* App background with soft glows */
    .stApp {
        background:
          radial-gradient(1200px 600px at 10% -10%, rgba(51,140,237,.16), transparent 60%),
          radial-gradient(900px 500px at 100% 0%, rgba(231,102,36,.13), transparent 55%),
          radial-gradient(800px 600px at 50% 120%, rgba(0,168,136,.08), transparent 60%),
          #070b14;
    }
    [data-testid="stHeader"] {background: transparent;}
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1400px;}

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1324 0%, #080d19 100%);
        border-right: 1px solid rgba(255,255,255,.06);
    }
    /* Brand: gradient wordmark + animated ECG */
    .brand {padding: .2rem .35rem 1.1rem .35rem;}
    .brand-word {font-family:'Plus Jakarta Sans','Inter',system-ui,sans-serif; font-weight:800;
                 font-size: 2.45rem; line-height: 1; letter-spacing: -.045em;
                 background: linear-gradient(90deg, #7cc0ff 0%, #c9a3ff 50%, #ff9a6b 100%);
                 background-size: 200% auto; -webkit-background-clip: text; background-clip: text;
                 color: transparent; animation: shine 6s linear infinite;}
    @keyframes shine {to {background-position: 200% center;}}
    .brand-sub {font-size: .7rem; letter-spacing: .32em; text-transform: uppercase; color: #7f8ba3;
                margin: .55rem 0 .2rem .1rem; font-weight: 600;}
    .ecg {width: 100%; height: 38px; display:block; overflow: visible; margin-top: .55rem;}
    .ecg .trace {fill:none; stroke: url(#ecgGrad); stroke-width: 2.6; stroke-linejoin: round; stroke-linecap: round;
                 stroke-dasharray: 420; stroke-dashoffset: 420; animation: beat 2.6s ease-in-out infinite;
                 filter: drop-shadow(0 0 4px rgba(201,163,255,.55));}
    .ecg .base {fill:none; stroke: rgba(255,255,255,.07); stroke-width: 2.6; stroke-linejoin: round;}
    @keyframes beat {0% {stroke-dashoffset: 420;} 55% {stroke-dashoffset: 0;} 100% {stroke-dashoffset: -420;}}
    [data-testid="stSidebar"] [data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"] {overflow-x: hidden;}
    .nav-label {font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; color:#5f6c86;
                margin:.6rem 0 .4rem .3rem; font-weight:600;}
    [data-testid="stSidebar"] [role="radiogroup"] {gap: .25rem;}
    [data-testid="stSidebar"] [role="radiogroup"] > label {
        padding: .62rem .8rem; border-radius: 11px; margin: 0; width: 100%; box-sizing: border-box;
        border: 1px solid transparent; transition: all .15s ease; cursor: pointer;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:hover {background: rgba(255,255,255,.04);}
    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(51,140,237,.20), rgba(51,140,237,.04));
        border: 1px solid rgba(51,140,237,.35);
        box-shadow: inset 3px 0 0 #338ced;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child {display: none;}
    [data-testid="stSidebar"] [role="radiogroup"] p,
    [data-testid="stSidebar"] [role="radiogroup"] label div {
        font-size: .97rem !important; font-weight: 500; color: #c3cde0 !important; opacity: 1 !important;}
    [data-testid="stSidebar"] [role="radiogroup"] > label:hover p {color: #ffffff !important;}
    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {
        color: #ffffff !important; font-weight: 700;}
    .side-card {background: rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07);
                border-radius: 14px; padding: .85rem 1rem; font-size: .82rem; color:#aab5ca; line-height:1.65;}
    .side-card b {color:#eef2fa;}
    .side-warn {font-size:.74rem; color:#7f8ba3; line-height:1.5; padding:.2rem .2rem;}

    /* Page header */
    .page-head {margin: 0 0 1.3rem 0;}
    .eyebrow {display:inline-flex; align-items:center; gap:.4rem; font-size:.72rem; font-weight:600;
              letter-spacing:.14em; text-transform:uppercase; color:#7cb8ff;
              background: rgba(51,140,237,.12); border:1px solid rgba(51,140,237,.28);
              padding:.28rem .7rem; border-radius:999px;}
    .page-head h1 {font-size: 2.25rem; font-weight: 800; margin: .65rem 0 .25rem 0; color:#f4f7fc;}
    .page-head p {color:#93a0b8; font-size:1.02rem; margin:0; max-width: 900px;}

    /* Hero */
    .hero {position:relative; overflow:hidden; padding: 2.1rem 2.2rem; border-radius: 24px; margin-bottom: 1.4rem;
           background: linear-gradient(135deg, rgba(20,32,58,.92), rgba(12,18,34,.92));
           border: 1px solid rgba(255,255,255,.08);
           box-shadow: 0 20px 60px rgba(0,0,0,.35);}
    .hero:before {content:""; position:absolute; inset:-40% -10% auto auto; width:520px; height:520px;
                  background: radial-gradient(circle, rgba(231,102,36,.28), transparent 65%);}
    .hero:after {content:""; position:absolute; inset:auto auto -55% -10%; width:520px; height:520px;
                 background: radial-gradient(circle, rgba(51,140,237,.25), transparent 65%);}
    .hero > * {position:relative; z-index:1;}
    .hero h1 {font-size: 2.25rem; line-height:1.12; font-weight: 800; margin: .8rem 0 .7rem 0; color:#f4f7fc; max-width: 880px;}
    .grad {background: linear-gradient(90deg, #7cc0ff 0%, #c9a3ff 45%, #ff9a6b 100%);
           -webkit-background-clip: text; background-clip: text; color: transparent;}
    .hero p {color:#a7b3c9; font-size:1.06rem; max-width: 860px; margin:0; line-height:1.6;}
    .chip {display:inline-block; padding:.3rem .75rem; border-radius:999px; font-size:.78rem; margin:.9rem .4rem 0 0;
           background: rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.10); color:#c9d3e6;}

    /* KPI cards */
    .kpi {background: linear-gradient(180deg, rgba(255,255,255,.045), rgba(255,255,255,.015));
          border:1px solid rgba(255,255,255,.08); border-radius:18px; padding:1.05rem 1.15rem; height:100%;
          position:relative; overflow:hidden;}
    .kpi:before {content:""; position:absolute; left:0; top:0; height:3px; width:100%;
                 background: var(--accent);}
    .kpi-top {display:flex; justify-content:space-between; align-items:center; color:#8a97b1;
              font-size:.78rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;}
    .kpi-icon {width:34px; height:34px; border-radius:10px; display:grid; place-items:center; font-size:1rem;
               background: color-mix(in srgb, var(--accent) 18%, transparent);}
    .kpi-value {font-family:'Plus Jakarta Sans','Inter',system-ui,sans-serif; font-size:2rem; font-weight:800; color:#f4f7fc; margin:.45rem 0 .1rem 0;}
    .kpi-sub {font-size:.8rem; color:#8a97b1;}

    /* Finding / feature cards */
    .card {background: rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.08);
           border-radius:18px; padding:1.1rem 1.2rem; height:100%;}
    .card h4 {margin:.55rem 0 .35rem 0; font-size:1.02rem; color:#eef2fa;}
    .card p {margin:0; font-size:.9rem; color:#a2aec4; line-height:1.55;}
    .card .ic {width:38px; height:38px; border-radius:11px; display:grid; place-items:center; font-size:1.1rem;
               background: color-mix(in srgb, var(--accent) 20%, transparent);
               border: 1px solid color-mix(in srgb, var(--accent) 40%, transparent);}
    .big {font-family:'Plus Jakarta Sans','Inter',system-ui,sans-serif; font-weight:800; color:#f4f7fc;}
    .section {font-family:'Plus Jakarta Sans','Inter',system-ui,sans-serif; font-size:1.25rem; font-weight:700; color:#eef2fa;
              margin: 1.8rem 0 .8rem 0; display:flex; align-items:center; gap:.6rem;}
    .section:after {content:""; flex:1; height:1px; background: linear-gradient(90deg, rgba(255,255,255,.12), transparent);}

    /* Tabs as pills */
    .stTabs [data-baseweb="tab-list"] {gap:.35rem; background: rgba(255,255,255,.03); padding:.35rem;
        border-radius: 14px; border:1px solid rgba(255,255,255,.07); width: fit-content; max-width:100%; flex-wrap: wrap;}
    .stTabs [data-baseweb="tab"] {height: 2.4rem; padding: 0 1rem; border-radius: 10px; background: transparent;
        color:#93a0b8; font-weight:500;}
    .stTabs [aria-selected="true"] {background: linear-gradient(135deg, #338ced, #2a6fc0) !important; color:#fff !important;
        box-shadow: 0 6px 18px rgba(51,140,237,.35);}
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}
    .stTabs [data-baseweb="tab-panel"] {padding-top: 1.2rem;}

    /* Bordered containers -> glass cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #0d1424; border-radius: 18px !important;
        border-color: rgba(255,255,255,.08) !important;
    }

    /* Native metrics */
    [data-testid="stMetric"] {background: rgba(255,255,255,.035); border:1px solid rgba(255,255,255,.08);
        border-radius:16px; padding: .85rem 1rem;}
    [data-testid="stMetricValue"] {font-family:'Plus Jakarta Sans','Inter',system-ui,sans-serif; font-weight:800; font-size:1.7rem;}
    [data-testid="stMetricLabel"] p {color:#8a97b1; font-size:.8rem; text-transform:uppercase; letter-spacing:.05em;}

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px; border:1px solid rgba(255,255,255,.12); background: rgba(255,255,255,.04);
        font-weight: 600; transition: all .15s ease;}
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #338ced; background: rgba(51,140,237,.14); transform: translateY(-1px);}

    /* Inputs, tables, expanders, alerts */
    [data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden; border:1px solid rgba(255,255,255,.07);}
    [data-testid="stExpander"] {border-radius: 14px; border-color: rgba(255,255,255,.08); background: rgba(255,255,255,.02);}
    [data-testid="stAlert"] {border-radius: 14px;}
    div[data-baseweb="select"] > div, .stNumberInput input {border-radius: 10px !important;}

    /* Prediction tool */
    .risk-num {font-family:'Plus Jakarta Sans','Inter',system-ui,sans-serif; font-size:3.1rem; font-weight:800; line-height:1; margin:.3rem 0;}
    .risk-label {font-size:.78rem; letter-spacing:.1em; text-transform:uppercase; color:#8a97b1; font-weight:600;}
    .badge {display:inline-block; padding:.25rem .7rem; border-radius:999px; font-size:.78rem; font-weight:700;
            border:1px solid; margin-top:.4rem;}
    .bar-track {height:10px; border-radius:999px; background: rgba(255,255,255,.07); overflow:hidden; margin-top:.8rem;}
    .bar-fill {height:100%; border-radius:999px;}
    .pill {display:inline-block; padding:3px 11px; border-radius:999px; font-size:.76rem; margin-right:6px;
           border:1px solid rgba(255,255,255,.14); color:#b7c2d6; background: rgba(255,255,255,.03);}
    .small-muted {font-size: .82rem; color:#6f7c95;}
    /* Dark HTML tables */
    .tblwrap {border-radius:16px; border:1px solid rgba(255,255,255,.08); overflow:auto; background:#0d1424;
              margin: .4rem 0 1rem 0;}
    .tbl {width:100%; border-collapse:separate; border-spacing:0; font-size:.92rem;}
    .tbl thead th {position:sticky; top:0; z-index:1; background:#131d33; color:#9fb0cc; font-weight:600;
                   font-size:.76rem; letter-spacing:.06em; text-transform:uppercase; text-align:left;
                   padding:.8rem 1rem; border-bottom:1px solid rgba(255,255,255,.10); white-space:nowrap;}
    .tbl td {padding:.7rem 1rem; color:#d5dcea; border-bottom:1px solid rgba(255,255,255,.05);}
    .tbl td.first {color:#f4f7fc; font-weight:600;}
    .tbl .num {text-align:right; font-variant-numeric: tabular-nums; white-space:nowrap;}
    .tbl tbody tr:nth-child(even) td {background: rgba(255,255,255,.018);}
    .tbl tbody tr:hover td {background: rgba(51,140,237,.10);}
    .tbl .na {color:#56627a;}
    .sig {white-space:nowrap; display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.74rem; font-weight:700;
          color:#4ade80; background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.35);}

    /* Readable text even if Streamlit itself is in light mode */
    .stApp, .stApp p, .stApp li, [data-testid="stMarkdownContainer"] {color: #c9d3e6;}
    [data-testid="stMarkdownContainer"] strong {color:#f4f7fc;}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#8a97b1 !important;}
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, .stApp label {color:#b7c2d6 !important;}
    [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {color:#8a97b1 !important;}
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {color:#d5dcea !important;}
    /* ---- Force dark controls even if Streamlit runs in light mode ---- */
    div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"],
    div[data-baseweb="textarea"], .stNumberInput div[data-baseweb="input"] {
        background-color:#121b2f !important; border-color: rgba(255,255,255,.14) !important;}
    div[data-baseweb="select"] *, div[data-baseweb="input"] input, div[data-baseweb="base-input"] input,
    .stNumberInput input, textarea {color:#e6ebf5 !important; -webkit-text-fill-color:#e6ebf5 !important;
        background-color: transparent !important;}
    div[data-baseweb="select"] svg {fill:#93a0b8 !important;}
    [data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"], ul[role="listbox"],
    ul[role="listbox"] li {background-color:#121b2f !important; color:#e6ebf5 !important;}
    ul[role="listbox"] li:hover, ul[role="listbox"] li[aria-selected="true"] {background-color:#1d2a47 !important;}
    span[data-baseweb="tag"] {background-color: rgba(51,140,237,.25) !important; color:#e6ebf5 !important;}
    span[data-baseweb="tag"] * {color:#e6ebf5 !important;}
    [data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"], .stNumberInput button {
        background-color:#1a2540 !important; color:#e6ebf5 !important; border-color: rgba(255,255,255,.10) !important;}
    .stButton > button, .stDownloadButton > button {color:#e6ebf5 !important; background-color:#121b2f !important;}
    .stButton > button p, .stDownloadButton > button p {color:#e6ebf5 !important;}
    [data-testid="stExpander"] details, [data-testid="stExpander"] summary {background-color:#0d1424 !important;}
    [data-testid="stExpander"] summary svg {fill:#93a0b8 !important; color:#93a0b8 !important;}
    [data-testid="stAlert"], [data-testid="stAlertContainer"] {background-color: rgba(51,140,237,.10) !important;
        border:1px solid rgba(51,140,237,.30) !important; border-radius:14px;}
    [data-testid="stAlert"] p, [data-testid="stAlertContainer"] p, [data-testid="stAlert"] code {color:#d5dcea !important;}
    [data-testid="stAlert"] code {background: rgba(255,255,255,.08) !important;}
    .stRadio label p, .stCheckbox label p, [data-testid="stToggle"] label p, .stToggle label p {color:#c9d3e6 !important;}
    [data-testid="stThumbValue"], [data-testid="stSlider"] [role="slider"] + div {color:#7cb8ff !important;}
    [data-testid="stTooltipIcon"] svg {stroke:#8a97b1 !important;}
    [data-testid="stProgress"] p {color:#c9d3e6 !important;}
    code {color:#ffb27a !important; background: rgba(255,255,255,.06) !important;}
    hr {border-color: rgba(255,255,255,.08) !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

_V = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

# ---- Plotly theme shared by every chart ----------------------------------------
_AXIS = dict(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.14)",
             linecolor="rgba(255,255,255,.10)", tickfont=dict(color="#93a0b8"),
             title=dict(font=dict(color="#b7c2d6")))
pio.templates["hf_dark"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, system-ui, sans-serif", color="#c9d3e6", size=13),
    title=dict(font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=16, color="#eef2fa"),
               x=0.01, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=MODEL_COLORS + [C_VIOLET],
    xaxis=_AXIS, yaxis=_AXIS,
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#c9d3e6"), orientation="h",
                yanchor="bottom", y=1.02, xanchor="right", x=1),
    hoverlabel=dict(bgcolor="#111a2e", bordercolor="#2b3b5e", font=dict(color="#eef2fa", family="Inter")),
    bargap=.28, bargroupgap=.08,
    coloraxis=dict(colorbar=dict(outlinewidth=0, tickfont=dict(color="#93a0b8"))),
))
pio.templates.default = "plotly_dark+hf_dark"
px.defaults.template = "plotly_dark+hf_dark"

PLOT_LAYOUT = dict(margin=dict(l=10, r=10, t=60, b=10), legend_title_text="",
                   hoverlabel=dict(namelength=-1))
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


_BOX_DEPTH = [0]


@contextmanager
def boxed():
    """Glass card container (plain container on very old Streamlit)."""
    try:
        c = st.container(border=True)
    except TypeError:
        c = st.container()
    _BOX_DEPTH[0] += 1
    try:
        with c:
            yield c
    finally:
        _BOX_DEPTH[0] -= 1


CARD_BG = "#0d1424"          # solid chart background = card colour (never white)
TEXT_HI, TEXT_MID, TEXT_LO = "#f4f7fc", "#d5dcea", "#aeb9cd"
GRID = "rgba(255,255,255,.07)"


def style_fig(fig):
    """Force the dark look on any figure (works even if Plotly templates are ignored)."""
    title = fig.layout.title.text
    has_title = bool(title)
    fig.update_layout(
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color=TEXT_MID, size=14),
        margin=dict(l=16, r=16, t=100 if has_title else 40, b=16),
        legend_title_text="",
        hoverlabel=dict(bgcolor="#162036", bordercolor="#2b3b5e", namelength=-1,
                        font=dict(color=TEXT_HI, size=13, family="Inter, sans-serif")),
    )
    if has_title:
        if not title.startswith("<b>"):
            title = f"<b>{title}</b>"
        fig.update_layout(title=dict(text=title, x=0.5, xanchor="center", y=0.97, yanchor="top",
                                     font=dict(size=20, color=TEXT_HI,
                                               family="Plus Jakarta Sans, Inter, Segoe UI, sans-serif")))
    if fig.layout.legend.y is None:   # not set by the chart itself -> centred under the title
        fig.update_layout(legend=dict(orientation="h", x=0.5, xanchor="center", y=1.02, yanchor="bottom",
                                      font=dict(size=13, color=TEXT_MID), bgcolor="rgba(0,0,0,0)"))
    else:
        fig.update_layout(legend=dict(font=dict(size=13, color=TEXT_MID), bgcolor="rgba(0,0,0,0)"))
    axis = dict(gridcolor=GRID, zerolinecolor="rgba(255,255,255,.18)", linecolor="rgba(255,255,255,.12)",
                tickfont=dict(size=13, color=TEXT_LO), title_font=dict(size=14, color=TEXT_MID))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    for ann in fig.layout.annotations or []:
        if ann.font.color is None:
            ann.font.color = TEXT_MID
    return fig


def show(fig, **kw):
    """Render a Plotly figure with the dashboard style, inside a glass card."""
    style_fig(fig)
    if _BOX_DEPTH[0]:
        st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, **STRETCH, **kw)
    else:
        with boxed():
            st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, **STRETCH, **kw)


def page_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(f'<div class="page-head"><span class="eyebrow">{eyebrow}</span>'
                f'<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


def kpi(col, icon, label, value, sub="", accent=C_SURVIVED):
    col.markdown(f'<div class="kpi" style="--accent:{accent}"><div class="kpi-top"><span>{label}</span>'
                 f'<span class="kpi-icon">{icon}</span></div><div class="kpi-value">{value}</div>'
                 f'<div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def html_table(data: pd.DataFrame, fmt: dict | None = None, style: dict | None = None,
               index: bool = False, max_height: int | None = None, bold_first: bool = True):
    """Dark, readable HTML table (replaces the white default grid).
    fmt:   {column: format string like '{:.3f}' or a function}
    style: {column: function(value) -> css string}"""
    import html as _h
    fmt, style = fmt or {}, style or {}
    d = data.reset_index() if index else data
    num_cols = {c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])}
    head = "".join(f"<th class='{'num' if c in num_cols else ''}'>{_h.escape(str(c))}</th>" for c in d.columns)
    rows = []
    for _, r in d.iterrows():
        cells = []
        for j, c in enumerate(d.columns):
            v = r[c]
            if isinstance(v, float) and np.isnan(v):
                txt = "<span class='na'>—</span>"
            elif c in fmt:
                f = fmt[c]
                txt = f(v) if callable(f) else f.format(v)
            elif isinstance(v, (float, np.floating)):
                txt = f"{v:,.3f}"
            else:
                txt = _h.escape(str(v))
            css = style[c](v) if c in style else ""
            cls = ("num " if c in num_cols else "") + ("first" if j == 0 and bold_first else "")
            cells.append(f"<td class='{cls}' style='{css}'>{txt}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    mh = f"max-height:{max_height}px;" if max_height else ""
    st.markdown(f"<div class='tblwrap' style='{mh}'><table class='tbl'><thead><tr>{head}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div>", unsafe_allow_html=True)


def card(col, icon, title, body, accent=C_SURVIVED):
    col.markdown(f'<div class="card" style="--accent:{accent}"><div class="ic">{icon}</div>'
                 f'<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def L(feature: str, unit: bool = False) -> str:
    info = core.FEATURE_INFO.get(feature, {})
    name = info.get("label", feature)
    return f"{name} ({info['unit']})" if unit and info.get("unit") else name


# ==========================================================================
# Data & artifacts (cached)
# ==========================================================================
@st.cache_data(show_spinner="Loading dataset…")
def get_data() -> pd.DataFrame:
    df = core.load_data()
    df["Outcome"] = np.where(df[core.TARGET] == 1, "Deceased", "Survived")
    return df


@st.cache_resource(show_spinner=False)
def get_artifacts() -> dict:
    if core.artifacts_exist():
        return core.load_artifacts()
    # No pre-computed artifacts (e.g. first deploy): build a quick version in-app.
    bar = st.progress(0.0, text="No saved results found — training models (quick mode, ~1 min)…")
    art = core.build_artifacts(core.load_data(), n_splits=20, n_repeats=10,
                               progress=lambda f, m: bar.progress(min(f, 1.0), text=m), save=False)
    try:
        core.save_artifacts(art)
    except OSError:
        pass
    bar.empty()
    return art


# Published results of Chicco & Jurman (2020), built in so the comparison never depends on a CSV file.
# Full Model = Table 4 (all clinical features). Two-Feature Model = serum creatinine + ejection fraction table,
# where the paper's F1 and accuracy columns appear swapped; corrected values are stored here.
# "Model" = the closest model in our code (None = method we did not implement).
_PAPER_COLS = ["Feature Set", "Model", "Paper name", "MCC", "F1", "Accuracy", "Sensitivity", "Specificity", "PR AUC", "ROC AUC"]
_PAPER_ROWS = [
    ["Full Model", "Random Forest", "Random forests", 0.384, 0.547, 0.740, 0.491, 0.864, 0.657, 0.800],
    ["Full Model", None, "Decision tree", 0.376, 0.554, 0.737, 0.532, 0.831, 0.506, 0.681],
    ["Full Model", None, "Gradient boosting", 0.367, 0.527, 0.738, 0.477, 0.860, 0.594, 0.754],
    ["Full Model", "Logistic Regression", "Linear regression", 0.332, 0.475, 0.730, 0.394, 0.892, 0.495, 0.643],
    ["Full Model", None, "One rule", 0.319, 0.465, 0.729, 0.383, 0.892, 0.482, 0.637],
    ["Full Model", None, "Artificial neural network", 0.262, 0.483, 0.680, 0.428, 0.815, 0.750, 0.559],
    ["Full Model", "Gaussian Naive Bayes", "Naive Bayes", 0.224, 0.364, 0.696, 0.279, 0.898, 0.437, 0.589],
    ["Full Model", None, "SVM radial", 0.159, 0.182, 0.690, 0.122, 0.967, 0.587, 0.749],
    ["Full Model", None, "SVM linear", 0.107, 0.115, 0.684, 0.072, 0.981, 0.594, 0.754],
    ["Full Model", "K-Nearest Neighbors", "k-nearest neighbors", -0.025, 0.148, 0.624, 0.121, 0.866, 0.323, 0.493],
    ["Two-Feature Model", "Random Forest", "Random forests", 0.418, 0.585, 0.754, 0.541, 0.855, 0.541, 0.698],
    ["Two-Feature Model", None, "Gradient boosting", 0.414, 0.585, 0.750, 0.550, 0.845, 0.673, 0.792],
    ["Two-Feature Model", None, "SVM radial", 0.348, 0.543, 0.720, 0.519, 0.816, 0.494, 0.667],
]


# The authors' own evaluation protocol (github.com/davidechicco/cardiovascular_heart_disease, bin/*.r),
# re-implemented in Python and run on their data file, 100 runs: 80/20 unstratified split, regression random
# forest, linear regression and naive Bayes / k-NN with ROC computed from 0/1 labels (as in the R scripts);
# two-feature model: stratified 70/30 split, 1000-tree classification forest.
_AUTHORS_ROWS = [
    ["Full Model", "Random Forest", "Random forests", 0.374, 0.537, 0.740, 0.486, 0.860, 0.643, 0.792],
    ["Full Model", "Logistic Regression", "Linear regression", 0.331, 0.469, 0.733, 0.385, 0.895, 0.444, 0.640],
    ["Full Model", "Gaussian Naive Bayes", "Naive Bayes", 0.218, 0.353, 0.701, 0.264, 0.902, 0.391, 0.583],
    ["Full Model", "K-Nearest Neighbors", "k-nearest neighbors", -0.013, 0.135, 0.637, 0.108, 0.883, 0.324, 0.496],
    ["Two-Feature Model", "Random Forest", "Random forests", 0.398, 0.580, 0.741, 0.559, 0.828, 0.486, 0.693],
]


def _authors_reference() -> pd.DataFrame:
    wide = pd.DataFrame(_AUTHORS_ROWS, columns=_PAPER_COLS).assign(Source="Authors' protocol")
    return wide.melt(id_vars=["Source", "Feature Set", "Model", "Paper name"],
                     value_vars=core.METRICS, var_name="Metric", value_name="Value")


def _paper_reference() -> pd.DataFrame:
    wide = pd.DataFrame(_PAPER_ROWS, columns=_PAPER_COLS).assign(Source="Paper")
    return wide.melt(id_vars=["Source", "Feature Set", "Model", "Paper name"],
                     value_vars=core.METRICS, var_name="Metric", value_name="Value")


@st.cache_data
def get_reference() -> pd.DataFrame:
    """Paper numbers (always built in) + authors'-code numbers from data/authors_code_results.csv, if filled in."""
    try:
        from_files = core.load_reference_results()
    except Exception:                       # missing or damaged CSV -> fall back to the built-in numbers
        from_files = pd.DataFrame(columns=["Source", "Feature Set", "Model", "Paper name", "Metric", "Value"])
    authors_file = from_files[from_files["Source"] == "Authors' code"]
    if len(authors_file):                   # numbers typed into the CSV from running the R code take priority
        authors = authors_file.assign(Source="Authors' protocol")
    else:
        authors = _authors_reference()
    return pd.concat([_paper_reference(), authors], ignore_index=True)


@st.cache_data
def our_summary(split_results: pd.DataFrame) -> pd.DataFrame:
    return core.summarise_results(split_results)


df = get_data()
art = get_artifacts()
ref = get_reference()
summary = our_summary(art["split_results"])
MODELS = art["models"]

# ==========================================================================
# Sidebar
# ==========================================================================
PAGES = {
    "🏠  Overview": "overview",
    "📊  Data explorer": "data",
    "⚖️  Model comparison": "compare",
    "🧬  Feature importance": "importance",
    "🩺  Prediction tool": "predict",
}

with st.sidebar:
    st.markdown(
        f'''<div class="brand">
          <div class="brand-word">{APP_NAME}</div>
          <div class="brand-sub">Survival · Analytics</div>
          <svg class="ecg" viewBox="0 0 260 38" preserveAspectRatio="none">
            <defs><linearGradient id="ecgGrad" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="260" y2="0">
              <stop offset="0" stop-color="#7cc0ff"/><stop offset=".5" stop-color="#c9a3ff"/>
              <stop offset="1" stop-color="#ff9a6b"/></linearGradient></defs>
            <polyline class="base" points="0,22 78,22 88,22 96,8 106,35 116,3 126,28 134,22 150,22 158,17 166,22 260,22"/>
            <polyline class="trace" points="0,22 78,22 88,22 96,8 106,35 116,3 126,28 134,22 150,22 158,17 166,22 260,22"/>
          </svg>
        </div>''',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-label">Navigate</div>', unsafe_allow_html=True)
    page = PAGES[st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")]
    meta = art["meta"]
    st.markdown('<div class="nav-label" style="margin-top:1.4rem">Evaluation setup</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-card"><b>{meta["n_splits"]}</b> stratified 70/30 splits<br>'
        f'<b>{meta["n_patients"]}</b> patients · seed <b>{meta["random_state"]}</b><br>'
        f'<b>4</b> algorithms × <b>2</b> feature sets<br>'
        f'scikit-learn <b>{meta["sklearn_version"]}</b></div>', unsafe_allow_html=True)
    if meta["n_splits"] < 100:
        st.warning("Quick-mode results. Run `python train.py` for the full 100-split evaluation.")
    st.markdown('<div class="side-warn" style="margin-top:1rem">⚠️ Educational research demonstration. '
                'Predictions are not clinically validated and must not be used for medical decisions.</div>',
                unsafe_allow_html=True)


def mean_of(fs: str, model: str, metric: str) -> float:
    row = summary[(summary["Feature Set"] == fs) & (summary["Model"] == model) & (summary["Metric"] == metric)]
    return float(row["Mean"].iloc[0]) if len(row) else np.nan


# ==========================================================================
# 1. OVERVIEW
# ==========================================================================
def page_overview():
    st.markdown(
        f"""
        <div class="hero">
          <span class="eyebrow">🫀 {APP_NAME} · Reproducibility study</span>
          <h1>Can <span class="grad">two blood-test values</span> predict heart-failure survival?</h1>
          <p>An interactive reproduction of Chicco &amp; Jurman (2020), <i>BMC Medical Informatics and Decision
          Making</i>. The paper claims that <b>serum creatinine</b> and <b>ejection fraction</b> alone predict
          survival as well as all 11 clinical features. We re-ran the full analysis in Python and put it side by
          side with the published numbers and the authors' own code.</p>
          <span class="chip">🧪 Serum creatinine</span><span class="chip">💓 Ejection fraction</span>
          <span class="chip">🌲 Random Forest · Logistic Regression · Naive Bayes · k-NN</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    n = len(df)
    deaths = int(df[core.TARGET].sum())
    k = st.columns(5)
    kpi(k[0], "👥", "Patients", n, "UCI heart failure cohort", C_SURVIVED)
    kpi(k[1], "🕯️", "Deaths", deaths, f"{deaths / n:.1%} during follow-up", C_DECEASED)
    kpi(k[2], "🧬", "Clinical features", len(core.FULL_FEATURES), "follow-up time excluded", C_TEAL)
    kpi(k[3], "📅", "Follow-up", f"{df['time'].median():.0f}<span style='font-size:1rem'> days</span>",
        f"median · range {df['time'].min()}–{df['time'].max()} days", C_GOLD)
    kpi(k[4], "🔁", "Evaluations", f"{meta['n_splits'] * 8:,}", f"{meta['n_splits']} splits × 8 models", C_VIOLET)

    section("✨ Headline findings")
    rf_full = mean_of("Full Model", "Random Forest", "MCC")
    rf_two = mean_of("Two-Feature Model", "Random Forest", "MCC")
    paper_rf = ref[(ref["Source"] == "Paper") & (ref["Model"] == "Random Forest") & (ref["Metric"] == "MCC")]
    p_full = paper_rf[paper_rf["Feature Set"] == "Full Model"]["Value"]
    p_two = paper_rf[paper_rf["Feature Set"] == "Two-Feature Model"]["Value"]

    best = summary[summary["Metric"] == "MCC"].sort_values("Mean", ascending=False).iloc[0]
    top2 = (art["perm"].query("`Feature Set` == 'Full Model' and Model == 'Random Forest'")
            .sort_values("Importance", ascending=False)["Feature"].head(2).tolist())
    consistent = set(top2) == set(core.TWO_FEATURES)

    f = st.columns(4)
    card(f[0], "⚖️", "Two features vs eleven",
         f"Random Forest MCC <span class='big'>{rf_two:+.3f}</span> with two features vs "
         f"<span class='big'>{rf_full:+.3f}</span> with all eleven."
         + (f"<br>Paper: {p_two.iloc[0]:+.3f} vs {p_full.iloc[0]:+.3f}" if len(p_full) and len(p_two) else ""),
         C_DECEASED)
    card(f[1], "🏆", "Best model (MCC)",
         f"<span class='big'>{best['Model']}</span><br>{best['Feature Set']} · "
         f"{best['Mean']:+.3f} ± {best['Std']:.3f}", C_GOLD)
    card(f[2], "🧬", "Top predictors",
         f"<span class='big'>{L(top2[0])}</span> &amp; <span class='big'>{L(top2[1])}</span><br>"
         + ("✅ consistent with the paper" if consistent else "⚠️ differs from the paper"), C_TEAL)
    card(f[3], "📝", "Paper reporting issue",
         "In the two-feature table the F1 and accuracy columns appear <b>swapped</b>. Recomputed accuracy ≈ 0.754; "
         "corrected values are used here.", C_VIOLET)

    section("🔎 The two key features")
    col1, col2 = st.columns([3, 2])
    with col1, boxed():
        fig = px.scatter(df, x="serum_creatinine", y="ejection_fraction", color="Outcome",
                         color_discrete_map=OUTCOME_COLORS, opacity=.8,
                         hover_data={"age": True, "sex": True, "time": True},
                         labels={"serum_creatinine": L("serum_creatinine", True),
                                 "ejection_fraction": L("ejection_fraction", True)},
                         title="Serum creatinine vs ejection fraction")
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color=SURFACE)))
        show(fig)
    with col2, boxed():
        counts = df["Outcome"].value_counts().reindex(["Survived", "Deceased"])
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.6,
                               marker=dict(colors=[C_SURVIVED, C_DECEASED], line=dict(color=SURFACE, width=3)),
                               textinfo="label+percent"))
        fig.update_layout(title="Outcome distribution", showlegend=False,
                          annotations=[dict(text=f"<b>{deaths / n:.0%}</b><br><span style='font-size:12px'>mortality</span>",
                                            x=.5, y=.5, showarrow=False, font=dict(size=26, color="#f4f7fc"))])
        fig.update_traces(textfont=dict(size=14, color="#ffffff"))
        show(fig)

    section("🧭 Explore")
    a, b, c, d = st.columns(4)
    card(a, "📊", "Data explorer", "Descriptive statistics, distributions and correlations by outcome.", C_SURVIVED)
    card(b, "⚖️", "Model comparison", "Paper vs authors' code vs our code, metric by metric.", C_GOLD)
    card(c, "🧬", "Feature importance", "Which clinical variables actually drive the predictions?", C_TEAL)
    card(d, "🩺", "Prediction tool", "Enter a patient and compare both models live.", C_DECEASED)


# ==========================================================================
# 2. DATA EXPLORER
# ==========================================================================
def descriptive_table() -> pd.DataFrame:
    stats = art["stats"].set_index("Feature")
    rows = []
    s, d = df[df[core.TARGET] == 0], df[df[core.TARGET] == 1]
    for f in core.FULL_FEATURES + ["time"]:
        if f in core.BINARY_FEATURES:
            fmt = lambda x: f"{x.mean():.1%} yes"  # noqa: E731
            overall, surv, dec = fmt(df[f]), fmt(s[f]), fmt(d[f])
        else:
            fmt = lambda x: f"{x.median():,.1f} [{x.quantile(.25):,.1f}–{x.quantile(.75):,.1f}]"  # noqa: E731
            overall, surv, dec = fmt(df[f]), fmt(s[f]), fmt(d[f])
        p = stats.loc[f, "P-value"] if f in stats.index else np.nan
        test = stats.loc[f, "Test"] if f in stats.index else "—"
        rows.append({"Feature": L(f, True), "All patients": overall, f"Survived (n={len(s)})": surv,
                     f"Deceased (n={len(d)})": dec, "Test": test, "p-value": p})
    return pd.DataFrame(rows)


def page_data():
    page_header("📊 Dataset", "Data explorer",
                "UCI Heart Failure Clinical Records — 299 patients followed after heart failure. "
                "Compare survivors and non-survivors feature by feature.")

    t1, t2, t3, t4, t5 = st.tabs(["Summary statistics", "Distributions", "Binary features",
                                  "Relationships", "Raw data"])

    with t1:
        st.markdown("Numeric features: **median [IQR]**. Binary features: **% yes**. "
                    "Tests: Mann-Whitney U (numeric) and chi-square (binary), survivors vs deceased.")
        tab = descriptive_table()
        n_tests = int(tab["p-value"].notna().sum())
        tab["Bonferroni p"] = (tab["p-value"] * n_tests).clip(upper=1.0)
        tab["Significant"] = np.where(tab["Bonferroni p"] < 0.05, "<span class='sig'>✓ significant</span>", "")
        html_table(tab, fmt={"p-value": "{:.2e}", "Bonferroni p": "{:.2e}", "Significant": lambda v: v},
                   style={"Bonferroni p": lambda v: "color:#4ade80;font-weight:700" if v < 0.05 else ""})
        st.caption(f"Significance is judged on the Bonferroni-adjusted p-value (raw p × {n_tests} tests) at α = 0.05, "
                   "which controls the chance of any false positive across all features. The same four features "
                   "(serum creatinine, ejection fraction, age, serum sodium) are significant with or without the "
                   "correction — the next smallest raw p-value is about 0.21.")
        with st.expander("Full describe() table"):
            desc = df[core.FULL_FEATURES + ["time", core.TARGET]].describe().T
            desc.index = [L(i) if i != core.TARGET else "Death event" for i in desc.index]
            html_table(desc.rename_axis("Feature"), index=True, fmt={"count": "{:.0f}"})

    with t2:
        c1, c2, c3 = st.columns([2, 2, 1])
        num = [f for f in core.NUMERIC_FEATURES]
        feat = c1.selectbox("Feature", num, format_func=lambda f: L(f, True),
                            index=num.index("serum_creatinine"))
        kind = c2.radio("Chart", ["Histogram", "Box", "Violin", "ECDF"], horizontal=True)
        log = c3.toggle("Log scale", value=feat in ("creatinine_phosphokinase", "serum_creatinine"))
        lab = {feat: L(feat, True)}
        if kind == "Histogram":
            fig = px.histogram(df, x=feat, color="Outcome", barmode="overlay", opacity=.65, nbins=35,
                               color_discrete_map=OUTCOME_COLORS, labels=lab, marginal="rug", log_x=log)
        elif kind == "Box":
            fig = px.box(df, x="Outcome", y=feat, color="Outcome", points="all",
                         color_discrete_map=OUTCOME_COLORS, labels=lab, log_y=log)
        elif kind == "Violin":
            fig = px.violin(df, x="Outcome", y=feat, color="Outcome", box=True, points="all",
                            color_discrete_map=OUTCOME_COLORS, labels=lab, log_y=log)
        else:
            fig = px.ecdf(df, x=feat, color="Outcome", color_discrete_map=OUTCOME_COLORS,
                          labels=lab, log_x=log)
        fig.update_layout(title=f"{L(feat)} by outcome")
        show(fig)

        s = df.groupby("Outcome")[feat].agg(["mean", "median", "std", "min", "max"]).round(2)
        html_table(s.rename_axis("Outcome"), index=True, fmt={c: "{:,.2f}" for c in s.columns})

    with t3:
        rows = []
        for f in core.BINARY_FEATURES:
            for v in (0, 1):
                sub = df[df[f] == v]
                name = ("Female", "Male")[v] if f == "sex" else ("No", "Yes")[v]
                rows.append({"Feature": L(f), "Group": name, "Death rate": sub[core.TARGET].mean(),
                             "n": len(sub)})
        br = pd.DataFrame(rows)
        fig = px.bar(br, x="Feature", y="Death rate", color="Group", barmode="group", text="n",
                     color_discrete_map={"No": C_NEUTRAL, "Yes": C_SURVIVED, "Female": C_VIOLET, "Male": C_TEAL},
                     title="Death rate by binary feature (bar label = number of patients)")
        fig.update_traces(texttemplate="n=%{text}", textposition="outside")
        fig.add_hline(y=df[core.TARGET].mean(), line_dash="dot", line_color=REF_LINE,
                      annotation_text=f"Overall {df[core.TARGET].mean():.1%}")
        fig.update_yaxes(tickformat=".0%")
        show(fig)
        st.caption("None of the binary features differ significantly between groups at α = 0.05 "
                   "(see Summary statistics tab).")

    with t4:
        c1, c2, c3 = st.columns(3)
        feats = core.NUMERIC_FEATURES
        x = c1.selectbox("X axis", feats, index=feats.index("serum_creatinine"),
                         format_func=lambda f: L(f, True), key="rel_x")
        y = c2.selectbox("Y axis", feats, index=feats.index("ejection_fraction"),
                         format_func=lambda f: L(f, True), key="rel_y")
        size = c3.selectbox("Bubble size", ["None"] + feats, format_func=lambda f: f if f == "None" else L(f))
        fig = px.scatter(df, x=x, y=y, color="Outcome", color_discrete_map=OUTCOME_COLORS,
                         size=None if size == "None" else size, opacity=.75,
                         labels={x: L(x, True), y: L(y, True)}, marginal_x="box", marginal_y="box")
        show(fig)

        st.markdown("**Spearman correlation matrix** (all features + outcome)")
        cols = core.FULL_FEATURES + ["time", core.TARGET]
        corr = df[cols].corr(method="spearman")
        names = [L(c) if c != core.TARGET else "Death event" for c in cols]
        fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING,
                                   text=corr.round(2).values, texttemplate="%{text}",
                                   hovertemplate="%{y} × %{x}<br>ρ = %{z:.3f}<extra></extra>"))
        fig.update_layout(height=600)
        show(fig)

    with t5:
        st.markdown("Filter the cohort; the table and download update live.")
        c1, c2, c3 = st.columns(3)
        age = c1.slider("Age", int(df.age.min()), int(df.age.max()), (int(df.age.min()), int(df.age.max())))
        ef = c2.slider("Ejection fraction (%)", int(df.ejection_fraction.min()),
                       int(df.ejection_fraction.max()),
                       (int(df.ejection_fraction.min()), int(df.ejection_fraction.max())))
        outcome = c3.multiselect("Outcome", ["Survived", "Deceased"], ["Survived", "Deceased"])
        sub = df[df.age.between(*age) & df.ejection_fraction.between(*ef) & df.Outcome.isin(outcome)]
        st.caption(f"{len(sub)} of {len(df)} patients · death rate {sub[core.TARGET].mean():.1%}"
                   if len(sub) else "No patients match.")
        raw = sub.drop(columns=[core.TARGET]).copy()
        raw.insert(0, "Patient", raw.index)
        out = raw.pop("Outcome")
        raw.insert(1, "Outcome", out)
        yn = {0: "No", 1: "Yes"}
        for b in ["anaemia", "diabetes", "high_blood_pressure", "smoking"]:
            raw[b] = raw[b].map(yn)
        raw["sex"] = raw["sex"].map({0: "Female", 1: "Male"})
        raw = raw.rename(columns={c: L(c, True) for c in raw.columns if c in core.FEATURE_INFO})

        def outcome_badge(v):
            c = C_DECEASED if v == "Deceased" else C_SURVIVED
            return (f"<span class='sig' style='color:{c};border-color:{c}66;background:{c}1f'>"
                    f"● {v}</span>")

        html_table(raw, max_height=520,
                   fmt={"Outcome": outcome_badge, "Patient": "#{:d}", L("age", True): "{:.0f}",
                        L("platelets", True): "{:,.0f}", L("serum_creatinine", True): "{:.1f}"})
        st.download_button("⬇️ Download filtered CSV", sub.drop(columns="Outcome").to_csv(index=False),
                           "heart_failure_filtered.csv", "text/csv")


# ==========================================================================
# 3. MODEL COMPARISON
# ==========================================================================
def comparison_frame(feature_set: str, include_unmatched: bool) -> pd.DataFrame:
    ours = summary[summary["Feature Set"] == feature_set].assign(Source="Our code")
    ours = ours.rename(columns={"Mean": "Value"})[["Source", "Model", "Metric", "Value", "Std"]]
    r = ref[ref["Feature Set"] == feature_set].copy()
    r["Model"] = r["Model"].fillna("").astype(str)
    if include_unmatched:
        r.loc[r["Model"] == "", "Model"] = r["Paper name"] + " (paper only)"
    else:
        r = r[r["Model"] != ""]
    r["Std"] = np.nan
    return pd.concat([r[["Source", "Model", "Metric", "Value", "Std"]], ours], ignore_index=True)


def page_compare():
    page_header("⚖️ Reproducibility", "Model comparison",
                "Published paper · authors' original code · our Python reproduction. Our numbers are means over "
                "repeated stratified 70/30 splits (threshold 0.5).")

    has_authors = (ref["Source"] == "Authors' protocol").any()
    if has_authors:
        st.caption("Authors' protocol = the evaluation code from the authors' GitHub repository "
                   "(davidechicco/cardiovascular_heart_disease), re-run in Python on their data file: "
                   "80/20 splits, their models and their metric code, 100 runs.")
    else:
        st.info("**Authors' code results not added yet.** Fill in `data/authors_code_results.csv` with the "
                "numbers you obtained from the authors' repository and restart the app — they will appear "
                "here automatically as a third bar.", icon="📝")

    c1, c2, c3 = st.columns([2, 2, 2])
    fs = c1.radio("Feature set", list(core.FEATURE_SETS), horizontal=True)
    metric = c2.selectbox("Metric", core.METRICS)
    unmatched = c3.toggle("Show paper-only methods", value=False,
                          help="Methods from the paper we did not implement (e.g. gradient boosting, SVM)")

    t1, t2, t3, t4 = st.tabs(["Paper vs authors' code vs ours", "Difference table",
                              "Variability across splits", "Full vs two-feature"])

    with t1:
        comp = comparison_frame(fs, unmatched)
        sub = comp[comp["Metric"] == metric].assign(Label=lambda x: x["Value"].round(3))
        order = sub[sub["Source"] == "Paper"].sort_values("Value", ascending=False)["Model"].tolist()
        order += [m for m in sub["Model"].unique() if m not in order]
        fig = px.bar(sub, x="Model", y="Value", color="Source", barmode="group", error_y="Std",
                     color_discrete_map=SOURCE_COLORS, category_orders={"Model": order,
                     "Source": ["Paper", "Authors' protocol", "Our code"]},
                     text="Label", title=f"{metric} · {fs}")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_title=metric, xaxis_title="", height=480)
        show(fig)
        st.caption("Error bars on our results = ±1 SD across splits. Paper's “Linear regression” is "
                   "compared with our Logistic Regression.")

        st.markdown("**All metrics at once (our code)**")
        heat = summary[summary["Feature Set"] == fs].pivot(index="Model", columns="Metric", values="Mean")[core.METRICS]
        fig = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index, colorscale=SEQUENTIAL,
                                   text=heat.round(3).values, texttemplate="%{text}",
                                   hovertemplate="%{y}<br>%{x}: %{z:.3f}<extra></extra>"))
        fig.update_layout(height=300)
        show(fig)

    with t2:
        piv = comparison_frame(fs, False)
        piv = piv[piv["Model"].isin(core.MODEL_NAMES)]
        wide = piv.pivot_table(index=["Model", "Metric"], columns="Source", values="Value").reset_index()
        for src in ["Paper", "Authors' protocol", "Our code"]:
            if src not in wide:
                wide[src] = np.nan
        wide["Ours − Paper"] = wide["Our code"] - wide["Paper"]
        wide["Ours − Authors'"] = wide["Our code"] - wide["Authors' protocol"]
        wide["Metric"] = pd.Categorical(wide["Metric"], core.METRICS, ordered=True)
        wide = wide.sort_values(["Model", "Metric"])
        tol = st.slider("Highlight differences larger than", 0.0, 0.15, 0.05, 0.01)

        def colour(v):
            if pd.isna(v):
                return ""
            return "color:#ff9b6b;font-weight:600" if abs(v) > tol else "color:#4ade80"

        cols = ["Model", "Metric", "Paper", "Authors' protocol", "Our code", "Ours − Paper", "Ours − Authors'"]
        html_table(wide[cols].astype({"Metric": str}), max_height=560,
                   fmt={"Ours − Paper": "{:+.3f}", "Ours − Authors'": "{:+.3f}"},
                   style={"Ours − Paper": colour, "Ours − Authors'": colour})
        st.download_button("⬇️ Download comparison CSV", wide.to_csv(index=False),
                           f"comparison_{fs.replace(' ', '_')}.csv", "text/csv")

    with t3:
        sr = art["split_results"]
        sr = sr[sr["Feature Set"] == fs]
        fig = px.box(sr, x="Model", y=metric, color="Model", points="outliers",
                     color_discrete_sequence=MODEL_COLORS,
                     title=f"Distribution of {metric} across {art['meta']['n_splits']} splits · {fs}")
        p = ref[(ref.Source == "Paper") & (ref["Feature Set"] == fs) & (ref.Metric == metric)
                & (ref.Model == "Random Forest")]
        if len(p):
            fig.add_hline(y=p["Value"].iloc[0], line_dash="dash", line_color=REF_LINE,
                          annotation_text=f"Paper RF: {p['Value'].iloc[0]:.3f}")
        fig.update_layout(showlegend=False, height=460)
        show(fig)
        st.caption("A single 70/30 split of 299 patients is noisy — this is why both the paper and our "
                   "code average over many random splits.")

    with t4:
        sr = art["split_results"]
        a = sr[sr["Feature Set"] == "Full Model"].set_index(["Model", "Split"])[core.METRICS]
        b = sr[sr["Feature Set"] == "Two-Feature Model"].set_index(["Model", "Split"])[core.METRICS]
        diff = (b - a).reset_index().melt(id_vars=["Model", "Split"], var_name="Metric", value_name="Δ")
        agg = diff.groupby(["Model", "Metric"])["Δ"].agg(
            mean="mean", lo=lambda x: x.quantile(.025), hi=lambda x: x.quantile(.975),
            win=lambda x: (x > 0).mean()).reset_index()
        sel = agg[agg["Metric"] == metric]
        fig = go.Figure()
        fig.add_vline(x=0, line_color=REF_LINE, line_dash="dot")
        fig.add_trace(go.Scatter(
            x=sel["mean"], y=sel["Model"], mode="markers",
            marker=dict(size=13, color=np.where(sel["mean"] > 0, C_TWO, C_FULL),
                        line=dict(width=2, color=SURFACE)),
            error_x=dict(type="data", symmetric=False, array=(sel["hi"] - sel["mean"]).values,
                         arrayminus=(sel["mean"] - sel["lo"]).values, color="rgba(255,255,255,.35)"),
            customdata=np.c_[sel["lo"], sel["hi"], sel["win"]],
            hovertemplate="%{y}<br>mean Δ = %{x:+.3f}<br>95% range [%{customdata[0]:+.3f}, "
                          "%{customdata[1]:+.3f}]<br>two-feature better in %{customdata[2]:.0%} of splits"
                          "<extra></extra>"))
        fig.update_layout(title=f"Two-feature minus full model · {metric} (paired, same splits)",
                          xaxis_title=f"Δ {metric}  (→ two-feature better)", height=360, showlegend=False)
        show(fig)
        st.caption("Each split trains both feature sets on the same patients, so differences are paired. "
                   "Bars show the 2.5–97.5 percentile range of the difference across splits (splits overlap, "
                   "so treat this as descriptive rather than a formal confidence interval).")

        both = summary[summary["Metric"] == metric].assign(Label=lambda x: x["Mean"].round(3))
        fig = px.bar(both, x="Model", y="Mean", color="Feature Set", barmode="group", error_y="Std",
                     color_discrete_map=FS_COLORS, text="Label",
                     title=f"{metric}: full vs two-feature model (our code)")
        fig.update_traces(textposition="outside", cliponaxis=False)
        show(fig)


# ==========================================================================
# 4. FEATURE IMPORTANCE
# ==========================================================================
def page_importance():
    page_header("🧬 Interpretability", "Feature importance",
                "Which clinical variables carry the predictive signal? Permutation importance, Gini, "
                "coefficients and classical tests — compared.")

    perm, spec, stats = art["perm"], art["spec"], art["stats"]
    t1, t2, t3, t4 = st.tabs(["Permutation importance", "Model-specific importance",
                              "Rank agreement", "Statistical tests"])

    with t1:
        c1, c2 = st.columns(2)
        model = c1.selectbox("Model", core.MODEL_NAMES, key="imp_model")
        fs = c2.radio("Feature set", list(core.FEATURE_SETS), horizontal=True, key="imp_fs")
        sub = perm[(perm["Model"] == model) & (perm["Feature Set"] == fs)].sort_values("Importance")
        sub = sub.assign(Label=sub["Feature"].map(L),
                         Highlight=np.where(sub["Feature"].isin(core.TWO_FEATURES),
                                            "Paper's two features", "Other features"))
        fig = px.bar(sub, x="Importance", y="Label", orientation="h", error_x="Std", color="Highlight",
                     color_discrete_map={"Paper's two features": C_DECEASED, "Other features": C_NEUTRAL},
                     title=f"Permutation importance (drop in ROC AUC) · {model} · {fs}")
        fig.add_vline(x=0, line_color=REF_LINE)
        fig.update_layout(yaxis_title="", height=120 + 38 * len(sub))
        show(fig)
        st.caption(f"Each feature is shuffled {art['meta']['n_repeats']} times on a held-out 30% test set; "
                   "importance = average drop in ROC AUC. Negative values mean shuffling did not hurt "
                   "(the feature is noise for this model).")

        st.markdown("**All models side by side (full feature set)**")
        allm = perm[perm["Feature Set"] == "Full Model"].pivot(index="Feature", columns="Model", values="Importance")
        allm = allm.loc[allm.mean(axis=1).sort_values().index]
        lim = float(np.nanmax(np.abs(allm.values)))
        fig = go.Figure(go.Heatmap(z=allm.values, x=allm.columns, y=[L(f) for f in allm.index],
                                   colorscale=DIVERGING, zmin=-lim, zmax=lim,
                                   text=allm.round(3).values, texttemplate="%{text}",
                                   hovertemplate="%{y} · %{x}<br>ΔAUC = %{z:.3f}<extra></extra>"))
        fig.update_layout(height=460)
        show(fig)

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            g = spec[(spec["Method"] == "Gini (MDI)") & (spec["Feature Set"] == "Full Model")].sort_values("Importance")
            g = g.assign(Label=g["Feature"].map(L))
            fig = px.bar(g, x="Importance", y="Label", orientation="h",
                         title="Random Forest — Gini importance (mean decrease in impurity)")
            fig.update_traces(marker_color=C_FULL)
            fig.update_layout(yaxis_title="", height=460)
            show(fig)
            st.caption("Gini importance is biased towards continuous, high-cardinality features "
                       "(e.g. platelets, CPK) — compare it with permutation importance.")
        with c2:
            lr = spec[(spec["Method"] != "Gini (MDI)") & (spec["Feature Set"] == "Full Model")].sort_values("Signed")
            lr = lr.assign(Label=lr["Feature"].map(L),
                           Direction=np.where(lr["Signed"] > 0, "Raises risk", "Lowers risk"))
            fig = px.bar(lr, x="Signed", y="Label", orientation="h", color="Direction",
                         color_discrete_map={"Raises risk": C_DECEASED, "Lowers risk": C_SURVIVED},
                         title="Logistic Regression — standardised coefficients")
            fig.add_vline(x=0, line_color=REF_LINE)
            fig.update_layout(yaxis_title="", xaxis_title="Coefficient (per 1 SD)", height=460)
            show(fig)
            st.caption("Coefficients on standardised inputs: the change in log-odds of death for a "
                       "one-standard-deviation increase in the feature.")

    with t3:
        ranks = core.ranking_table(perm, spec, stats)
        show_cols = [c for c in ranks.columns if c not in ("Feature",)]
        disp = ranks.assign(Feature=ranks["Feature"].map(L))
        st.markdown("**Feature ranks by method** (1 = most important). Sorted by mean rank.")
        rank_cols = [c for c in show_cols if c != "Mean rank"]
        fig = go.Figure(go.Heatmap(z=disp[rank_cols].values, x=rank_cols, y=disp["Feature"],
                                   colorscale=SEQUENTIAL_R,
                                   text=disp[rank_cols].values, texttemplate="%{text}",
                                   hovertemplate="%{y}<br>%{x}: rank %{z}<extra></extra>", showscale=False))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=470)
        show(fig)

        agree = core.rank_agreement(ranks)
        fig = go.Figure(go.Heatmap(z=agree.values, x=agree.columns, y=agree.index, zmin=-1, zmax=1,
                                   colorscale=DIVERGING, text=agree.round(2).values, texttemplate="%{text}",
                                   hovertemplate="%{y}<br>vs %{x}<br>Spearman ρ = %{z:.2f}<extra></extra>"))
        fig.update_layout(title="Agreement between ranking methods (Spearman ρ)", height=520)
        show(fig)
        st.caption("Fixed vs. the notebook: the old ‘Gini_Rank’ column was built from the stacked "
                   "permutation table of all models (features appeared several times), so its Spearman "
                   "correlations were not meaningful. Here every method ranks the 11 features exactly once.")

    with t4:
        s = stats.assign(Feature=stats["Feature"].map(L), **{"−log10(p)": -np.log10(stats["P-value"])})
        fig = px.bar(s.sort_values("−log10(p)"), x="−log10(p)", y="Feature", orientation="h", color="Test",
                     color_discrete_sequence=[C_FULL, C_NEUTRAL],
                     title="Univariate association with death (survivors vs deceased)")
        fig.add_vline(x=-np.log10(0.05), line_dash="dash", line_color=C_DECEASED,
                      annotation_text="p = 0.05")
        fig.update_layout(yaxis_title="", height=460)
        show(fig)
        html_table(stats.assign(Feature=stats["Feature"].map(L))[["Rank", "Feature", "Test", "Statistic", "P-value"]],
                   bold_first=False, fmt={"P-value": "{:.2e}", "Statistic": "{:,.2f}", "Rank": "{:.0f}"},
                   style={"P-value": lambda v: "color:#4ade80;font-weight:700" if v < 0.05 else "",
                          "Feature": lambda v: "color:#f4f7fc;font-weight:600"})


# ==========================================================================
# 5. PREDICTION TOOL
# ==========================================================================
def _cast(feature, value):
    info = core.FEATURE_INFO[feature]
    if info["kind"] == "binary":
        return int(value)
    if feature in ("serum_creatinine", "platelets"):
        return float(round(value, 1))
    return int(round(value))


def _set_inputs(values: dict, note: str | None = None):
    for f in core.FULL_FEATURES:
        st.session_state[f"in_{f}"] = _cast(f, values[f])
    st.session_state["preset_note"] = note


def preset_typical(outcome: int):
    grp = df[df[core.TARGET] == outcome]
    vals = {f: (grp[f].mode().iloc[0] if f in core.BINARY_FEATURES else grp[f].median())
            for f in core.FULL_FEATURES}
    _set_inputs(vals, f"Median profile of patients who {'died' if outcome else 'survived'}.")


def preset_random():
    row = df.sample(1).iloc[0]
    _set_inputs(row.to_dict(), f"Real patient #{row.name} from the dataset — actual outcome: "
                               f"**{'deceased' if row[core.TARGET] == 1 else 'survived'}** "
                               f"(follow-up {int(row['time'])} days).")


def preset_default():
    _set_inputs({f: core.FEATURE_INFO[f]["default"] for f in core.FULL_FEATURES}, None)


def input_widget(feature, container):
    info = core.FEATURE_INFO[feature]
    key = f"in_{feature}"
    name = L(feature, True)
    if info["kind"] == "binary":
        opts = ["Female", "Male"] if feature == "sex" else ["No", "Yes"]
        container.radio(name, [0, 1], key=key, horizontal=True, format_func=lambda v: opts[v],
                        help=info["help"])
    elif feature in ("serum_creatinine", "platelets"):
        container.number_input(name, float(info["min"]), float(info["max"]), key=key,
                               step=float(info["step"]), help=info["help"],
                               format="%.1f" if feature == "serum_creatinine" else "%.0f")
    else:
        container.slider(name, int(info["min"]), int(info["max"]), key=key, step=int(info["step"]),
                         help=info["help"])


def risk_band(p: float) -> tuple[str, str]:
    if p < 0.25:
        return "Lower", GOOD
    if p < 0.5:
        return "Moderate", WARN
    return "Higher", CRIT


def risk_card(p: float, title: str, subtitle: str, color: str) -> str:
    band, bcol = risk_band(p)
    cls = "Deceased" if p >= .5 else "Survived"
    return (
        f'<div class="kpi" style="--accent:{color}; padding:1.3rem 1.4rem;'
        f'box-shadow: 0 0 0 1px {color}22, 0 18px 50px {color}26;">'
        f'<div class="risk-label">{title}</div>'
        f'<div class="small-muted">{subtitle}</div>'
        f'<div class="risk-num" style="color:{color}">{p:.0%}</div>'
        f'<div class="small-muted">predicted risk of death during follow-up</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{p * 100:.1f}%;'
        f'background:linear-gradient(90deg,{color}88,{color})"></div></div>'
        f'<span class="badge" style="color:{bcol}; border-color:{bcol}66; background:{bcol}14">● {band} risk</span>'
        f'&nbsp;<span class="badge" style="color:#c9d3e6; border-color:rgba(255,255,255,.15)">Class: {cls}</span>'
        f'</div>'
    )


@st.cache_data(show_spinner=False)
def risk_surface(model_name: str, sc_max: float, n_x: int = 90, n_y: int = 70):
    est = MODELS[("Two-Feature Model", model_name)]
    sc = np.linspace(0.4, sc_max, n_x)
    ef = np.linspace(10, 80, n_y)
    gx, gy = np.meshgrid(sc, ef)
    grid = pd.DataFrame({"serum_creatinine": gx.ravel(), "ejection_fraction": gy.ravel()})
    z = est.predict_proba(grid)[:, 1].reshape(gx.shape)
    return sc, ef, z


def page_predict():
    page_header("🩺 Live model", "Prediction tool",
                "Enter patient values — the full model (11 features) and the two-feature model "
                "(serum creatinine + ejection fraction) update instantly.")
    st.warning("Educational research demonstration only. These predictions are not clinically validated "
               "and must not be used to make medical decisions.", icon="⚠️")

    if "in_age" not in st.session_state:
        preset_default()

    # ---- presets & model choice -------------------------------------------
    p1, p2, p3, p4, p5 = st.columns([1, 1, 1, 1, 2])
    p1.button("Typical survivor", on_click=preset_typical, args=(0,), **STRETCH)
    p2.button("Typical non-survivor", on_click=preset_typical, args=(1,), **STRETCH)
    p3.button("🎲 Random real patient", on_click=preset_random, **STRETCH)
    p4.button("Reset", on_click=preset_default, **STRETCH)
    algo = p5.selectbox("Algorithm", core.MODEL_NAMES, index=0,
                        help="The paper's best model was Random Forest; the others are for comparison.")
    if st.session_state.get("preset_note"):
        st.info(st.session_state["preset_note"], icon="ℹ️")

    # ---- inputs --------------------------------------------------------------
    left, right = st.columns([1, 1.35], gap="large")
    with left, boxed():
        st.markdown('<div class="section" style="margin-top:.2rem">🧑‍⚕️ Patient</div>', unsafe_allow_html=True)
        st.markdown('<span class="pill">🔶 used by both models</span>'
                    '<span class="pill">full model only</span>', unsafe_allow_html=True)
        st.markdown("**🔶 Key features**")
        for f in core.TWO_FEATURES:
            input_widget(f, st)
        st.markdown("**Other clinical features**")
        c1, c2 = st.columns(2)
        for f in ["age", "serum_sodium", "creatinine_phosphokinase", "platelets"]:
            input_widget(f, c1 if f in ("age", "serum_sodium") else c2)
        b1, b2, b3 = st.columns(3)
        for i, f in enumerate(["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]):
            input_widget(f, (b1, b2, b3)[i % 3])

    patient = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in core.FULL_FEATURES}])
    full_est = MODELS[("Full Model", algo)]
    two_est = MODELS[("Two-Feature Model", algo)]
    p_full = float(full_est.predict_proba(patient[core.FULL_FEATURES])[0, 1])
    p_two = float(two_est.predict_proba(patient[core.TWO_FEATURES])[0, 1])

    # ---- results -------------------------------------------------------------
    with right:
        section("📈 Prediction")
        g1, g2 = st.columns(2)
        g1.markdown(risk_card(p_full, "Full model", f"{algo} · 11 clinical features", C_FULL),
                    unsafe_allow_html=True)
        g2.markdown(risk_card(p_two, "Two-feature model", f"{algo} · creatinine + ejection fraction", C_TWO),
                    unsafe_allow_html=True)
        st.write("")

        d = p_two - p_full
        agree = (p_full >= .5) == (p_two >= .5)
        m1, m2, m3 = st.columns(3)
        m1.metric("Difference (two − full)", f"{d * 100:+.1f} pts")
        m2.metric("Models agree on class?", "Yes ✅" if agree else "No ⚠️")
        oof = art["oof"]
        col_full = f"Full Model|{algo}"
        pct = (oof[col_full] < p_full).mean() if col_full in oof else np.nan
        m3.metric("Full-model risk percentile", f"{pct:.0%}" if pct == pct else "—",
                  help="Share of the 299 cohort patients with a lower (out-of-fold) predicted risk.")

        # consensus across all algorithms
        rows = []
        for fs, cols in core.FEATURE_SETS.items():
            for m in core.MODEL_NAMES:
                rows.append({"Algorithm": m, "Feature Set": fs,
                             "Risk": float(MODELS[(fs, m)].predict_proba(patient[cols])[0, 1])})
        cons = pd.DataFrame(rows)
        cons["Label"] = cons["Risk"].map(lambda v: f"{v:.0%}")
        fig = px.bar(cons, x="Risk", y="Algorithm", color="Feature Set", barmode="group", orientation="h",
                     color_discrete_map=FS_COLORS, text="Label",
                     title="Same patient, every algorithm")
        fig.add_vline(x=.5, line_dash="dot", line_color=REF_LINE)
        fig.update_xaxes(range=[0, 1.08], tickformat=".0%")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(height=320, yaxis_title="")
        with boxed():
            show(fig)

    section("🗺️ Explore this patient")
    v1, v2 = st.columns(2, gap="large")

    # ---- two-feature risk map -----------------------------------------------
    with v1, boxed():
        st.markdown("**Two-feature risk map**")
        sc_now = float(st.session_state["in_serum_creatinine"])
        sc_max = float(max(5.0, np.ceil(sc_now + 0.5)))
        show_pts = st.toggle("Show cohort patients", value=True)
        sc, ef, z = risk_surface(algo, sc_max)
        fig = go.Figure(go.Heatmap(x=sc, y=ef, z=z, colorscale=SEQUENTIAL, zmin=0, zmax=1, opacity=.9,
                                   colorbar=dict(title="Risk", tickformat=".0%"),
                                   hovertemplate="SC %{x:.2f} mg/dL<br>EF %{y:.0f}%<br>risk %{z:.0%}<extra></extra>"))
        fig.add_trace(go.Contour(x=sc, y=ef, z=z, contours=dict(start=.5, end=.5, coloring="lines"),
                                 line=dict(color="rgba(255,255,255,.85)", width=2, dash="dash"), showscale=False,
                                 hoverinfo="skip", name="50% boundary"))
        if show_pts:
            for outcome, color in OUTCOME_COLORS.items():
                pts = df[(df.Outcome == outcome) & (df.serum_creatinine <= sc_max)]
                fig.add_trace(go.Scatter(x=pts.serum_creatinine, y=pts.ejection_fraction, mode="markers",
                                         name=outcome, marker=dict(size=7, color=color,
                                                                   line=dict(width=1, color=SURFACE)),
                                         hovertemplate=f"{outcome}<br>SC %{{x}}<br>EF %{{y}}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=[sc_now], y=[st.session_state["in_ejection_fraction"]], mode="markers",
                                 name="This patient",
                                 marker=dict(symbol="star", size=24, color="#ffffff", line=dict(width=2, color=SURFACE))))
        fig.update_layout(xaxis_title=L("serum_creatinine", True), yaxis_title=L("ejection_fraction", True),
                          height=480, legend=dict(orientation="h", y=-0.18))
        show(fig)
        hidden = int((df.serum_creatinine > sc_max).sum())
        st.caption(f"Colour = {algo} two-feature model's predicted risk; dashed line = 50% decision boundary."
                   + (f" {hidden} patients with SC > {sc_max:g} not shown." if hidden and show_pts else ""))

    # ---- what-if analysis ----------------------------------------------------
    with v2, boxed():
        st.markdown("**What-if analysis**")
        num = [f for f in core.FULL_FEATURES if f not in core.BINARY_FEATURES]
        wf = st.selectbox("Vary one feature, keep the rest fixed", num, index=num.index("serum_creatinine"),
                          format_func=lambda f: L(f, True))
        lo, hi = df[wf].quantile(.01), df[wf].quantile(.99)
        cur = float(patient[wf].iloc[0])
        grid = np.linspace(min(lo, cur), max(hi, cur), 80)
        rep = pd.concat([patient] * len(grid), ignore_index=True)
        rep[wf] = grid
        curves = [pd.DataFrame({"x": grid, "Risk": full_est.predict_proba(rep[core.FULL_FEATURES])[:, 1],
                                "Model": "Full model"})]
        if wf in core.TWO_FEATURES:
            curves.append(pd.DataFrame({"x": grid, "Risk": two_est.predict_proba(rep[core.TWO_FEATURES])[:, 1],
                                        "Model": "Two-feature model"}))
        cdf = pd.concat(curves)
        fig = px.line(cdf, x="x", y="Risk", color="Model",
                      color_discrete_map={"Full model": C_FULL, "Two-feature model": C_TWO})
        fig.update_traces(line=dict(width=2.5))
        fig.add_vline(x=cur, line_dash="dot", line_color="rgba(255,255,255,.6)", annotation_text="current value")
        fig.add_hline(y=.5, line_dash="dot", line_color=REF_LINE)
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        fig.update_layout(xaxis_title=L(wf, True), height=430, legend=dict(orientation="h", y=-0.2),
                          title=f"{algo}: risk as {L(wf).lower()} changes")
        show(fig)
        if wf not in core.TWO_FEATURES:
            st.caption("The two-feature model ignores this variable, so only the full model's curve changes.")
        else:
            st.caption("Random-forest curves are step-shaped because trees split on thresholds.")

    with st.expander("Patient record sent to the models"):
        rec = patient.T.reset_index()
        rec.columns = ["Feature", "Value"]
        rec["Feature"] = rec["Feature"].map(lambda f: L(f, True))
        html_table(rec, fmt={"Value": lambda v: f"{v:,.1f}" if isinstance(v, float) else f"{v:,}"})


# ==========================================================================
# Router
# ==========================================================================
{
    "overview": page_overview,
    "data": page_data,
    "compare": page_compare,
    "importance": page_importance,
    "predict": page_predict,
}[page]()

st.markdown(
    "<div class='small-muted' style='margin-top:2rem'>Data: UCI Heart Failure Clinical Records (Chicco & Jurman, "
    "2020) · Built with Streamlit, scikit-learn and Plotly · For teaching and research only.</div>",
    unsafe_allow_html=True,
)
