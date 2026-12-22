"""Styling and small display helpers."""
import inspect

import altair as alt
import streamlit as st

from . import config

CSS = """
<style>
html, body, [class*="css"], .stApp {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1100px; }
h1 { font-size: 1.6rem !important; font-weight: 600 !important; letter-spacing: -0.01em; margin-bottom: 0.15rem; }
.page-sub { color: #6B7380; font-size: 0.95rem; margin: 0 0 1.6rem 0; }
.section-label { font-size: 1.02rem; font-weight: 600; color: #1B1F24; margin: 2.1rem 0 0.6rem 0; }
[data-testid="stMetric"] { background: transparent; border: none; border-top: 1px solid #DDE1E6; padding: 0.7rem 0 0 0; }
[data-testid="stMetricLabel"] p { color: #6B7380; font-size: 0.8rem; font-weight: 400; }
[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 600; }
section[data-testid="stSidebar"] { background: #F6F7F8; border-right: 1px solid #E4E7EB; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
.brand { font-size: 1.02rem; font-weight: 600; color: #1B1F24; }
.brand-sub { font-size: 0.78rem; color: #6B7380; margin-top: 0.1rem; }
.side-note { font-size: 0.74rem; color: #8A919C; margin-top: 2rem; }
.stButton > button, .stDownloadButton > button { border-radius: 4px; font-weight: 500; }
[data-testid="stDataFrame"] { border: 1px solid #E4E7EB; border-radius: 4px; }
.pill { display: inline-block; padding: 0.15rem 0.65rem; border-radius: 3px; font-weight: 600; font-size: 0.85rem; }
.pill.high { background: #F6E3E0; color: #8E2F24; }
.pill.moderate { background: #F7EBD3; color: #7A5410; }
.pill.low { background: #E1EEE5; color: #2F5A3C; }
.note { color: #6B7380; font-size: 0.9rem; margin: 0.4rem 0 1rem 0; }
.note.warn { border-left: 2px solid #C58B2B; padding-left: 0.7rem; color: #4A525C; }
.source { border-top: 1px solid #E4E7EB; padding: 0.6rem 0; font-size: 0.88rem; }
.source .meta { color: #6B7380; font-size: 0.78rem; margin-bottom: 0.2rem; }
#MainMenu, footer, .stDeployButton { visibility: hidden; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f"# {title}")
    st.markdown(f"<p class='page-sub'>{subtitle}</p>", unsafe_allow_html=True)


def section(label):
    st.markdown(f"<div class='section-label'>{label}</div>", unsafe_allow_html=True)


def note(text, warn=False):
    cls = "note warn" if warn else "note"
    st.markdown(f"<div class='{cls}'>{text}</div>", unsafe_allow_html=True)


def pill(tier):
    label = {"High": "High risk", "Moderate": "Moderate risk", "Low": "Low risk"}[tier]
    return f"<span class='pill {tier.lower()}'>{label}</span>"


def stretch(fn):
    """Keyword arguments that make a Streamlit element fill its container,
    whichever Streamlit version is installed."""
    params = inspect.signature(fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def show_chart(chart, height=270):
    chart = (chart.properties(height=height)
             .configure_view(strokeWidth=0)
             .configure_axis(labelLimit=260, labelFontSize=11, titleFontSize=11, titleFontWeight="normal",
                             titleColor="#5B636E", labelColor="#1B1F24", gridColor="#ECEEF1",
                             domainColor="#C9CED6", tickColor="#C9CED6")
             .configure_legend(labelFontSize=11, titleFontSize=11, titleFontWeight="normal",
                               titleColor="#5B636E", orient="top", direction="horizontal"))
    st.altair_chart(chart, **stretch(st.altair_chart))


TIER_SCALE = alt.Scale(domain=config.TIER_ORDER, range=[config.TIER_COLORS[t] for t in config.TIER_ORDER])
