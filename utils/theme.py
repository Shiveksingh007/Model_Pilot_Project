"""
Centralised theme tokens + CSS injection for ModelPilot.
"""
import streamlit as st
import matplotlib.pyplot as plt

DARK = dict(
    BG="#0b0e14", SURFACE="#131720", BORDER="#1e2535",
    TEXT="#e2e8f0", MUTED="#94a3b8",
    A1="#00f5c4", A2="#7b61ff", A3="#ff6b6b",
    PLOT_BG="#131720", PLOT_FG="#0b0e14",
)
LIGHT = dict(
    BG="#f1f5f9", SURFACE="#ffffff", BORDER="#e2e8f0",
    TEXT="#0f172a", MUTED="#475569",
    A1="#0369a1", A2="#6d28d9", A3="#dc2626",
    PLOT_BG="#ffffff", PLOT_FG="#f1f5f9",
)

CHART_PAL = ["#00f5c4","#7b61ff","#ff6b6b","#fbbf24","#38bdf8","#a3e635","#fb923c","#e879f9"]


def get_tokens() -> dict:
    is_dark = st.session_state.get("theme", "dark") == "dark"
    return DARK if is_dark else LIGHT


def set_mpl_theme(t: dict):
    plt.rcParams.update({
        "axes.facecolor":    t["PLOT_BG"],
        "figure.facecolor":  t["PLOT_FG"],
        "axes.edgecolor":    t["BORDER"],
        "grid.color":        t["BORDER"],
        "grid.alpha":        0.45,
        "text.color":        t["TEXT"],
        "axes.labelcolor":   t["TEXT"],
        "xtick.color":       t["MUTED"],
        "ytick.color":       t["MUTED"],
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


def apply_theme():
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"
    t = get_tokens()
    set_mpl_theme(t)
    is_dark = st.session_state.get("theme", "dark") == "dark"

    # Build explicit overrides so Streamlit's own dark/light doesn't fight us
    input_bg   = t["SURFACE"]
    input_text = t["TEXT"]
    input_bdr  = t["BORDER"]

    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800;900&display=swap');

/* ── Root variables ── */
:root {{
  --bg:{t['BG']};--surface:{t['SURFACE']};--border:{t['BORDER']};
  --text:{t['TEXT']};--muted:{t['MUTED']};
  --a1:{t['A1']};--a2:{t['A2']};--a3:{t['A3']};
}}

/* ── Base: force background + text EVERYWHERE ── */
html, body, .stApp, [class*="css"],
[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"],
[data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"],
section.main > div {{
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Space Mono', monospace !important;
}}

/* ── Markdown text / paragraphs ── */
p, span, div, label, h1, h2, h3, h4, h5, h6, li, td, th {{
  color: var(--text) !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
  background-color: var(--surface) !important;
  border-right: 1px solid var(--border) !important;
}}
[data-testid="stSidebar"] * {{
  color: var(--text) !important;
}}

/* ── Metrics ── */
[data-testid="metric-container"] {{
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 16px !important;
}}
[data-testid="metric-container"] label {{
  color: var(--muted) !important;
  font-size: 0.7rem !important;
}}
[data-testid="stMetricValue"] {{
  color: {t['A1']} !important;
  font-family: 'Syne', sans-serif !important;
  font-size: 1.7rem !important;
}}
[data-testid="stMetricDelta"] {{ color: var(--muted) !important; }}

/* ── Buttons ── */
.stButton > button {{
  background: linear-gradient(135deg,{t['A2']},{t['A1']}) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 10px !important;
  font-family: 'Syne', sans-serif !important;
  font-weight: 700 !important;
  padding: 10px 22px !important;
  transition: opacity .18s !important;
}}
.stButton > button:hover {{ opacity: .82 !important; }}
.stButton > button * {{ color: #ffffff !important; }}

/* ── Inputs / Select / Number ── */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
textarea {{
  background-color: {input_bg} !important;
  border-color: {input_bdr} !important;
  color: {input_text} !important;
  border-radius: 8px !important;
}}
[data-baseweb="select"] [role="option"] {{
  background-color: {input_bg} !important;
  color: {input_text} !important;
}}
[data-baseweb="popover"] {{
  background-color: {input_bg} !important;
  border: 1px solid {input_bdr} !important;
}}
[data-baseweb="menu"] {{
  background-color: {input_bg} !important;
}}
[data-baseweb="menu"] li {{
  color: {input_text} !important;
  background-color: {input_bg} !important;
}}
[data-baseweb="menu"] li:hover {{
  background-color: {t['BORDER']} !important;
}}

/* ── Radio buttons ── */
[data-testid="stRadio"] label {{
  color: var(--text) !important;
}}
[data-testid="stRadio"] > div > label {{
  color: var(--text) !important;
}}

/* ── Checkboxes ── */
[data-testid="stCheckbox"] label {{
  color: var(--text) !important;
}}

/* ── Sliders ── */
[data-testid="stSlider"] label,
[data-testid="stSlider"] [data-testid="stTickBar"] {{
  color: var(--muted) !important;
}}
[data-testid="stSlider"] [role="slider"] {{
  background-color: {t['A1']} !important;
}}

/* ── Tabs ── */
[data-testid="stTabs"] [role="tab"] {{
  font-family: 'Syne', sans-serif !important;
  font-weight: 700 !important;
  font-size: 0.82rem !important;
  color: var(--muted) !important;
  background: transparent !important;
}}
[data-testid="stTabs"] [aria-selected="true"] {{
  color: {t['A1']} !important;
  border-bottom: 2px solid {t['A1']} !important;
}}
[data-testid="stTabs"] [role="tablist"] {{
  border-bottom: 1px solid var(--border) !important;
  background: transparent !important;
}}
[data-testid="stTabsContent"] {{
  background: transparent !important;
}}

/* ── Progress ── */
[data-testid="stProgress"] > div > div {{
  background: {t['A1']} !important;
}}

/* ── Alerts / info / success / error ── */
div[data-testid="stAlert"] {{
  border-radius: 10px !important;
  background-color: var(--surface) !important;
}}
div[data-testid="stAlert"] p {{
  color: var(--text) !important;
}}

/* ── Expander ── */
[data-testid="stExpander"] {{
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}}
[data-testid="stExpander"] summary {{
  color: var(--text) !important;
  background: transparent !important;
}}
[data-testid="stExpander"] summary:hover {{
  color: {t['A1']} !important;
}}

/* ── Dataframe / Table ── */
[data-testid="stDataFrame"] {{
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}}
[data-testid="stDataFrame"] iframe {{
  background: var(--surface) !important;
}}

/* ── File uploader ── */
[data-testid="stFileUploader"] {{
  background: var(--surface) !important;
  border: 1px dashed var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
}}
[data-testid="stFileUploader"] * {{
  color: var(--text) !important;
}}

/* ── Multiselect ── */
[data-baseweb="tag"] {{
  background-color: {t['A2']}33 !important;
  border-color: {t['A2']} !important;
}}
[data-baseweb="tag"] span {{
  color: var(--text) !important;
}}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width: 5px; }}
::-webkit-scrollbar-track {{ background: var(--bg); }}
::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 10px; }}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {{
  background: var(--surface) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}}

/* ══ COMPONENT CLASSES ══════════════════════════════════ */

/* Card */
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 22px 26px;
  margin-bottom: 16px;
  color: var(--text);
}}
.card * {{ color: var(--text); }}
.card-a1 {{ border-color: {t['A1']}; }}
.card-a2 {{ border-color: {t['A2']}; }}
.card-a3 {{ border-color: {t['A3']}; }}

/* Stat pill */
.pill {{
  display: inline-block;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 20px;
  text-align: center;
  min-width: 105px;
}}
.pill .val {{
  font-family: 'Syne', sans-serif;
  font-size: 1.6rem;
  font-weight: 900;
  color: {t['A1']};
  line-height: 1;
}}
.pill .lbl {{
  font-size: 0.62rem;
  color: var(--muted);
  letter-spacing: 1.5px;
  text-transform: uppercase;
  margin-top: 4px;
}}

/* Hero */
.hero {{
  position: relative;
  overflow: hidden;
  background: linear-gradient(135deg, var(--surface), var(--bg));
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 28px 36px 22px;
  margin-bottom: 24px;
  color: var(--text);
}}

/* Insight card */
.insight-card {{
  display: flex;
  align-items: flex-start;
  gap: 12px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-left-width: 3px;
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 10px;
  color: var(--text);
}}
.insight-card * {{ color: var(--text); }}

/* Health bar */
.hbar-wrap {{
  background: var(--border);
  border-radius: 20px;
  height: 8px;
  width: 100%;
  margin-top: 6px;
}}
.hbar-fill {{
  height: 8px;
  border-radius: 20px;
  transition: width .6s ease;
}}

/* Leaderboard row */
.lb-row {{
  display: flex;
  align-items: center;
  gap: 14px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 8px;
  color: var(--text);
}}
.lb-row * {{ color: var(--text); }}
.lb-medal {{ font-size: 1.3rem; width: 28px; text-align: center; flex-shrink: 0; }}
.lb-name {{
  font-family: 'Syne', sans-serif;
  font-weight: 700;
  font-size: 0.82rem;
  color: var(--text) !important;
  flex: 1;
}}
.lb-score {{
  font-family: 'Syne', sans-serif;
  font-weight: 900;
  font-size: 1.0rem;
  color: {t['A1']} !important;
}}
.lb-detail {{ font-size: 0.68rem; color: var(--muted) !important; }}

/* Failed model row */
.fail-row {{
  background: var(--surface);
  border: 1px solid {t['A3']}44;
  border-left: 3px solid {t['A3']};
  border-radius: 8px;
  padding: 10px 14px;
  margin-bottom: 6px;
  font-size: 0.78rem;
  color: var(--text);
}}

/* Performance card for training output */
.perf-card {{
  background: var(--surface);
  border: 1px solid {t['A1']}55;
  border-radius: 14px;
  padding: 20px 24px;
  text-align: center;
  margin-bottom: 12px;
  color: var(--text);
}}
.perf-pct {{
  font-family: 'Syne', sans-serif;
  font-size: 2.8rem;
  font-weight: 900;
  background: linear-gradient(135deg, {t['A1']}, {t['A2']});
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  line-height: 1.1;
}}
.perf-label {{
  font-size: 0.62rem;
  letter-spacing: 2px;
  color: var(--muted);
  margin-top: 4px;
  text-transform: uppercase;
}}
.perf-time {{
  font-size: 0.8rem;
  color: var(--muted);
  margin-top: 8px;
}}

/* Section header */
.sec-hdr {{
  font-size: 0.62rem;
  letter-spacing: 2px;
  color: var(--muted);
  text-transform: uppercase;
  margin-bottom: 10px;
  margin-top: 4px;
}}

/* Nav radio override */
div[data-testid="stRadio"] > div > label > div:first-child {{ display: none !important; }}
</style>
""", unsafe_allow_html=True)
