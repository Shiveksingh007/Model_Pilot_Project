"""
ModelPilot — Automated Machine Learning Benchmarking & Prediction Platform
Author: Shiv
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="ModelPilot · by Shiv",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Imports ────────────────────────────────────────────────────────────────────
from utils.theme import apply_theme, get_tokens, CHART_PAL
from utils.preprocessing import (
    load_from_file, load_from_url,
    health_score, detect_problem_type, recommend_models,
    run_pipeline, validate_for_training,
)
from utils.benchmarking import (
    run_benchmark, get_holdout_score,
    train_and_predict, get_models,
)
from utils.eda import num_distributions, cat_bars, corr_heatmap, pair_plot, outlier_boxes
from utils.insights import generate_insights, feature_importance_plot, get_column_stats

apply_theme()
t = get_tokens()
BG, SURFACE, BORDER = t["BG"], t["SURFACE"], t["BORDER"]
TEXT, MUTED          = t["TEXT"], t["MUTED"]
A1, A2, A3           = t["A1"], t["A2"], t["A3"]


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # ── Brand ────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style='padding:22px 10px 10px;text-align:center;'>
      <div style='font-family:Syne,sans-serif;font-size:2rem;font-weight:900;
                  background:linear-gradient(135deg,{A1},{A2});
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  line-height:1;'>ModelPilot</div>
      <div style='color:{MUTED};font-size:0.6rem;letter-spacing:3px;margin-top:4px;'>
        AUTOML BENCHMARKING PLATFORM · BY SHIV
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Theme toggle ─────────────────────────────────────────────────────────
    st.markdown(f"<div class='sec-hdr'>APPEARANCE</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🌙 Dark", use_container_width=True, key="btn_dark"):
            st.session_state["theme"] = "dark"; st.rerun()
    with c2:
        if st.button("☀️ Light", use_container_width=True, key="btn_light"):
            st.session_state["theme"] = "light"; st.rerun()

    st.markdown(f"<hr style='border-color:{BORDER};margin:14px 0'>", unsafe_allow_html=True)

    # ── Data Source ──────────────────────────────────────────────────────────
    st.markdown(f"<div class='sec-hdr'>DATA SOURCE</div>", unsafe_allow_html=True)
    source = st.radio("", ["📁 Upload File", "🌐 URL (Kaggle/GitHub/Sheets)", "🔬 Sklearn Dataset"],
                      label_visibility="collapsed", key="datasource")

    df_loaded = None
    load_msg  = ""

    if source == "📁 Upload File":
        uploaded = st.file_uploader("Drop file", type=["csv","xlsx","xls","json","xml"],
                                     label_visibility="collapsed")
        if uploaded:
            df_loaded = load_from_file(uploaded)
            load_msg  = f"✅ {uploaded.name}" if not df_loaded.empty else "❌ Could not read file"

    elif source == "🌐 URL (Kaggle/GitHub/Sheets)":
        st.markdown(f"""
        <div style='font-size:0.7rem;color:{MUTED};line-height:1.9;margin-bottom:8px;
                    background:{BG};padding:10px 12px;border-radius:8px;
                    border:1px solid {BORDER};'>
          <strong style='color:{A1};'>Supported URLs:</strong><br>
          🟦 <code>github.com/.../file.csv</code><br>
          🟧 <code>kaggle.com/datasets/owner/name</code><br>
          🟩 <code>docs.google.com/spreadsheets/...</code><br>
          🔗 Any direct <code>.csv / .xlsx / .json</code> URL
        </div>
        """, unsafe_allow_html=True)
        url_input = st.text_input("Paste URL", placeholder="https://...",
                                   label_visibility="collapsed", key="url_input")
        if st.button("⬇ Load from URL", use_container_width=True, key="btn_url_load"):
            if url_input.strip():
                with st.spinner("Downloading dataset…"):
                    df_loaded, load_msg = load_from_url(url_input.strip())
            else:
                load_msg = "❌ Please enter a URL."

    elif source == "🔬 Sklearn Dataset":
        from sklearn.datasets import (load_iris, load_breast_cancer, load_wine,
                                       load_digits, load_diabetes, fetch_california_housing)
        SK = {
            "🌸 Iris":               load_iris,
            "🩺 Breast Cancer":      load_breast_cancer,
            "🍷 Wine":               load_wine,
            "🔢 Digits":             load_digits,
            "🩸 Diabetes":           load_diabetes,
            "🏠 California Housing": fetch_california_housing,
        }
        chosen = st.selectbox("Dataset", list(SK.keys()), label_visibility="collapsed")
        if st.button("🚀 Load Dataset", use_container_width=True, key="btn_sklearn_load"):
            ds        = SK[chosen]()
            df_loaded = pd.DataFrame(ds["data"], columns=ds["feature_names"])
            df_loaded["target"] = ds["target"]
            load_msg  = f"✅ {chosen.split(' ',1)[1]} — {df_loaded.shape[0]:,} rows"

    if df_loaded is not None and not df_loaded.empty:
        st.session_state["df_raw"] = df_loaded
        for k in ["df_proc","bench_results","bench_failed","last_pred",
                  "ensemble_result","bench_target","bench_type","health"]:
            st.session_state.pop(k, None)

    if load_msg:
        (st.success if "✅" in load_msg else st.error)(load_msg)

    st.markdown(f"<hr style='border-color:{BORDER};margin:14px 0'>", unsafe_allow_html=True)

    # ── Dataset status widget ─────────────────────────────────────────────────
    if "df_raw" in st.session_state:
        ds = st.session_state["df_raw"]
        h  = st.session_state.get("health", {})
        score_val   = h.get("score", "—")
        score_color = (A1 if isinstance(score_val, int) and score_val >= 70
                       else (A2 if isinstance(score_val, int) and score_val >= 50 else A3))
        st.markdown(f"""
        <div style='background:{BG};border:1px solid {BORDER};border-radius:10px;padding:12px 14px;'>
          <div class='sec-hdr' style='margin-bottom:6px;'>LOADED DATASET</div>
          <div style='font-size:0.82rem;font-weight:700;color:{TEXT};'>{ds.shape[0]:,} rows × {ds.shape[1]} cols</div>
          <div style='font-size:0.68rem;color:{MUTED};margin-top:4px;'>
            Num:{ds.select_dtypes("number").shape[1]} ·
            Cat:{ds.select_dtypes("object").shape[1]} ·
            NaN:{ds.isna().mean().mean()*100:.1f}%
          </div>
          {'<div style="font-size:0.68rem;margin-top:6px;">Health: <span style="color:'+score_color+';font-weight:700;">'+str(score_val)+'/100</span></div>' if score_val != '—' else ''}
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"<hr style='border-color:{BORDER};margin:14px 0'>", unsafe_allow_html=True)

    # ── Workflow status ───────────────────────────────────────────────────────
    st.markdown(f"<div class='sec-hdr'>WORKFLOW STATUS</div>", unsafe_allow_html=True)
    STEPS = [
        ("① Load Data",     "df_raw"         in st.session_state),
        ("② Health Report", "health"          in st.session_state),
        ("③ Preprocess",    "df_proc"         in st.session_state),
        ("④ Train Models",  "bench_results"   in st.session_state),
        ("⑤ Predict",       "last_pred"       in st.session_state or
                             "ensemble_result" in st.session_state),
    ]
    for label, done in STEPS:
        col_c = A1 if done else MUTED
        ico   = "✅" if done else "○"
        st.markdown(f"<div style='font-size:0.74rem;color:{col_c};margin-bottom:4px;'>{ico} {label}</div>",
                    unsafe_allow_html=True)

    st.markdown(f"<div style='padding:32px 0 0;text-align:center;color:{BORDER};"
                f"font-size:0.6rem;letter-spacing:1px;'>DESIGNED BY SHIV</div>",
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class='hero'>
  <div style='position:absolute;top:-50px;right:-50px;width:200px;height:200px;
              background:radial-gradient(circle,{A2}25,transparent 70%);border-radius:50%;'></div>
  <div style='position:absolute;bottom:-30px;left:260px;width:130px;height:130px;
              background:radial-gradient(circle,{A1}20,transparent 70%);border-radius:50%;'></div>
  <div style='font-family:Syne,sans-serif;font-size:2rem;font-weight:900;
               background:linear-gradient(135deg,{A1},{A2});
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1;'>
    ModelPilot
  </div>
  <div style='color:{MUTED};font-size:0.68rem;letter-spacing:2px;margin-top:4px;margin-bottom:8px;'>
    AUTOMATED MACHINE LEARNING BENCHMARKING &amp; PREDICTION PLATFORM
  </div>
  <div style='color:{TEXT};font-size:0.8rem;opacity:0.8;line-height:1.7;max-width:560px;'>
    Load → Health Check → Preprocess → Benchmark 12+ models → Predict. Zero code. Portfolio-grade.
  </div>
</div>
""", unsafe_allow_html=True)

PAGES = ["① Load & Health", "② EDA", "③ Preprocess", "④ Train Models", "⑤ Predict", "⑥ Insights"]
if "page" not in st.session_state:
    st.session_state["page"] = PAGES[0]

# Nav pill bar
st.markdown(f"""
<style>
div[data-testid="stRadio"][data-key="nav_radio"] > div {{
  flex-direction:row!important;flex-wrap:nowrap!important;gap:4px!important;
  background:{SURFACE}!important;border:1px solid {BORDER}!important;
  border-radius:14px!important;padding:8px 12px!important;overflow-x:auto!important;
}}
div[data-testid="stRadio"][data-key="nav_radio"] > div > label {{
  padding:7px 16px!important;border-radius:10px!important;
  font-family:'Syne',sans-serif!important;font-weight:700!important;
  font-size:0.76rem!important;white-space:nowrap!important;color:{MUTED}!important;
}}
div[data-testid="stRadio"][data-key="nav_radio"] > div > label[data-checked="true"] {{
  background:linear-gradient(135deg,{A2},{A1})!important;color:#fff!important;
}}
</style>
""", unsafe_allow_html=True)

page = st.radio("nav", PAGES, horizontal=True,
                index=PAGES.index(st.session_state["page"]),
                label_visibility="collapsed", key="nav_radio")
st.session_state["page"] = page
st.markdown("<br>", unsafe_allow_html=True)

# Guard
if "df_raw" not in st.session_state and page != "① Load & Health":
    st.markdown(f"""
    <div class='card' style='text-align:center;padding:70px 40px;'>
      <div style='font-size:3.5rem;'>🚀</div>
      <div style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;
                  color:{TEXT};margin:14px 0 10px;'>No Dataset Loaded</div>
      <div style='color:{MUTED};font-size:0.82rem;line-height:1.8;'>
        Go to <strong style='color:{A1};'>① Load & Health</strong> and upload or link a dataset first.
      </div>
    </div>""", unsafe_allow_html=True)
    st.stop()

if "df_raw" in st.session_state:
    df = st.session_state["df_raw"].copy()


# ══════════════════════════════════════════════════════════════════════════════
# ① LOAD & HEALTH
# ══════════════════════════════════════════════════════════════════════════════
if page == "① Load & Health":

    if "df_raw" not in st.session_state:
        st.markdown(f"""
        <div class='card' style='text-align:center;padding:60px 40px;'>
          <div style='font-size:3rem;'>📂</div>
          <div style='font-family:Syne,sans-serif;font-size:1.3rem;font-weight:800;
                      color:{TEXT};margin:12px 0 8px;'>Load a Dataset</div>
          <div style='color:{MUTED};font-size:0.82rem;line-height:1.8;'>
            Use the sidebar ← to upload a file, paste a URL (Kaggle / GitHub / Google Sheets),
            or pick a built-in sklearn dataset.
          </div>
        </div>""", unsafe_allow_html=True)
        st.stop()

    # ── KPI pills ─────────────────────────────────────────────────────────────
    num_c  = df.select_dtypes("number").columns
    cat_c  = df.select_dtypes("object").columns
    miss   = df.isna().mean().mean() * 100
    dupes  = int(df.duplicated().sum())
    mem_mb = df.memory_usage(deep=True).sum() / 1e6

    pills = [
        (f"{df.shape[0]:,}", "ROWS"),
        (f"{df.shape[1]}",   "COLS"),
        (f"{len(num_c)}",    "NUMERICAL"),
        (f"{len(cat_c)}",    "CATEGORICAL"),
        (f"{miss:.1f}%",     "MISSING"),
        (f"{dupes}",         "DUPLICATES"),
        (f"{mem_mb:.2f} MB", "MEMORY"),
    ]
    html = "".join(f"<div class='pill'><div class='val'>{v}</div><div class='lbl'>{l}</div></div>"
                   for v, l in pills)
    st.markdown(f"<div style='display:flex;gap:10px;flex-wrap:wrap;margin-bottom:24px;'>{html}</div>",
                unsafe_allow_html=True)

    # ── Health Report button ──────────────────────────────────────────────────
    if st.button("🔬 Generate Health Report", use_container_width=False, key="btn_health"):
        with st.spinner("Analysing dataset…"):
            h = health_score(df)
        st.session_state["health"] = h
        st.rerun()

    if "health" in st.session_state:
        h     = st.session_state["health"]
        sc    = h["score"]
        sc_col = A1 if sc >= 70 else (A2 if sc >= 50 else A3)

        # Score card
        st.markdown(f"""
        <div class='card card-a1' style='padding:24px 28px;margin-bottom:20px;'>
          <div style='display:flex;align-items:center;gap:20px;'>
            <div style='text-align:center;min-width:90px;'>
              <div style='font-family:Syne,sans-serif;font-size:3rem;font-weight:900;
                          color:{sc_col};line-height:1;'>{sc}</div>
              <div style='font-size:0.6rem;color:{MUTED};letter-spacing:2px;'>/100</div>
              <div class='hbar-wrap' style='margin-top:8px;'>
                <div class='hbar-fill' style='width:{sc}%;background:{sc_col};'></div>
              </div>
            </div>
            <div style='flex:1;'>
              <div style='font-family:Syne,sans-serif;font-size:1.1rem;font-weight:800;
                          color:{TEXT};margin-bottom:4px;'>Dataset Health Score</div>
              <div style='font-size:0.75rem;color:{MUTED};line-height:1.6;'>
                {"✅ Excellent — ready to train!" if sc>=80
                 else "🟡 Good — minor issues to address." if sc>=60
                 else "🟠 Fair — preprocessing needed." if sc>=40
                 else "🔴 Poor — significant cleaning required."}
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown(f"<div class='sec-hdr'>ISSUES DETECTED ({len(h['issues'])})</div>",
                        unsafe_allow_html=True)
            for issue in h["issues"]:
                icon_c = A3 if any(w in issue.lower() for w in ["missing","duplic","constant","small","very","poor"]) else A2
                st.markdown(f"""
                <div class='insight-card' style='border-left-color:{icon_c};'>
                  <span style='color:{icon_c};font-size:0.9rem;flex-shrink:0;'>▸</span>
                  <span style='font-size:0.78rem;'>{issue}</span>
                </div>""", unsafe_allow_html=True)

        with col_r:
            st.markdown(f"<div class='sec-hdr'>RECOMMENDATIONS ({len(h['recommendations'])})</div>",
                        unsafe_allow_html=True)
            for rec in h["recommendations"]:
                st.markdown(f"""
                <div class='insight-card' style='border-left-color:{A1};'>
                  <span style='color:{A1};font-size:0.9rem;flex-shrink:0;'>→</span>
                  <span style='font-size:0.78rem;'>{rec}</span>
                </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Data Preview tabs ─────────────────────────────────────────────────────
    t1, t2, t3, t4 = st.tabs(["📋 Preview", "🗂️ Column Info", "📊 Null Map", "🔡 Types"])

    with t1:
        mode = st.radio("", ["Head 10","Tail 10","Random Sample"], horizontal=True,
                         label_visibility="collapsed")
        if mode == "Head 10":     st.dataframe(df.head(10), use_container_width=True)
        elif mode == "Tail 10":   st.dataframe(df.tail(10), use_container_width=True)
        else:                      st.dataframe(df.sample(min(10, len(df))), use_container_width=True)

    with t2:
        info = pd.DataFrame({
            "Column":   df.columns,
            "DType":    df.dtypes.astype(str).values,
            "Non-Null": df.notna().sum().values,
            "Null %":   (df.isna().mean()*100).round(2).values,
            "Unique":   df.nunique().values,
            "Sample":   [str(df[c].dropna().iloc[0]) if df[c].notna().any() else "—" for c in df.columns],
        })
        st.dataframe(info, use_container_width=True, hide_index=True)

    with t3:
        null_pct = (df.isna().mean()*100).sort_values(ascending=False)
        null_pct = null_pct[null_pct > 0]
        if null_pct.empty:
            st.success("✅ Zero missing values!")
        else:
            fig, ax = plt.subplots(figsize=(min(16, len(null_pct)*0.8+4), 4))
            fig.patch.set_facecolor(t["PLOT_FG"])
            ax.set_facecolor(t["PLOT_BG"])
            clrs = [A3 if v > 50 else A2 if v > 20 else A1 for v in null_pct.values]
            bars = ax.bar(null_pct.index, null_pct.values, color=clrs, alpha=0.85, width=0.6)
            ax.bar_label(bars, labels=[f"{v:.1f}%" for v in null_pct.values],
                         padding=3, fontsize=8, color=TEXT)
            ax.set_ylabel("Missing %", color=MUTED, fontsize=9)
            ax.set_title("Missing Values per Column", color=TEXT, fontsize=11, fontweight="bold")
            ax.tick_params(axis="x", rotation=35, labelsize=8)
            plt.tight_layout(); st.pyplot(fig); plt.close()

    with t4:
        dc = df.dtypes.value_counts().reset_index()
        dc.columns = ["DType","Count"]
        ca, cb = st.columns(2)
        with ca: st.dataframe(dc, use_container_width=True, hide_index=True)
        with cb:
            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor(t["PLOT_FG"])
            ax.pie(dc["Count"], labels=dc["DType"].astype(str),
                   colors=CHART_PAL[:len(dc)], autopct="%1.0f%%", startangle=140,
                   textprops={"color": TEXT, "fontsize": 9},
                   wedgeprops={"linewidth": 1.5, "edgecolor": BG})
            plt.tight_layout(); st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# ② EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "② EDA":
    t_num, t_cat, t_corr, t_pair, t_out = st.tabs([
        "📈 Distributions","📊 Categorical","🌡️ Correlation","🔗 Pair Plot","⚠️ Outliers"
    ])

    with t_num:
        num_df = df.select_dtypes("number")
        if num_df.empty: st.info("No numerical columns.")
        else:
            st.dataframe(num_df.describe().round(3), use_container_width=True)
            if st.button("📈 Generate Distribution Plots", key="btn_eda_num"):
                fig = num_distributions(df, t)
                if fig: st.pyplot(fig); plt.close()

    with t_cat:
        cat_df = df.select_dtypes("object")
        if cat_df.empty: st.info("No categorical columns.")
        else:
            if st.button("📊 Generate Categorical Plots", key="btn_eda_cat"):
                fig = cat_bars(df, t)
                if fig: st.pyplot(fig); plt.close()

    with t_corr:
        if df.select_dtypes("number").shape[1] < 2:
            st.info("Need ≥ 2 numerical columns.")
        else:
            if st.button("🌡️ Generate Correlation Heatmap", key="btn_eda_corr"):
                fig = corr_heatmap(df, t)
                if fig: st.pyplot(fig); plt.close()
            corr_m = df.select_dtypes("number").corr()
            mask   = np.triu(np.ones_like(corr_m, dtype=bool))
            pairs  = (corr_m.where(~mask).stack()
                      .reset_index().rename(columns={"level_0":"A","level_1":"B",0:"r"})
                      .assign(_abs=lambda x: x["r"].abs())
                      .sort_values("_abs", ascending=False)
                      .drop(columns="_abs")
                      .head(12))
            st.markdown("**Top correlated pairs:**")
            st.dataframe(pairs.round(4), use_container_width=True, hide_index=True)

    with t_pair:
        num_df = df.select_dtypes("number")
        if num_df.shape[1] < 2: st.info("Need ≥ 2 numerical columns.")
        else:
            sel = st.multiselect("Select columns (max 5)", num_df.columns.tolist(),
                                  default=num_df.columns[:min(4, len(num_df.columns))].tolist(),
                                  max_selections=5)
            if len(sel) >= 2:
                if st.button("🔗 Generate Pair Plot", key="btn_eda_pair"):
                    with st.spinner("Rendering…"):
                        fig = pair_plot(df, sel, t)
                    st.pyplot(fig); plt.close()

    with t_out:
        num_df = df.select_dtypes("number")
        if num_df.empty: st.info("No numerical columns.")
        else:
            sel = st.multiselect("Columns to inspect", num_df.columns.tolist(),
                                  default=num_df.columns[:min(6, len(num_df.columns))].tolist())
            if sel:
                if st.button("⚠️ Generate Outlier Plots", key="btn_eda_out"):
                    fig = outlier_boxes(df, sel, t)
                    st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# ③ PREPROCESS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "③ Preprocess":
    col_l, col_r = st.columns([1, 2], gap="large")

    with col_l:
        st.markdown(f"<div class='sec-hdr'>CONFIGURE PIPELINE</div>", unsafe_allow_html=True)

        with st.expander("① Missing Values", expanded=True):
            miss_thresh = st.slider("Drop column if missing > (%)", 0, 100, 50)
            fill_method = st.selectbox("Fill remaining NaN", ["median","mean","zero"])

        with st.expander("② Rows", expanded=True):
            drop_dupes    = st.checkbox("Drop duplicate rows", True)
            drop_outliers = st.checkbox("Drop extreme outliers (IQR ×3)", False)
            drop_constant = st.checkbox("Drop constant columns", True)

        with st.expander("③ Encoding", expanded=True):
            enc_label = st.selectbox("Encode categorical as",
                                      ["LabelEncoder","One-Hot (OHE)","None"])
            enc_map = {"LabelEncoder":"le","One-Hot (OHE)":"ohe","None":"none"}

        with st.expander("④ Scaling", expanded=True):
            scale_label = st.selectbox("Scale features",
                                        ["Standard (Z-score)","MinMax [0,1]","Robust","None"])
            scale_map = {"Standard (Z-score)":"ss","MinMax [0,1]":"min_max","Robust":"robust","None":"none"}

        with st.expander("⑤ Drop Columns", expanded=False):
            drop_cols_sel = st.multiselect("Columns to remove", df.columns.tolist())

        if st.button("▶ Apply Pipeline", use_container_width=True, key="btn_preprocess"):
            config = {
                "drop_cols":       drop_cols_sel,
                "drop_constant":   drop_constant,
                "miss_threshold":  miss_thresh / 100,
                "fill_method":     fill_method,
                "drop_dupes":      drop_dupes,
                "drop_outliers":   drop_outliers,
                "enc_method":      enc_map[enc_label],
                "scale_method":    scale_map[scale_label],
            }
            with st.spinner("Running pipeline…"):
                proc, log = run_pipeline(df, config)
            st.session_state["df_proc"]  = proc
            st.session_state["proc_log"] = log
            for k in ["bench_results","bench_failed","last_pred","ensemble_result"]:
                st.session_state.pop(k, None)
            st.success(f"✅ Done! {proc.shape[0]:,} rows × {proc.shape[1]} cols")

    with col_r:
        if "df_proc" in st.session_state:
            proc = st.session_state["df_proc"]
            log  = st.session_state.get("proc_log", [])
            rows_rm = len(df) - len(proc)
            cols_rm = df.shape[1] - proc.shape[1]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows",    f"{proc.shape[0]:,}", delta=f"-{rows_rm}" if rows_rm else None)
            c2.metric("Columns", proc.shape[1],        delta=f"-{cols_rm}" if cols_rm else None)
            c3.metric("NaN",     int(proc.isna().sum().sum()))
            c4.metric("Num Cols",proc.select_dtypes("number").shape[1])
            if log:
                with st.expander("📋 Pipeline Log", expanded=False):
                    for entry in log:
                        st.markdown(f"<div style='font-size:0.74rem;color:{MUTED};padding:2px 0;'>▸ {entry}</div>",
                                    unsafe_allow_html=True)
            st.dataframe(proc.head(20), use_container_width=True)
            st.download_button("⬇ Download Processed CSV",
                               proc.to_csv(index=False).encode(),
                               "processed_data.csv", "text/csv",
                               use_container_width=True)
        else:
            st.markdown(f"""
            <div class='card' style='text-align:center;padding:80px 40px;'>
              <div style='font-size:3rem;'>⚙️</div>
              <div style='color:{MUTED};margin-top:14px;font-size:0.82rem;'>
                Configure the pipeline and click <strong style='color:{A1};'>Apply</strong>.
              </div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ④ TRAIN MODELS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "④ Train Models":
    proc = st.session_state.get("df_proc")
    if proc is None:
        st.warning("⚠️ Complete Preprocessing first.")
        st.stop()

    col_l, col_r = st.columns([1, 2], gap="large")

    with col_l:
        st.markdown(f"<div class='sec-hdr'>TRAINING CONFIG</div>", unsafe_allow_html=True)

        target_col = st.selectbox("🎯 Target Column", proc.columns.tolist(),
                                   index=len(proc.columns)-1)
        if target_col in proc.columns:
            auto_type = detect_problem_type(proc[target_col])
            st.markdown(f"<div style='font-size:0.7rem;color:{A1};margin-bottom:6px;'>"
                        f"🤖 Auto-detected: <strong>{auto_type}</strong></div>",
                        unsafe_allow_html=True)
            prob_type = st.radio("Problem Type", ["classification","regression"],
                                  index=0 if auto_type=="classification" else 1, horizontal=True)
        else:
            prob_type = st.radio("Problem Type", ["classification","regression"], horizontal=True)

        cv_folds  = st.slider("CV Folds", 2, 10, 5)
        test_size = st.slider("Holdout split (%)", 10, 40, 20)

        if target_col in proc.columns:
            recs = recommend_models(proc.drop(target_col, axis=1), prob_type)
            if recs:
                st.markdown(f"<div class='sec-hdr' style='margin-top:12px;'>RECOMMENDED MODELS</div>",
                            unsafe_allow_html=True)
                for name, reason in recs[:3]:
                    st.markdown(f"""
                    <div style='background:{BG};border:1px solid {A1}33;border-left:3px solid {A1};
                                border-radius:8px;padding:8px 12px;margin-bottom:6px;'>
                      <div style='font-size:0.75rem;font-weight:700;color:{A1};'>{name}</div>
                      <div style='font-size:0.68rem;color:{MUTED};margin-top:2px;'>{reason}</div>
                    </div>""", unsafe_allow_html=True)

        run_btn = st.button("🚀 Run Full Benchmark", use_container_width=True, key="btn_train")

    with col_r:
        if run_btn:
            X = proc.drop(target_col, axis=1)
            y = proc[target_col]
            errors = validate_for_training(X, y)
            if errors:
                for e in errors:
                    st.error(f"❌ {e}")
                st.stop()

            with st.spinner("Benchmarking models…"):
                results, failed = run_benchmark(X, y, prob_type=prob_type, cv=cv_folds)

            if results.empty:
                st.error("❌ All models failed. Check preprocessing — ensure no NaNs and numeric features only.")
                if failed:
                    for f in failed:
                        st.markdown(f"""<div class='fail-row'>
                          <strong style='color:{A3};'>{f['Model']}</strong>
                          <span style='color:{MUTED};'> — {f['Reason']}</span>
                        </div>""", unsafe_allow_html=True)
                st.stop()

            hold_score, hold_pct = get_holdout_score(X, y, results, prob_type, test_size/100)
            st.session_state.update({
                "bench_results": results, "bench_failed": failed,
                "bench_target": target_col, "bench_type": prob_type,
                "bench_X": X, "bench_y": y,
                "hold_score": hold_score, "hold_pct": hold_pct,
            })

        if "bench_results" in st.session_state:
            results   = st.session_state["bench_results"]
            failed    = st.session_state.get("bench_failed", [])
            hold_pct  = st.session_state.get("hold_pct")
            hold_score= st.session_state.get("hold_score")
            best      = results.iloc[0]

            # ── Top performance cards (% and time only, as requested) ───────
            st.markdown(f"<div class='sec-hdr'>TOP PERFORMERS</div>", unsafe_allow_html=True)
            top3_cols = st.columns(min(3, len(results)))
            medals    = ["🥇","🥈","🥉"]
            for i, (col_c, row) in enumerate(zip(top3_cols, results.head(3).iterrows())):
                _, row = row
                with col_c:
                    st.markdown(f"""
                    <div class='perf-card'>
                      <div style='font-size:1.3rem;margin-bottom:4px;'>{medals[i]}</div>
                      <div style='font-size:0.72rem;font-weight:700;color:{A1};margin-bottom:6px;'>{row['Model']}</div>
                      <div class='perf-pct'>{row['Performance (%)']:.1f}%</div>
                      <div class='perf-label'>CV Performance</div>
                      <div class='perf-time'>⏱ {row['Train Time (s)']}s training</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Holdout score
            if hold_pct is not None:
                st.markdown(f"""
                <div style='background:{BG};border:1px solid {A2}55;border-radius:10px;
                            padding:14px 20px;margin:10px 0 16px;display:flex;align-items:center;gap:14px;'>
                  <div style='font-size:1.4rem;'>🎯</div>
                  <div>
                    <div style='font-size:0.6rem;letter-spacing:2px;color:{MUTED};'>HOLDOUT TEST SCORE</div>
                    <div style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:900;color:{A2};'>
                      {hold_pct:.1f}%
                    </div>
                    <div style='font-size:0.68rem;color:{MUTED};'>Best model on unseen {test_size}% split</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Full leaderboard ──────────────────────────────────────────
            with st.expander("📊 Full Benchmark Leaderboard", expanded=True):
                display_cols = ["Rank","Model","Performance (%)","CV Score","CV Std","Train Time (s)"]
                avail_cols   = [c for c in display_cols if c in results.columns]
                st.dataframe(results[avail_cols], use_container_width=True, hide_index=True)

            # ── Bar chart (% scale) ───────────────────────────────────────
            fig, ax = plt.subplots(figsize=(9, max(4, len(results)*0.5)))
            fig.patch.set_facecolor(t["PLOT_FG"])
            ax.set_facecolor(t["PLOT_BG"])
            bar_cols = [A1 if i==0 else A2 if i==1 else MUTED for i in range(len(results))]
            rev  = results.iloc[::-1]
            bars = ax.barh(rev["Model"], rev["Performance (%)"],
                           color=bar_cols[::-1], alpha=0.85, height=0.55)
            ax.bar_label(bars, labels=[f" {v:.1f}%" for v in rev["Performance (%)"]],
                         padding=2, color=TEXT, fontsize=8)
            ax.set_xlabel("Performance (%)", color=MUTED, fontsize=9)
            ax.set_title("Model Comparison — CV Performance", color=TEXT, fontsize=11, fontweight="bold")
            ax.axvline(best["Performance (%)"], color=A1, ls="--", lw=1, alpha=0.5)
            ax.set_xlim(0, min(115, rev["Performance (%)"].max() * 1.2))
            plt.tight_layout(); st.pyplot(fig); plt.close()

            if failed:
                with st.expander(f"⚠️ {len(failed)} Failed Model(s)", expanded=False):
                    for f in failed:
                        st.markdown(f"""<div class='fail-row'>
                          <strong style='color:{A3};'>{f['Model']}</strong>
                          <span style='color:{MUTED};'> — {f['Reason']}</span>
                        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ⑤ PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⑤ Predict":
    proc = st.session_state.get("df_proc")
    if proc is None:
        st.warning("⚠️ Complete Preprocessing first.")
        st.stop()

    target_col = st.session_state.get("bench_target", proc.columns[-1])
    prob_type  = st.session_state.get("bench_type", "classification")
    results    = st.session_state.get("bench_results")

    if target_col not in proc.columns:
        st.error(f"Target column '{target_col}' not found. Re-run Training.")
        st.stop()

    X = proc.drop(target_col, axis=1)
    y = proc[target_col]
    models_list = get_models(prob_type)
    model_names = [m.__name__ for m in models_list]
    default_model = (results.iloc[0]["Model"]
                     if results is not None and not results.empty else model_names[0])

    col_l, col_r = st.columns([1, 2], gap="large")

    with col_l:
        st.markdown(f"<div class='sec-hdr'>INPUT FEATURES</div>", unsafe_allow_html=True)

        prefill = st.selectbox("Pre-fill from row",
                                ["Custom (enter values)"] + [f"Row {i}" for i in range(min(5, len(X)))],
                                label_visibility="collapsed")

        input_vals = {}
        for fc in X.columns:
            col_data = X[fc]
            if prefill != "Custom (enter values)":
                row_i   = int(prefill.split()[1])
                def_val = col_data.iloc[row_i]
            else:
                def_val = col_data.mean() if pd.api.types.is_float_dtype(col_data) else int(col_data.median())

            # Sanitize default value
            if pd.api.types.is_float_dtype(col_data):
                dv = float(def_val) if np.isfinite(float(def_val)) else 0.0
                input_vals[fc] = st.number_input(fc, value=dv, format="%.4f", key=f"f_{fc}")
            else:
                dv = int(def_val) if np.isfinite(float(def_val)) else 0
                input_vals[fc] = st.number_input(fc, value=dv, step=1, key=f"f_{fc}")

        chosen_model = st.selectbox("Model", model_names,
                                     index=model_names.index(default_model)
                                     if default_model in model_names else 0)

        run_single   = st.button("🎯 Predict Single", use_container_width=True, key="btn_predict_single")
        run_ensemble = st.button("🌐 Ensemble All Models", use_container_width=True, key="btn_predict_ensemble")

    with col_r:
        row_arr = np.array([[input_vals[fc] for fc in X.columns]])

        if run_single:
            with st.spinner(f"Training {chosen_model} & predicting…"):
                try:
                    pred, prob, _ = train_and_predict(X, y, chosen_model, prob_type, row_arr)
                    st.session_state["last_pred"] = {"pred": pred, "prob": prob, "model": chosen_model}
                    st.session_state.pop("ensemble_result", None)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        if run_ensemble:
            preds_all = []
            pb = st.progress(0)
            for idx, MC in enumerate(models_list):
                pb.progress((idx+1)/len(models_list), text=f"⚡ {MC.__name__}")
                try:
                    pr, pb2, _ = train_and_predict(X, y, MC.__name__, prob_type, row_arr)
                    if prob_type == "classification" and isinstance(pb2, dict) and pb2:
                        conf = f"{max(pb2.values()):.1%}"
                    else:
                        conf = "N/A"
                    preds_all.append({"Model": MC.__name__, "Prediction": str(pr), "Confidence": conf})
                except Exception as e:
                    preds_all.append({"Model": MC.__name__, "Prediction": "FAILED", "Confidence": str(e)[:60]})
            pb.empty()
            preds_df = pd.DataFrame(preds_all)
            valid    = preds_df[preds_df["Prediction"] != "FAILED"]
            if not valid.empty:
                if prob_type == "regression":
                    ensemble_val = round(float(pd.to_numeric(valid["Prediction"], errors="coerce").dropna().mean()), 4)
                else:
                    ensemble_val = valid["Prediction"].mode().iloc[0]
                st.session_state["ensemble_result"] = {"df": preds_df, "val": ensemble_val}
                st.session_state.pop("last_pred", None)

        # ── Single prediction display ─────────────────────────────────────
        if "last_pred" in st.session_state:
            p    = st.session_state["last_pred"]
            prob = p["prob"]

            if prob_type == "classification" and isinstance(prob, dict) and prob:
                max_prob = max(prob.values())
                conf_str = f"{max_prob:.1%}"
                pred_str = str(p["pred"])
            elif prob_type == "regression":
                conf_str = "N/A (regression)"
                pred_str = f"{p['pred']:.4f}"
            else:
                conf_str = "—"
                pred_str = str(p["pred"])

            st.markdown(f"""
            <div class='card card-a2' style='text-align:center;padding:32px 20px;'>
              <div style='font-size:0.6rem;letter-spacing:3px;color:{MUTED};margin-bottom:8px;'>
                PREDICTION · {p['model']}
              </div>
              <div style='font-family:Syne,sans-serif;font-size:3rem;font-weight:900;
                          background:linear-gradient(135deg,{A1},{A2});
                          -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                          line-height:1.1;'>{pred_str}</div>
              <div style='color:{MUTED};font-size:0.8rem;margin-top:10px;'>
                Confidence: <span style='color:#fbbf24;font-weight:700;'>{conf_str}</span>
              </div>
            </div>""", unsafe_allow_html=True)

            # Class probability chart
            if prob_type == "classification" and isinstance(prob, dict) and len(prob) > 0:
                st.markdown(f"<div class='sec-hdr' style='margin-top:14px;'>CLASS PROBABILITIES</div>",
                            unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(7, max(2.5, len(prob)*0.5)))
                fig.patch.set_facecolor(t["PLOT_FG"])
                ax.set_facecolor(t["PLOT_BG"])
                classes = list(prob.keys())
                probs   = [max(0.0, min(1.0, float(v))) for v in prob.values()]
                colors  = [A1 if c == str(p["pred"]) else A2 for c in classes]
                bars    = ax.barh([str(c) for c in classes], probs,
                                   color=colors, alpha=0.85, height=0.5)
                ax.bar_label(bars, labels=[f" {v:.1%}" for v in probs],
                             padding=2, color=TEXT, fontsize=9)
                ax.set_xlim(0, 1.15)
                ax.set_title("Prediction Probabilities", color=TEXT, fontsize=10, fontweight="bold")
                plt.tight_layout(); st.pyplot(fig); plt.close()

            # Regression distribution
            if prob_type == "regression" and target_col in proc.columns:
                st.markdown(f"<div class='sec-hdr' style='margin-top:14px;'>PREDICTION VS TARGET DISTRIBUTION</div>",
                            unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(7, 3.5))
                fig.patch.set_facecolor(t["PLOT_FG"])
                ax.set_facecolor(t["PLOT_BG"])
                import seaborn as sns
                target_vals = proc[target_col].dropna()
                sns.histplot(target_vals, bins=30, ax=ax, color=A2, alpha=0.6, kde=True)
                pval = float(p["pred"])
                ax.axvline(pval, color=A1, lw=2, ls="--", label=f"Prediction: {pval:.3f}")
                percentile = (target_vals < pval).mean() * 100
                ax.legend(fontsize=8)
                ax.set_title(f"Target Distribution (prediction at {percentile:.0f}th percentile)",
                             color=TEXT, fontsize=10, fontweight="bold")
                plt.tight_layout(); st.pyplot(fig); plt.close()

        # ── Ensemble display ──────────────────────────────────────────────
        if "ensemble_result" in st.session_state:
            er = st.session_state["ensemble_result"]
            st.markdown(f"""
            <div class='card card-a1' style='text-align:center;padding:18px;margin-top:14px;'>
              <div style='font-size:0.6rem;letter-spacing:3px;color:{MUTED};'>ENSEMBLE ANSWER</div>
              <div style='font-family:Syne,sans-serif;font-size:2.4rem;font-weight:900;color:{A1};'>
                {er['val']}
              </div>
              <div style='color:{MUTED};font-size:0.7rem;'>
                {"Mean of all valid models" if prob_type=="regression" else "Majority vote across all models"}
              </div>
            </div>""", unsafe_allow_html=True)
            st.markdown(f"<div class='sec-hdr' style='margin-top:12px;'>ALL MODEL PREDICTIONS</div>",
                        unsafe_allow_html=True)
            st.dataframe(er["df"], use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# ⑥ INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⑥ Insights":
    target_col = st.session_state.get("bench_target")
    prob_type  = st.session_state.get("bench_type", "classification")

    ins_tab, feat_tab, stat_tab = st.tabs(["💡 Auto Insights", "📊 Feature Importance", "📐 Column Statistics"])

    with ins_tab:
        st.markdown(f"<div class='sec-hdr'>AUTOMATED DATASET INSIGHTS</div>", unsafe_allow_html=True)
        if st.button("🔍 Generate Insights", key="btn_insights"):
            insights = generate_insights(df, target_col)
            st.session_state["insights"] = insights

        if "insights" in st.session_state:
            color_map = {"A1": A1, "A2": A2, "A3": A3, "MUTED": MUTED}
            for color_key, icon, msg in st.session_state["insights"]:
                c = color_map.get(color_key, MUTED)
                st.markdown(f"""
                <div class='insight-card' style='border-left-color:{c};'>
                  <span style='font-size:1.1rem;flex-shrink:0;'>{icon}</span>
                  <span style='font-size:0.8rem;line-height:1.6;'>{msg}</span>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='color:{MUTED};font-size:0.82rem;'>Click the button above to generate insights.</div>",
                        unsafe_allow_html=True)

    with feat_tab:
        st.markdown(f"<div class='sec-hdr'>FEATURE IMPORTANCE (RANDOM FOREST)</div>", unsafe_allow_html=True)
        bench_X = st.session_state.get("bench_X")
        bench_y = st.session_state.get("bench_y")

        if bench_X is not None and bench_y is not None:
            if st.button("📊 Compute Feature Importance", key="btn_feat_imp"):
                try:
                    with st.spinner("Computing feature importance…"):
                        fig, imp = feature_importance_plot(bench_X, bench_y, prob_type, t)
                    st.pyplot(fig); plt.close()
                    top3 = imp.head(3)
                    dom_pct = top3.sum() / imp.sum() * 100 if imp.sum() > 0 else 0
                    st.markdown(f"""
                    <div class='insight-card' style='border-left-color:{A2};margin-top:12px;'>
                      <span style='font-size:1.1rem;'>🏆</span>
                      <span style='font-size:0.8rem;'>
                        Top 3 features (<strong style='color:{A1};'>{", ".join(top3.index)}</strong>)
                        account for <strong style='color:{A1};'>{dom_pct:.1f}%</strong> of total importance.
                      </span>
                    </div>""", unsafe_allow_html=True)
                    with st.expander("📋 Full Importance Table"):
                        st.dataframe(imp.reset_index().rename(columns={"index":"Feature",0:"Importance"}),
                                     use_container_width=True, hide_index=True)
                except Exception as e:
                    st.error(f"Feature importance unavailable: {e}")
        else:
            st.info("Run Training first to unlock feature importance.")

    with stat_tab:
        st.markdown(f"<div class='sec-hdr'>COLUMN STATISTICS WITH INTERPRETATION</div>",
                    unsafe_allow_html=True)
        num_df = df.select_dtypes("number")
        if num_df.empty:
            st.info("No numerical columns.")
        else:
            stats = get_column_stats(df)
            if not stats:
                st.info("No statistics available.")
            else:
                # Render as cards with interpretations
                n_c  = 3
                cols = st.columns(n_c)
                for i, s in enumerate(stats[:12]):
                    with cols[i % n_c]:
                        skew_color = (A3 if abs(s["skew"]) > 2
                                      else A2 if abs(s["skew"]) > 1 else A1)
                        out_color  = A3 if s["out_pct"] > 5 else A2 if s["out_pct"] > 1 else A1
                        st.markdown(f"""
                        <div class='card' style='padding:14px 16px;'>
                          <div style='font-size:0.75rem;font-weight:700;color:{A1};margin-bottom:8px;
                                       white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'
                               title='{s["col"]}'>{s["col"]}</div>
                          <table style='width:100%;font-size:0.7rem;border-collapse:collapse;'>
                            <tr><td style='color:{MUTED};'>Mean</td>     <td style='text-align:right;color:{TEXT};'>{s["mean"]:.3g}</td></tr>
                            <tr><td style='color:{MUTED};'>Median</td>   <td style='text-align:right;color:{TEXT};'>{s["median"]:.3g}</td></tr>
                            <tr><td style='color:{MUTED};'>Std Dev</td>  <td style='text-align:right;color:{TEXT};'>{s["std"]:.3g}</td></tr>
                            <tr><td style='color:{MUTED};'>Min / Max</td><td style='text-align:right;color:{TEXT};'>{s["min"]:.3g} / {s["max"]:.3g}</td></tr>
                            <tr><td style='color:{MUTED};'>IQR</td>      <td style='text-align:right;color:{TEXT};'>{s["IQR"]:.3g}</td></tr>
                            <tr><td style='color:{MUTED};'>Skewness</td> <td style='text-align:right;color:{skew_color};font-weight:700;'>{s["skew"]:.2f}</td></tr>
                            <tr><td style='color:{MUTED};'>Kurtosis</td> <td style='text-align:right;color:{TEXT};'>{s["kurt"]:.2f}</td></tr>
                            <tr><td style='color:{MUTED};'>Outliers</td> <td style='text-align:right;color:{out_color};font-weight:700;'>{s["outliers"]} ({s["out_pct"]:.1f}%)</td></tr>
                          </table>
                          <div style='margin-top:8px;padding-top:8px;border-top:1px solid {BORDER};
                                      font-size:0.66rem;color:{MUTED};line-height:1.5;'>
                            📖 {s["interp"]}
                          </div>
                        </div>""", unsafe_allow_html=True)

                # Also provide a sortable summary table
                with st.expander("📋 Summary Table (all columns)", expanded=False):
                    summary_df = pd.DataFrame([{
                        "Column":    s["col"],
                        "Mean":      round(s["mean"], 3),
                        "Median":    round(s["median"], 3),
                        "Std":       round(s["std"], 3),
                        "Skewness":  round(s["skew"], 3),
                        "Skew Type": s["skew_lbl"],
                        "Outliers":  s["outliers"],
                        "Out %":     round(s["out_pct"], 2),
                    } for s in stats])
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div style='text-align:center;padding:40px 0 16px;font-family:Space Mono,monospace;
            font-size:0.62rem;letter-spacing:2px;color:{BORDER};'>
  DESIGNED &amp; DEVELOPED BY
  <span style='background:linear-gradient(135deg,{A1},{A2});
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               font-weight:700;'>SHIV</span>
  · MODELPILOT 2025
</div>
""", unsafe_allow_html=True)
