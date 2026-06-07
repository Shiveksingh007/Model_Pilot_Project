"""
EDA helpers: numerical distributions, categorical bars,
correlation heatmap, pair plot, outlier box plots.
All return matplotlib figures — caller does st.pyplot(fig).
"""
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def _fig(rows, cols, h_per_row=4.5, w=16, bg="#0b0e14", plot_bg="#131720"):
    fig, axes = plt.subplots(rows, cols, figsize=(w, rows * h_per_row))
    fig.patch.set_facecolor(bg)
    axes_flat = np.array(axes).flatten()
    for ax in axes_flat:
        ax.set_facecolor(plot_bg)
    return fig, axes_flat


def num_distributions(df: pd.DataFrame, t: dict):
    num_df  = df.select_dtypes("number")
    cols_p  = [c for c in num_df.columns if num_df[c].nunique() <= 2000]
    if not cols_p:
        return None
    PAL   = [t["A1"], t["A2"], t["A3"], "#fbbf24", "#38bdf8", "#a3e635", "#fb923c", "#e879f9"]
    fixed = 3
    rows  = math.ceil(len(cols_p) / fixed)
    fig, axes = _fig(rows, fixed, bg=t["PLOT_FG"], plot_bg=t["PLOT_BG"])
    for i, col in enumerate(cols_p):
        ax    = axes[i]
        color = PAL[i % len(PAL)]
        sns.histplot(num_df[col].dropna(), bins=40, kde=True,
                     color=color, ax=ax, alpha=0.75,
                     line_kws={"linewidth": 2, "color": color})
        ax.axvline(num_df[col].mean(),    color=t["A3"],      ls="--", lw=1, alpha=0.8)
        ax.axvline(num_df[col].median(),  color="#fbbf24",    ls=":",  lw=1, alpha=0.8)
        ax.set_title(col, color=t["TEXT"], fontsize=9, fontweight="bold")
        ax.set_xlabel(""); ax.tick_params(labelsize=7)
    for j in range(len(cols_p), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    return fig


def cat_bars(df: pd.DataFrame, t: dict):
    cat_df = df.select_dtypes("object")
    if cat_df.empty:
        return None
    PALS  = ["Blues_r","Purples_r","Greens_r","Oranges_r","Reds_r","YlOrBr_r"]
    fixed = 3
    rows  = math.ceil(len(cat_df.columns) / fixed)
    fig, axes = _fig(rows, fixed, bg=t["PLOT_FG"], plot_bg=t["PLOT_BG"])
    for i, col in enumerate(cat_df.columns):
        ax     = axes[i]
        series = cat_df[col].value_counts().head(12)
        x_lbl  = [str(n)[:22] for n in series.index]
        sns.barplot(x=x_lbl, y=series.values, ax=ax,
                    palette=sns.color_palette(PALS[i % len(PALS)], len(series)))
        for container in ax.containers:
            ax.bar_label(container, fontsize=7, color=t["TEXT"], padding=2)
        ax.set_title(col, color=t["TEXT"], fontsize=9, fontweight="bold")
        ax.set_xlabel(""); ax.tick_params(axis="x", rotation=25, labelsize=7)
    for j in range(len(cat_df.columns), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    return fig


def corr_heatmap(df: pd.DataFrame, t: dict):
    num_df = df.select_dtypes("number")
    if num_df.shape[1] < 2:
        return None
    corr = num_df.corr()
    sz   = min(16, max(8, num_df.shape[1] * 0.9))
    fig, ax = plt.subplots(figsize=(sz, sz * 0.85))
    fig.patch.set_facecolor(t["PLOT_FG"])
    ax.set_facecolor(t["PLOT_BG"])
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax,
                cmap="coolwarm", center=0, annot_kws={"size": 7},
                linewidths=0.5, cbar_kws={"shrink": 0.7})
    ax.set_title("Feature Correlation Matrix", color=t["TEXT"],
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def pair_plot(df: pd.DataFrame, sel_cols: list, t: dict):
    sample = df[sel_cols].sample(min(300, len(df)))
    g = sns.pairplot(sample, corner=True, diag_kind="hist",
                     plot_kws={"alpha": 0.4, "color": t["A1"]},
                     diag_kws={"color": t["A2"]})
    g.figure.patch.set_facecolor(t["PLOT_FG"])
    for ax in g.axes.flatten():
        if ax:
            ax.set_facecolor(t["PLOT_BG"])
    return g.figure


def outlier_boxes(df: pd.DataFrame, cols: list, t: dict):
    fixed = 3
    rows  = math.ceil(len(cols) / fixed)
    fig, axes = _fig(rows, fixed, h_per_row=4, bg=t["PLOT_FG"], plot_bg=t["PLOT_BG"])
    for i, col in enumerate(cols):
        ax   = axes[i]
        data = df[col].dropna()
        bp   = ax.boxplot(data, patch_artist=True,
                          boxprops=dict(facecolor=t["A2"] + "55", color=t["A2"]),
                          medianprops=dict(color=t["A1"], linewidth=2),
                          whiskerprops=dict(color=t["MUTED"]),
                          capprops=dict(color=t["MUTED"]),
                          flierprops=dict(markerfacecolor=t["A3"], markersize=4, alpha=0.6))
        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR    = Q3 - Q1
        n_out  = int(((data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)).sum())
        ax.set_title(f"{col}\n({n_out} outliers)", color=t["TEXT"],
                     fontsize=8, fontweight="bold")
    for j in range(len(cols), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    return fig
