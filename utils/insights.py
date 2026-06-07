"""
Automated insights: target analysis, feature importance, skewness, imbalance.
Column statistics now show meaningful interpretations.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_insights(df: pd.DataFrame, target_col: str = None) -> list:
    """Returns list of (color_key, icon, message) tuples."""
    insights = []
    num_df   = df.select_dtypes("number")
    cat_df   = df.select_dtypes("object")

    # Dataset size
    if len(df) < 500:
        insights.append(("A3", "📉", f"Small dataset ({len(df)} rows). Use high CV folds; models may overfit."))
    elif len(df) > 50_000:
        insights.append(("A1", "🚀", f"Large dataset ({len(df):,} rows) — great for training complex models."))
    else:
        insights.append(("A1", "📊", f"Dataset has {len(df):,} rows and {df.shape[1]} columns — reasonable size for ML."))

    # Missing
    miss = df.isna().mean().mean() * 100
    if miss > 10:
        insights.append(("A3", "⚠️", f"High missing rate: {miss:.1f}% — aggressive imputation or column dropping needed."))
    elif miss > 0:
        insights.append(("A2", "💧", f"Minor missing data: {miss:.1f}% — median/mode fill is recommended."))
    else:
        insights.append(("A1", "✅", "No missing values detected — data is complete."))

    # Duplicates
    dup = int(df.duplicated().sum())
    if dup > 0:
        insights.append(("A2", "♻️", f"{dup} duplicate rows ({dup/len(df)*100:.1f}%) — remove before training to avoid data leakage."))

    # Correlation between features
    if num_df.shape[1] >= 2:
        corr = num_df.corr().abs()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        high = corr.where(~mask).stack()
        high = high[high > 0.85]
        if len(high):
            pairs = ", ".join([f"{a}↔{b}" for a, b in high.index[:3]])
            insights.append(("A1", "🔗", f"{len(high)} highly correlated pair(s) (r>0.85): {pairs}. Remove one to reduce redundancy."))
        else:
            insights.append(("A1", "📐", "No highly correlated feature pairs — good feature independence."))

    # Target analysis
    if target_col and target_col in df.columns:
        vc = df[target_col].value_counts(normalize=True)
        if df[target_col].nunique() <= 20:  # classification
            if len(vc) > 1 and vc.iloc[0] > 0.80:
                insights.append(("A3", "⚖️", f"Class imbalance: dominant class is {vc.iloc[0]*100:.1f}% of data. Use class_weight='balanced' or SMOTE."))
            else:
                insights.append(("A1", "⚖️", f"Classes are reasonably balanced (dominant class: {vc.iloc[0]*100:.1f}%)."))
        else:  # regression
            skew_t = df[target_col].skew()
            if abs(skew_t) > 2:
                insights.append(("A2", "📐", f"Target '{target_col}' is heavily skewed (skew={skew_t:.2f}). Consider log-transform for better model fit."))

        # Strongest predictor
        if target_col in num_df.columns:
            corr_with_target = num_df.corr()[target_col].drop(target_col, errors="ignore").abs()
            if len(corr_with_target):
                top_feat = corr_with_target.idxmax()
                top_r    = corr_with_target.max()
                if top_r > 0.5:
                    insights.append(("A1", "🎯", f"Strongest predictor: '{top_feat}' (r={top_r:.2f}) — high linear correlation with target."))
                elif top_r > 0.3:
                    insights.append(("A2", "🎯", f"Moderate linear relationship: '{top_feat}' (r={top_r:.2f}). Nonlinear models may perform better."))
                else:
                    insights.append(("MUTED", "🎯", f"Weak linear correlations with target (max r={top_r:.2f}). Try tree-based or nonlinear models."))

    # Skewness
    skewed = [(c, round(num_df[c].skew(), 2)) for c in num_df.columns if abs(num_df[c].skew()) > 2]
    if skewed:
        top_sk = sorted(skewed, key=lambda x: abs(x[1]), reverse=True)[:3]
        names  = [c for c,_ in top_sk]
        insights.append(("MUTED", "📐", f"{len(skewed)} heavily skewed feature(s): {names}. Log or Box-Cox transform may help."))

    # High cardinality
    hc = [c for c in cat_df.columns if df[c].nunique() > 50]
    if hc:
        insights.append(("A2", "🃏", f"High-cardinality columns: {hc[:3]} (>50 unique). These may hurt model performance — consider hashing."))

    # Near-zero variance features
    if num_df.shape[1] > 0:
        low_var = [c for c in num_df.columns if num_df[c].std() < 1e-6]
        if low_var:
            insights.append(("A3", "📌", f"{len(low_var)} near-zero variance feature(s): {low_var[:3]}. Drop them — they carry no signal."))

    if not insights:
        insights.append(("A1", "✅", "Dataset looks clean! No major issues detected. Ready to train."))

    return insights


def _interpret_skew(skew: float) -> str:
    if abs(skew) < 0.5:   return "approximately symmetric"
    if abs(skew) < 1.0:   return "moderately skewed"
    if abs(skew) < 2.0:   return "highly skewed"
    return "extremely skewed"


def _interpret_cv(cv: float) -> str:
    """Coefficient of variation interpretation."""
    if cv < 0.1:   return "very low spread"
    if cv < 0.3:   return "moderate spread"
    if cv < 0.5:   return "high spread"
    return "very high spread"


def get_column_stats(df: pd.DataFrame) -> list:
    """
    Returns a list of dicts with rich statistics + plain-English interpretations
    for each numeric column.
    """
    num_df = df.select_dtypes("number")
    stats  = []
    for col in num_df.columns:
        s    = num_df[col].dropna()
        mean = s.mean()
        med  = s.median()
        std  = s.std()
        mn   = s.min()
        mx   = s.max()
        skew = s.skew()
        kurt = s.kurt()

        # Coefficient of variation (relative spread)
        cv = (std / abs(mean)) if mean != 0 else float("nan")

        Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
        IQR    = Q3 - Q1
        n_out  = int(((s < Q1 - 1.5 * IQR) | (s > Q3 + 1.5 * IQR)).sum())
        out_pct = n_out / len(s) * 100 if len(s) > 0 else 0

        # Plain-English summary
        mean_vs_med = ""
        if abs(mean - med) > 0.1 * abs(std + 1e-9):
            if mean > med:
                mean_vs_med = "Right-skewed (mean pulled up by high values)"
            else:
                mean_vs_med = "Left-skewed (mean pulled down by low values)"
        else:
            mean_vs_med = "Symmetric distribution"

        interpretation = f"{mean_vs_med}. "
        interpretation += f"Spread is {_interpret_cv(cv) if np.isfinite(cv) else 'undefined'}. "
        if n_out > 0:
            interpretation += f"{n_out} outlier(s) ({out_pct:.1f}%) detected."
        else:
            interpretation += "No outliers detected."

        stats.append({
            "col":      col,
            "mean":     mean,
            "median":   med,
            "std":      std,
            "min":      mn,
            "max":      mx,
            "skew":     skew,
            "kurt":     kurt,
            "cv":       cv,
            "Q1":       Q1,
            "Q3":       Q3,
            "IQR":      IQR,
            "outliers": n_out,
            "out_pct":  out_pct,
            "interp":   interpretation,
            "skew_lbl": _interpret_skew(skew),
        })
    return stats


def feature_importance_plot(X: pd.DataFrame, y: pd.Series,
                              prob_type: str, t: dict):
    """Train RandomForest and return (fig, importance_series)."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    RFC = RandomForestClassifier if prob_type == "classification" else RandomForestRegressor
    rf  = RFC(n_estimators=150, random_state=42)
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    top = imp.head(20)

    fig, ax = plt.subplots(figsize=(9, max(4, len(top) * 0.45)))
    fig.patch.set_facecolor(t["PLOT_FG"])
    ax.set_facecolor(t["PLOT_BG"])
    colors = [t["A1"] if i < 3 else t["A2"] if i < 8 else t["MUTED"]
              for i in range(len(top))]
    bars = ax.barh(top.index[::-1], top.values[::-1],
                   color=colors[::-1], alpha=0.85, height=0.6)
    ax.bar_label(bars, labels=[f" {v:.3f}" for v in top.values[::-1]],
                 padding=2, color=t["TEXT"], fontsize=8)
    ax.set_title("Feature Importances (Random Forest, top 20)",
                 color=t["TEXT"], fontsize=11, fontweight="bold")
    ax.set_xlabel("Importance Score", color=t["MUTED"], fontsize=9)
    plt.tight_layout()
    return fig, imp
