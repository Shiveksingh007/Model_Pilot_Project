"""
Preprocessing utilities: load, clean, encode, scale.
Supports file upload, Kaggle, GitHub raw URLs, Google Sheets.
"""
import os, re, io
import pandas as pd
import numpy as np


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_from_file(path) -> pd.DataFrame:
    encodings = ["utf-8","utf-8-sig","cp1252","latin1","ISO-8859-1","utf-16"]
    name = path.name if hasattr(path, "name") else str(path)
    ext  = name.split(".")[-1].lower()
    for enc in encodings:
        try:
            if ext == "csv":             return pd.read_csv(path, encoding=enc)
            elif ext in ["xlsx","xls"]: return pd.read_excel(path)
            elif ext == "json":         return pd.read_json(path)
            elif ext == "xml":          return pd.read_xml(path)
        except Exception:
            continue
    return pd.DataFrame()


def _detect_url_type(url: str) -> str:
    """Return 'kaggle', 'github', 'gsheet', or 'raw'."""
    if "kaggle.com/datasets" in url:
        return "kaggle"
    if "github.com" in url and "/blob/" in url:
        return "github"
    if "raw.githubusercontent.com" in url:
        return "github_raw"
    if "docs.google.com/spreadsheets" in url or "sheets.google.com" in url:
        return "gsheet"
    return "raw"


def _github_to_raw(url: str) -> str:
    """Convert github.com blob URL → raw.githubusercontent.com URL."""
    url = url.replace("github.com", "raw.githubusercontent.com")
    url = url.replace("/blob/", "/")
    return url


def _gsheet_to_csv(url: str) -> str:
    """Convert Google Sheets share/edit URL → CSV export URL."""
    # extract spreadsheet ID
    m = re.search(r"/spreadsheets/d/([a-zA-Z0-9_-]+)", url)
    if not m:
        raise ValueError("Could not extract Google Sheet ID from URL.")
    sheet_id = m.group(1)
    # extract gid if present
    gid_m = re.search(r"[#&?]gid=(\d+)", url)
    gid   = gid_m.group(1) if gid_m else "0"
    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"


def load_from_url(url: str):
    """
    Universal URL loader supporting:
      - Kaggle dataset URLs
      - GitHub file URLs (blob or raw)
      - Google Sheets URLs
      - Any direct CSV/JSON/Excel URL
    Returns (DataFrame, message_str).
    """
    url = url.strip()
    kind = _detect_url_type(url)

    try:
        import requests

        if kind == "kaggle":
            return load_from_kaggle_url(url)

        elif kind == "github":
            raw_url = _github_to_raw(url)
            return _load_raw_url(raw_url, source_label="GitHub")

        elif kind == "github_raw":
            return _load_raw_url(url, source_label="GitHub (raw)")

        elif kind == "gsheet":
            csv_url = _gsheet_to_csv(url)
            r = requests.get(csv_url, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            if df.empty:
                return pd.DataFrame(), "❌ Google Sheet returned empty data. Check sharing permissions."
            return df, f"✅ Loaded Google Sheet — {df.shape[0]:,} rows × {df.shape[1]} cols"

        else:  # raw / direct URL
            return _load_raw_url(url, source_label="URL")

    except ImportError:
        return pd.DataFrame(), "❌ `requests` not installed. Run: pip install requests"
    except Exception as e:
        return pd.DataFrame(), f"❌ Failed to load URL: {e}"


def _load_raw_url(url: str, source_label: str = "URL"):
    """Download a raw file URL and parse it based on extension."""
    import requests
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    content = r.content
    lower   = url.lower().split("?")[0]

    if lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
    elif lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(content))
    elif lower.endswith(".json"):
        df = pd.read_json(io.BytesIO(content))
    elif lower.endswith(".parquet"):
        df = pd.read_parquet(io.BytesIO(content))
    else:
        # Try CSV first (most common)
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception:
            try:
                df = pd.read_json(io.BytesIO(content))
            except Exception:
                raise ValueError("Could not parse file. Supported: CSV, Excel, JSON, Parquet.")

    if df.empty:
        return pd.DataFrame(), f"❌ {source_label} loaded but dataset is empty."
    return df, f"✅ Loaded from {source_label} — {df.shape[0]:,} rows × {df.shape[1]} cols"


def load_from_kaggle_url(url: str):
    """Returns (DataFrame, message_str)."""
    try:
        import kagglehub
        m = re.search(r"kaggle\.com/datasets/([^/]+/[^/?#]+)", url)
        if not m:
            return pd.DataFrame(), "❌ Bad Kaggle URL. Expected: kaggle.com/datasets/owner/dataset"
        slug = m.group(1)
        path = kagglehub.dataset_download(slug)
        for root, _, files in os.walk(path):
            for f in sorted(files):
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f))
                    return df, f"✅ Kaggle: {f} — {df.shape[0]:,} rows × {df.shape[1]} cols"
        for root, _, files in os.walk(path):
            for f in sorted(files):
                if f.endswith((".xlsx", ".xls")):
                    df = pd.read_excel(os.path.join(root, f))
                    return df, f"✅ Kaggle: {f} — {df.shape[0]:,} rows × {df.shape[1]} cols"
        return pd.DataFrame(), "❌ No CSV/Excel found in Kaggle dataset."
    except ImportError:
        return pd.DataFrame(), "❌ kagglehub not installed. Run: pip install kagglehub"
    except Exception as e:
        return pd.DataFrame(), f"❌ Kaggle error: {e}"


# ── Analysis helpers ───────────────────────────────────────────────────────────

def health_score(df: pd.DataFrame) -> dict:
    """
    Compute a 0-100 dataset health score with per-issue breakdown.
    Returns dict with keys: score, issues, recommendations, details.
    """
    score   = 100
    issues  = []
    recs    = []
    details = {}

    # Missing values
    miss_pct = df.isna().mean().mean() * 100
    details["missing_pct"] = round(miss_pct, 2)
    high_miss_cols = df.columns[df.isna().mean() > 0.5].tolist()
    if miss_pct > 30:
        score -= 25; issues.append(f"{miss_pct:.1f}% overall missing values")
        recs.append("Handle missing values in Preprocessing")
    elif miss_pct > 10:
        score -= 12; issues.append(f"{miss_pct:.1f}% overall missing values")
        recs.append("Fill or drop missing values")
    elif miss_pct > 0:
        score -= 5; issues.append(f"{miss_pct:.1f}% missing values (minor)")
        recs.append("Consider filling remaining NaN values")
    if high_miss_cols:
        issues.append(f"{len(high_miss_cols)} column(s) >50% missing: {high_miss_cols[:3]}")
        recs.append(f"Drop high-missing columns: {high_miss_cols[:3]}")

    # Duplicates
    dup_n = int(df.duplicated().sum())
    details["duplicates"] = dup_n
    if dup_n > 0:
        pct = dup_n / len(df) * 100
        score -= min(15, int(pct))
        issues.append(f"{dup_n} duplicate rows ({pct:.1f}%)")
        recs.append("Remove duplicate rows in Preprocessing")

    # Constant columns
    const_cols = [c for c in df.columns if df[c].nunique() <= 1]
    details["constant_cols"] = const_cols
    if const_cols:
        score -= min(20, 5 * len(const_cols))
        issues.append(f"{len(const_cols)} constant column(s): {const_cols[:3]}")
        recs.append(f"Drop constant columns: {const_cols[:3]}")

    # High cardinality
    cat_cols = df.select_dtypes("object").columns
    hc_cols  = [c for c in cat_cols if df[c].nunique() > 50]
    details["high_cardinality"] = hc_cols
    if hc_cols:
        score -= 5
        issues.append(f"{len(hc_cols)} high-cardinality text column(s): {hc_cols[:3]}")
        recs.append("Consider dropping or hashing high-cardinality columns")

    # High correlation
    num_df = df.select_dtypes("number")
    if num_df.shape[1] >= 2:
        corr   = num_df.corr().abs()
        mask   = np.triu(np.ones_like(corr, dtype=bool))
        high_c = corr.where(~mask).stack()
        high_c = high_c[high_c > 0.95]
        details["high_corr_pairs"] = [(str(a), str(b)) for a, b in high_c.index[:5]]
        if len(high_c):
            score -= 5
            pairs = [f"{a}↔{b}" for a, b in high_c.index[:3]]
            issues.append(f"{len(high_c)} highly correlated pairs (r>0.95): {', '.join(pairs)}")
            recs.append("Remove one column from each correlated pair")

    # Potential ID columns
    id_cols = [c for c in df.columns
               if any(k in c.lower() for k in ["id","index","key","uuid"])
               and df[c].nunique() > 0.9 * len(df)]
    details["id_cols"] = id_cols
    if id_cols:
        score -= 5
        issues.append(f"Potential ID/key columns: {id_cols}")
        recs.append(f"Drop ID columns before training: {id_cols}")

    # Categorical not encoded
    if len(cat_cols) > 0:
        score -= 5
        recs.append("Encode categorical columns before training")

    # Scale recommendation
    if num_df.shape[1] > 1:
        recs.append("Apply feature scaling (StandardScaler recommended)")

    # Size warnings
    if len(df) < 100:
        score -= 10
        issues.append(f"Very small dataset: only {len(df)} rows")
        recs.append("Collect more data or use cross-validation carefully")
    elif len(df) < 500:
        score -= 3
        issues.append(f"Small dataset ({len(df)} rows) — models may overfit")
        recs.append("Use higher CV folds (e.g. 10-fold) to reduce variance")

    # Class imbalance (numeric target heuristic)
    potential_targets = [c for c in df.columns if "target" in c.lower() or c == df.columns[-1]]
    for tc in potential_targets[:1]:
        if df[tc].nunique() <= 20:
            vc = df[tc].value_counts(normalize=True)
            if len(vc) > 1 and vc.iloc[0] > 0.8:
                score -= 5
                issues.append(f"Possible class imbalance in '{tc}': dominant class {vc.iloc[0]*100:.0f}%")
                recs.append("Consider class_weight='balanced' or SMOTE resampling")

    score = max(0, min(100, score))
    if not issues:
        issues.append("No major issues detected ✅")
    if not recs:
        recs.append("Dataset looks clean — proceed to Preprocessing")

    return {
        "score": score,
        "issues": issues,
        "recommendations": list(dict.fromkeys(recs)),
        "details": details,
    }


def detect_problem_type(y: pd.Series) -> str:
    if y.dtype == object or y.nunique() <= 20:
        return "classification"
    return "regression"


def recommend_models(df: pd.DataFrame, prob_type: str) -> list:
    recs   = []
    num_df = df.select_dtypes("number")
    n_rows, n_cols = df.shape
    has_cat = df.select_dtypes("object").shape[1] > 0

    has_nonlinear = False
    if num_df.shape[1] >= 2:
        corr = num_df.corr().abs()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        vals = corr.where(~mask).stack()
        max_corr = vals.max() if len(vals) else 0
        has_nonlinear = max_corr < 0.7

    if prob_type == "classification":
        if n_rows > 500 and has_nonlinear:
            recs.append(("XGBoost", "Nonlinear patterns + large dataset"))
        recs.append(("RandomForest", "Handles mixed types; robust to outliers"))
        if n_rows < 5000:
            recs.append(("SVC", "Works well on smaller datasets"))
        if has_cat:
            recs.append(("LightGBM", "Native categorical support"))
    else:
        if n_rows > 500:
            recs.append(("XGBoost", "Strong on tabular regression"))
        recs.append(("GradientBoosting", "Captures complex nonlinear relationships"))
        recs.append(("Ridge", "Good baseline; handles multicollinearity"))
    return recs


# ── Preprocessing pipeline ────────────────────────────────────────────────────

def identify_nan_cols(df: pd.DataFrame, threshold: float = 0.5) -> list:
    return [c for c, v in df.isna().mean().items() if v > threshold]


def fill_na(col: pd.Series, method: str = "median") -> pd.Series:
    if pd.api.types.is_numeric_dtype(col):
        if method == "mean":   return col.fillna(col.mean())
        elif method == "zero": return col.fillna(0)
        return col.fillna(col.median())
    elif pd.api.types.is_object_dtype(col):
        m = col.mode()
        return col.fillna(m[0] if len(m) else "Unknown")
    return col


def drop_columns(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    return df.drop(cols, axis=1, errors="ignore")


def encode(df: pd.DataFrame, method: str = "le") -> pd.DataFrame:
    from sklearn.preprocessing import LabelEncoder
    tdf = df.copy()
    text_cols = tdf.select_dtypes("object").columns.tolist()
    if not text_cols:
        return tdf
    if method == "le":
        le = LabelEncoder()
        for c in text_cols:
            tdf[c] = le.fit_transform(tdf[c].astype(str))
    elif method == "ohe":
        dummies = pd.get_dummies(tdf[text_cols], dtype=int, drop_first=True)
        tdf = pd.concat([tdf.drop(text_cols, axis=1), dummies], axis=1)
    return tdf


def scale(df: pd.DataFrame, method: str = "ss",
          exclude_cols: list = None) -> pd.DataFrame:
    """
    Scale numeric columns, always excluding `exclude_cols` (e.g. the target).
    This prevents class labels from being transformed into float values like
    -0.715, 0.533, 1.781 which break all classifiers.
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    exclude_cols = exclude_cols or []
    date_cols    = [c for c in df.columns if "date" in c.lower()]
    skip         = set(date_cols) | set(exclude_cols)
    num_cols     = [c for c in df.select_dtypes("number").columns if c not in skip]
    if not num_cols:
        return df
    scalers = {"ss": StandardScaler(), "min_max": MinMaxScaler(), "robust": RobustScaler()}
    scaler  = scalers.get(method, StandardScaler())
    out     = df.copy()
    out[num_cols] = scaler.fit_transform(out[num_cols])
    return out


def run_pipeline(df: pd.DataFrame, config: dict) -> tuple:
    """
    Full preprocessing pipeline.
    config keys:
      drop_cols, drop_constant, miss_threshold, fill_method,
      drop_dupes, drop_outliers, enc_method, scale_method,
      target_col  ← NEW: column to protect from scaling/outlier-drop
    """
    proc       = df.copy()
    log        = []
    target_col = config.get("target_col")   # may be None if not set yet

    if config.get("drop_cols"):
        # Never drop the target col even if user accidentally selected it
        safe_drop = [c for c in config["drop_cols"] if c != target_col]
        if safe_drop:
            proc = drop_columns(proc, safe_drop)
            log.append(f"Dropped columns: {safe_drop}")

    if config.get("drop_constant", False):
        const = [c for c in proc.columns
                 if proc[c].nunique() <= 1 and c != target_col]
        if const:
            proc = drop_columns(proc, const)
            log.append(f"Dropped constant columns: {const}")

    thresh = config.get("miss_threshold", 0.5)
    bad    = [c for c in identify_nan_cols(proc, thresh) if c != target_col]
    if bad:
        proc = drop_columns(proc, bad)
        log.append(f"Dropped high-missing columns (>{thresh*100:.0f}%): {bad}")

    method = config.get("fill_method", "median")
    for c in proc.columns:
        if proc[c].isna().any():
            proc[c] = fill_na(proc[c], method)
    log.append(f"Filled remaining NaN with: {method}")

    if config.get("drop_dupes", True):
        before = len(proc)
        proc.drop_duplicates(inplace=True)
        removed = before - len(proc)
        if removed:
            log.append(f"Removed {removed} duplicate rows")

    if config.get("drop_outliers", False):
        before = len(proc)
        # Only clip feature columns, not the target
        for c in proc.select_dtypes("number").columns:
            if c == target_col:
                continue
            Q1, Q3 = proc[c].quantile(0.25), proc[c].quantile(0.75)
            IQR    = Q3 - Q1
            proc   = proc[(proc[c] >= Q1 - 3 * IQR) & (proc[c] <= Q3 + 3 * IQR)]
        log.append(f"Removed {before - len(proc)} outlier rows (IQR ×3)")

    enc_method = config.get("enc_method")
    if enc_method and enc_method != "none":
        proc = encode(proc, method=enc_method)
        log.append(f"Encoded categorical columns with: {enc_method}")

    scale_method = config.get("scale_method")
    if scale_method and scale_method != "none":
        # ⚠️ CRITICAL: exclude target column so class labels are never scaled
        proc = scale(proc, method=scale_method,
                     exclude_cols=[target_col] if target_col else [])
        protected = f" (protected: '{target_col}')" if target_col else ""
        log.append(f"Scaled features with: {scale_method}{protected}")

    date_cols = [c for c in proc.columns if "date" in c.lower() and proc[c].dtype == object]
    if date_cols:
        proc = drop_columns(proc, date_cols)
        log.append(f"Dropped unprocessable datetime columns: {date_cols}")

    proc.reset_index(drop=True, inplace=True)
    return proc, log


def validate_for_training(X: pd.DataFrame, y: pd.Series) -> list:
    errors = []
    nan_cols = X.columns[X.isna().any()].tolist()
    if nan_cols:
        errors.append(f"Features still contain NaN in: {nan_cols}")
    if y.isna().any():
        errors.append(f"Target column has {int(y.isna().sum())} NaN values")
    if y.nunique() < 2:
        errors.append(f"Target has only {y.nunique()} unique value — need ≥ 2")
    obj_cols = X.select_dtypes("object").columns.tolist()
    if obj_cols:
        errors.append(f"Non-numeric columns remain in features: {obj_cols}")
    if len(X) < 10:
        errors.append(f"Only {len(X)} rows — too few to train reliably")
    return errors
