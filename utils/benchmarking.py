"""
ML Benchmarking: model registry, cross-val benchmark, leaderboard, prediction.
Fixes: negative prediction for classification, nil confidence.
"""
import time
import numpy as np
import pandas as pd
import streamlit as st


def get_models(prob_type: str = "classification") -> list:
    from sklearn.linear_model import (LogisticRegression, LinearRegression,
                                       Ridge, Lasso)
    from sklearn.svm import SVC, SVR
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import (
        RandomForestClassifier, RandomForestRegressor,
        GradientBoostingClassifier, GradientBoostingRegressor,
        AdaBoostClassifier, AdaBoostRegressor,
        ExtraTreesClassifier, ExtraTreesRegressor,
    )
    from sklearn.naive_bayes import GaussianNB, BernoulliNB

    clf = [LogisticRegression, SVC, KNeighborsClassifier,
           DecisionTreeClassifier, RandomForestClassifier,
           ExtraTreesClassifier, GradientBoostingClassifier,
           AdaBoostClassifier, GaussianNB, BernoulliNB]
    reg = [LinearRegression, Ridge, Lasso, SVR,
           KNeighborsRegressor, DecisionTreeRegressor,
           RandomForestRegressor, ExtraTreesRegressor,
           GradientBoostingRegressor, AdaBoostRegressor]

    for pkg, cls_c, cls_r in [
        ("lightgbm", "LGBMClassifier", "LGBMRegressor"),
        ("xgboost",  "XGBClassifier",  "XGBRegressor"),
    ]:
        try:
            mod = __import__(pkg)
            clf.append(getattr(mod, cls_c))
            reg.append(getattr(mod, cls_r))
        except Exception:
            pass

    return clf if prob_type == "classification" else reg


def _make_model(MC, prob_type):
    name   = MC.__name__
    kwargs = {}
    if name.startswith("LGBM"):       kwargs["verbose"]   = -1
    if name == "SVC":
        kwargs["kernel"]      = "linear"
        kwargs["probability"] = True      # ← enables predict_proba for SVC
    if name.startswith("XGB"):        kwargs["verbosity"] = 0
    if name == "LogisticRegression":  kwargs["max_iter"]  = 500
    if name == "BernoulliNB":         kwargs["binarize"]  = 0.0
    return MC(**kwargs)


def _coerce_y_for_classification(y):
    """
    If the user picked classification but the target was scaled to floats
    (e.g. StandardScaler on a 3-class label → -0.715, 0.533, 1.782),
    convert back to integer class labels 0, 1, 2, ...
    """
    y_arr = np.array(y)
    unique = np.unique(y_arr)
    # If values are floats but there are very few unique values, treat as class labels
    if y_arr.dtype.kind == 'f' and len(unique) <= 50:
        mapping = {v: i for i, v in enumerate(unique)}
        return np.array([mapping[v] for v in y_arr])
    return y_arr


def run_benchmark(X, y, prob_type: str = "classification", cv: int = 5) -> tuple:
    """
    Returns (results_df, failed_list).
    results_df columns: Rank, Model, Performance (%), CV Score, CV Std, Train Time (s)
    """
    from sklearn.model_selection import cross_val_score

    # Fix: if classification is selected but target looks like scaled floats, coerce it
    if prob_type == "classification":
        y = _coerce_y_for_classification(y)

    models  = get_models(prob_type)
    results = []
    failed  = []
    n       = len(models)
    bar     = st.progress(0, text="Initialising…")

    for idx, MC in enumerate(models):
        name = MC.__name__
        bar.progress((idx + 1) / n, text=f"⚡ Training {name}…")
        try:
            m       = _make_model(MC, prob_type)
            t0      = time.time()
            scores  = cross_val_score(m, X, y, cv=cv, n_jobs=-1)
            elapsed = round(time.time() - t0, 2)
            cv_mean = float(scores.mean())
            results.append({
                "Model":            name,
                "Performance (%)":  round(cv_mean * 100, 2),
                "CV Score":         round(cv_mean, 4),
                "CV Std":           round(float(scores.std()), 4),
                "Train Time (s)":   elapsed,
            })
        except Exception as e:
            failed.append({"Model": name, "Reason": str(e)})

    bar.empty()

    if not results:
        return pd.DataFrame(), failed

    df_res = (pd.DataFrame(results)
                .sort_values("CV Score", ascending=False)
                .reset_index(drop=True))
    df_res.insert(0, "Rank", range(1, len(df_res) + 1))
    return df_res, failed


def get_holdout_score(X, y, results_df: pd.DataFrame,
                      prob_type: str, test_size: float = 0.2):
    from sklearn.model_selection import train_test_split
    if results_df.empty:
        return None, None
    if prob_type == "classification":
        y = _coerce_y_for_classification(y)
    best_name = results_df.iloc[0]["Model"]
    models    = get_models(prob_type)
    MC        = next((m for m in models if m.__name__ == best_name), None)
    if MC is None:
        return None, None
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
        m = _make_model(MC, prob_type)
        m.fit(X_tr, y_tr)
        score = float(m.score(X_te, y_te))
        return round(score, 4), round(score * 100, 2)
    except Exception:
        return None, None


def train_and_predict(X, y, model_name: str, prob_type: str, row: np.ndarray):
    """
    Train model_name on full X,y and predict row.
    Returns (prediction, confidence_dict_or_float_or_None, model_instance).

    Fixes:
    - Classification always returns a class label (no negatives for classes)
    - Confidence is always a valid probability between 0-1
    - Regression returns numeric value (may be negative — that's valid)
    """
    models = get_models(prob_type)
    MC     = next((m for m in models if m.__name__ == model_name), None)
    if MC is None:
        raise ValueError(f"Model '{model_name}' not found.")

    # Validate inputs
    X_arr = np.array(X)
    y_arr = np.array(y)
    row   = np.array(row).reshape(1, -1)

    # Check for NaN/inf
    if np.any(~np.isfinite(X_arr)):
        # Replace inf and NaN with column medians
        col_medians = np.nanmedian(X_arr, axis=0)
        for j in range(X_arr.shape[1]):
            mask = ~np.isfinite(X_arr[:, j])
            X_arr[mask, j] = col_medians[j]
    if np.any(~np.isfinite(row)):
        col_medians = np.nanmedian(X_arr, axis=0)
        for j in range(row.shape[1]):
            if not np.isfinite(row[0, j]):
                row[0, j] = col_medians[j]

    # Coerce y for classification (handles scaled float targets)
    if prob_type == "classification":
        y_arr = _coerce_y_for_classification(y_arr)

    m = _make_model(MC, prob_type)
    m.fit(X_arr, y_arr)

    raw_pred = m.predict(row)[0]

    if prob_type == "classification":
        # Always return original class label (no negative coercion for labels)
        pred = raw_pred
        prob = None

        # Try predict_proba first
        if hasattr(m, "predict_proba"):
            try:
                proba = m.predict_proba(row)[0]
                # Clip to valid range and renormalise
                proba = np.clip(proba, 0, 1)
                total = proba.sum()
                if total > 0:
                    proba = proba / total
                classes = m.classes_.tolist() if hasattr(m, "classes_") else list(range(len(proba)))
                prob = {str(c): round(float(p), 4) for c, p in zip(classes, proba)}
            except Exception:
                prob = None

        # Fallback: decision function → softmax
        if prob is None and hasattr(m, "decision_function"):
            try:
                df_scores = m.decision_function(row)[0]
                if np.ndim(df_scores) == 0:  # binary
                    p1 = float(1 / (1 + np.exp(-df_scores)))
                    p0 = 1 - p1
                    classes = m.classes_.tolist() if hasattr(m, "classes_") else [0, 1]
                    prob = {str(classes[0]): round(p0, 4), str(classes[1]): round(p1, 4)}
                else:
                    e_x = np.exp(df_scores - df_scores.max())
                    proba = e_x / e_x.sum()
                    classes = m.classes_.tolist() if hasattr(m, "classes_") else list(range(len(proba)))
                    prob = {str(c): round(float(p), 4) for c, p in zip(classes, proba)}
            except Exception:
                prob = None

        # Last resort: assign 1.0 to predicted class
        if prob is None:
            classes = m.classes_.tolist() if hasattr(m, "classes_") else list(y_arr)
            classes = list(dict.fromkeys([str(c) for c in classes]))
            prob = {c: (1.0 if c == str(pred) else 0.0) for c in classes}

        return pred, prob, m

    else:  # regression
        pred = float(raw_pred)
        # Confidence for regression: percentage explained vs target std
        # (not probability — we return None so UI shows N/A)
        return pred, None, m
