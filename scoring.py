import json
import os
from datetime import date, datetime
import joblib
import numpy as np
import pandas as pd
import shap

DEFAULT_CUTOFF_DATE = date(2020, 12, 31)
MODEL_PATH = "best_model.pkl"

SEVERITY_MAP = {
    "Criminal Case": 1.0,
    "Writ Petition": 0.8,
    "Family Dispute": 0.6,
    "Civil Suit": 0.5,
    "Motor Accident Claim": 0.4,
}

COLUMN_ALIASES = {
    "state_name": "state",
    "dist_name": "district",
    "district_name": "district",
    "type_name": "case_type",
    "filing_date": "date_of_filing",
    "decision_date": "date_of_decision",
    "court": "court_no",
}

REQUIRED_COLUMNS = ["state", "district", "court_no", "case_type", "date_of_filing"]
MODEL_FEATURE_COLUMNS = [
    "state",
    "district",
    "court_no",
    "case_type",
    "act",
    "section",
    "filing_year",
    "filing_month",
]


def load_model(model_path=MODEL_PATH):
    """Load the trained scikit-learn pipeline."""
    return joblib.load(model_path)


def classify_fast_track(row):
    """Determine statutory / policy fast-track status and human-readable reason."""
    if bool(row.get("statutory_fast_track", False)):
        reason = str(row.get("fast_track_reason") or "").strip()
        return True, reason if reason and reason != "None" else "Statutory / Senior citizen priority"

    act_str = str(row.get("act", "")).strip().lower()
    type_str = str(row.get("case_type", "")).strip().lower()
    sec_str = str(row.get("section", "")).strip()

    if "pocso" in act_str or "pocso" in type_str:
        return True, "POCSO Act timeline"
    if "undertrial" in type_str or "bail" in type_str:
        return True, "Undertrial detention"
    if "senior citizen" in type_str or "senior citizen" in act_str:
        return True, "Senior citizen priority"

    if act_str == "ipc":
        sec_num = None
        if sec_str.lower().startswith("sec_"):
            try:
                sec_num = int(sec_str.split("_", 1)[1])
            except ValueError:
                sec_num = None
        elif sec_str.isdigit():
            sec_num = int(sec_str)
        if sec_num is not None and 300 <= sec_num <= 376:
            return True, f"Serious IPC offense ({sec_str})"

    if type_str == "family dispute" and act_str == "hindu marriage act":
        return True, "Family / Matrimonial priority"

    return False, None


def _severity_for_case_type(case_type):
    if case_type in SEVERITY_MAP:
        return SEVERITY_MAP[case_type]
    lowered = str(case_type).strip().lower()
    for k, v in SEVERITY_MAP.items():
        if k.lower() == lowered:
            return v
    if any(tok in lowered for tok in ("pocso", "undertrial", "bail", "criminal")):
        return 1.0
    if "writ" in lowered or "constitutional" in lowered:
        return 0.8
    if "family" in lowered or "matrimonial" in lowered:
        return 0.6
    if "motor" in lowered or "accident" in lowered:
        return 0.4
    return 0.5


def normalize_and_prepare_cases(raw_df, reference_date=None):
    """
    Validate, normalize, filter to pending cases, and engineer date features.

    Returns (prepared_df, summary_dict).
    Raises ValueError if required columns are missing or no valid pending cases remain.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("The uploaded dataset is empty.")

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if low in COLUMN_ALIASES and COLUMN_ALIASES[low] not in df.columns:
            rename_map[col] = COLUMN_ALIASES[low]
        elif low in ("state", "district", "court_no", "case_type", "act", "section", "date_of_filing", "date_of_decision", "case_id"):
            if col != low:
                rename_map[col] = low
    if rename_map:
        df = df.rename(columns=rename_map)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)} (plus optional act, section, date_of_decision, case_id)."
        )

    total_rows = len(df)
    decided_rows = 0

    if "date_of_decision" in df.columns:
        decision_series = df["date_of_decision"].astype(str).str.strip()
        is_pending = df["date_of_decision"].isna() | (decision_series == "") | (decision_series.str.lower() == "nan")
        decided_rows = int((~is_pending).sum())
        df = df[is_pending].copy()

    if df.empty:
        raise ValueError(
            f"No pending cases found ({total_rows} row(s) had a decision date)."
        )

    df["date_of_filing_dt"] = pd.to_datetime(df["date_of_filing"], errors="coerce")
    invalid_dates = int(df["date_of_filing_dt"].isna().sum())
    df = df[df["date_of_filing_dt"].notna()].copy()

    if df.empty:
        raise ValueError("No rows have a valid 'date_of_filing' value.")

    if reference_date is None:
        max_filing = df["date_of_filing_dt"].max().date()
        ref_date = DEFAULT_CUTOFF_DATE if max_filing <= DEFAULT_CUTOFF_DATE else max(date.today(), max_filing)
    elif isinstance(reference_date, datetime):
        ref_date = reference_date.date()
    else:
        ref_date = reference_date

    ref_ts = pd.Timestamp(ref_date)

    for col in ("state", "district", "case_type"):
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"

    if "act" not in df.columns:
        df["act"] = "Unknown"
    else:
        df["act"] = df["act"].fillna("Unknown").astype(str).str.strip()
        df.loc[df["act"] == "", "act"] = "Unknown"

    if "section" not in df.columns:
        df["section"] = "Unknown"
    else:
        df["section"] = df["section"].fillna("Unknown").astype(str).str.strip()
        df.loc[df["section"] == "", "section"] = "Unknown"

    df["court_no"] = pd.to_numeric(df["court_no"], errors="coerce").fillna(1).astype(int)
    df["date_of_filing"] = df["date_of_filing_dt"].dt.strftime("%Y-%m-%d")
    df["filing_year"] = df["date_of_filing_dt"].dt.year.astype(int)
    df["filing_month"] = df["date_of_filing_dt"].dt.month.astype(int)

    if "days_since_filing" in df.columns and pd.to_numeric(df["days_since_filing"], errors="coerce").notna().all():
        df["days_since_filing"] = pd.to_numeric(df["days_since_filing"], errors="coerce").clip(lower=0).astype(float)
    else:
        df["days_since_filing"] = (ref_ts - df["date_of_filing_dt"]).dt.days.clip(lower=0).astype(float)

    if "statutory_fast_track" in df.columns:
        df["statutory_fast_track"] = df["statutory_fast_track"].fillna(False).astype(bool)
    else:
        df["statutory_fast_track"] = False

    if "case_id" in df.columns:
        df["case_id"] = df["case_id"].fillna("").astype(str).str.strip()

    df = df.drop(columns=["date_of_filing_dt"], errors="ignore").reset_index(drop=True)

    summary = {
        "total_rows": int(total_rows),
        "decided_rows": int(decided_rows),
        "invalid_date_rows": int(invalid_dates),
        "pending_rows": int(len(df)),
        "reference_date": ref_date.isoformat(),
    }
    return df, summary


def score_cases(df, model=None):
    """
    Score pending cases with the trained ML delay model, severity weights,
    normalized pending days, composite priority_score (0-100), and fast-track flags.
    """
    if df is None or df.empty:
        return df.copy()

    if model is None:
        model = load_model()

    scored = df.copy()
    X_predict = scored[MODEL_FEATURE_COLUMNS].copy()

    delay_probs = model.predict_proba(X_predict)[:, 1]
    scored["delay_risk_prob"] = delay_probs.astype(float)

    scored["severity_weight"] = scored["case_type"].apply(_severity_for_case_type).astype(float)
    scored["normalized_days"] = np.clip(
        pd.to_numeric(scored["days_since_filing"], errors="coerce").fillna(0.0) / 730.0,
        0.0,
        1.0,
    )
    scored["priority_score"] = (
        (scored["delay_risk_prob"] * 40.0)
        + (scored["normalized_days"] * 30.0)
        + (scored["severity_weight"] * 30.0)
    )

    ft_results = scored.apply(classify_fast_track, axis=1)
    scored["fast_track"] = [r[0] for r in ft_results]
    scored["fast_track_reason"] = [r[1] for r in ft_results]

    scored = scored.sort_values(
        by=["fast_track", "priority_score", "days_since_filing"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return scored


def _extract_feature_names(preprocessor):
    numeric_cols = ["filing_year", "filing_month"]
    categorical_cols = ["state", "district", "court_no", "case_type", "act", "section"]
    ohe_feature_names = (
        preprocessor.named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(categorical_cols)
    )

    clean_names = ["Filing Year", "Filing Month"]
    for name in ohe_feature_names:
        parts = name.split("_", 1)
        if len(parts) == 2:
            feat, val = parts
            feat = feat.replace("_", " ").title()
            val = val.replace("_", " ")
            if feat == "Case" and val.startswith("type "):
                feat, val = "Case Type", val[len("type "):]
            elif feat == "Court" and val.startswith("no "):
                feat, val = "Court No", val[len("no "):]
            clean_names.append(f"{feat}: {val}")
        else:
            clean_names.append(name)
    return clean_names


def _extract_shap_matrix(explainer, X_dense):
    shap_values_all = explainer.shap_values(X_dense, check_additivity=False)
    if isinstance(shap_values_all, list):
        return shap_values_all[1]
    if len(shap_values_all.shape) == 3:
        return shap_values_all[:, :, 1]
    return shap_values_all


def compute_shap_explanations(df, model=None, max_per_case=2500, key_column=None):
    """
    Compute global top SHAP features and per-case top 3 active SHAP drivers.

    Returns {"global_top": [...], "per_case": {key: [...]}}.
    """
    if df is None or df.empty:
        return {"global_top": [], "per_case": {}}

    if model is None:
        model = load_model()

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    clean_names = _extract_feature_names(preprocessor)
    explainer = shap.TreeExplainer(classifier)

    X_all = df[MODEL_FEATURE_COLUMNS].copy()

    # Global SHAP summary (sample up to 1000 rows for speed on huge datasets)
    if len(X_all) > 1000:
        X_global = X_all.sample(1000, random_state=42)
    else:
        X_global = X_all
    X_global_t = preprocessor.transform(X_global)
    X_global_dense = (
        X_global_t.toarray().astype(float)
        if hasattr(X_global_t, "toarray")
        else X_global_t.astype(float)
    )
    shap_global = _extract_shap_matrix(explainer, X_global_dense)
    mean_abs = np.abs(shap_global).mean(axis=0)
    top_global_idx = np.argsort(mean_abs)[::-1][:8]
    global_top = [
        {"feature": clean_names[idx], "mean_abs_shap": round(float(mean_abs[idx]), 4)}
        for idx in top_global_idx
    ]

    # Per-case SHAP reasons (compute for up to max_per_case rows)
    limit = min(len(df), max_per_case)
    X_sub = X_all.iloc[:limit]
    X_sub_t = preprocessor.transform(X_sub)
    X_sub_dense = (
        X_sub_t.toarray().astype(float)
        if hasattr(X_sub_t, "toarray")
        else X_sub_t.astype(float)
    )
    shap_sub = _extract_shap_matrix(explainer, X_sub_dense)

    per_case = {}
    n_num = 2
    for i in range(limit):
        active_indices = [
            j for j in range(len(clean_names)) if j < n_num or X_sub_dense[i, j] > 0.5
        ]
        ranked = sorted(active_indices, key=lambda j: abs(shap_sub[i, j]), reverse=True)[:3]
        reasons = []
        for j in ranked:
            val = float(shap_sub[i, j])
            label = clean_names[j]
            if j == 0:
                label = f"Filing Year: {int(X_sub.iloc[i]['filing_year'])}"
            elif j == 1:
                label = f"Filing Month: {int(X_sub.iloc[i]['filing_month'])}"
            reasons.append(
                {
                    "feature": label,
                    "shap": round(val, 4),
                    "direction": "increases risk" if val >= 0 else "reduces risk",
                }
            )
        key = str(df.iloc[i][key_column]) if key_column and key_column in df.columns else str(i)
        per_case[key] = reasons

    return {"global_top": global_top, "per_case": per_case}


def score_single_case(case_dict, reference_date=None, model=None):
    """Score and explain a single case dictionary. Returns (scored_df_row, shap_reasons_list)."""
    raw_df = pd.DataFrame([case_dict])
    prepared_df, _ = normalize_and_prepare_cases(raw_df, reference_date=reference_date)
    scored_df = score_cases(prepared_df, model=model)
    shap_payload = compute_shap_explanations(scored_df, model=model, max_per_case=1)
    return scored_df, shap_payload["per_case"].get("0", [])
