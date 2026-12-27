import csv
import json
import os
from filelock import FileLock
import uuid
from datetime import datetime, timezone
import pandas as pd

DATA_DIR = "data"


def _custom_dataset_path():
    return os.path.join(DATA_DIR, "custom_dataset.csv")


def _added_cases_path():
    return os.path.join(DATA_DIR, "added_cases.csv")


def _dataset_meta_path():
    return os.path.join(DATA_DIR, "dataset_meta.json")


def _custom_shap_path():
    return os.path.join(DATA_DIR, "custom_shap.json")


def _added_shap_path():
    return os.path.join(DATA_DIR, "added_shap.json")

def _ensure_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def _sanitize_csv_field(value):
    if not isinstance(value, str):
        return value
    if value and value[0] in ('=', '+', '-', '@'):
        return f"'{value}"
    return value

def save_visitor(visitor_data):
    _ensure_dir()
    filepath = os.path.join(DATA_DIR, "visitor_insights.csv")
    lockpath = filepath + ".lock"
    
    file_exists = os.path.isfile(filepath)
    fieldnames = [
        "visitor_id", "name", "age_confirmed", "notice_accepted", 
        "purpose", "looking_for", "other_notes", "timestamp"
    ]
    
    sanitized_data = {k: _sanitize_csv_field(v) for k, v in visitor_data.items()}
    
    with FileLock(lockpath):
        with open(filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(sanitized_data)

def save_feedback(feedback_data):
    _ensure_dir()
    filepath = os.path.join(DATA_DIR, "feedback_log.csv")
    lockpath = filepath + ".lock"
    
    file_exists = os.path.isfile(filepath)
    fieldnames = [
        "rating", "section", "page", "feedback_text", "timestamp"
    ]
    
    sanitized_data = {k: _sanitize_csv_field(v) for k, v in feedback_data.items()}
    
    with FileLock(lockpath):
        with open(filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(sanitized_data)

def save_override(override_data):
    """Persist an administrator priority override entry to data/override_log.csv."""
    _ensure_dir()
    filepath = os.path.join(DATA_DIR, "override_log.csv")
    lockpath = filepath + ".lock"

    file_exists = os.path.isfile(filepath)
    fieldnames = [
        "override_id", "case_id", "recommended_rank", "action", "reason", "timestamp"
    ]

    sanitized_data = {k: _sanitize_csv_field(v) for k, v in override_data.items()}

    with FileLock(lockpath):
        with open(filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(sanitized_data)

def load_overrides():
    """Load persisted administrator overrides if present."""
    filepath = os.path.join(DATA_DIR, "override_log.csv")
    try:
        return pd.read_csv(filepath)
    except Exception:
        return pd.DataFrame(columns=["override_id", "case_id", "recommended_rank", "action", "reason", "timestamp"])

def load_cases():
    try:
        df = pd.read_csv("scored_pending_cases.csv")
        return df
    except Exception:
        return pd.DataFrame()


def load_dataset_meta():
    """Return metadata describing the active dataset (default vs custom upload)."""
    path = _dataset_meta_path()
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "mode": "default",
        "dataset_name": "Synthetic dataset (NJDG / eCourts structure)",
        "cutoff_date": "2020-12-31",
    }


def save_custom_dataset(scored_df, meta, shap_payload):
    """Persist an uploaded & scored replacement dataset and its SHAP explanations."""
    _ensure_dir()
    dataset_path = _custom_dataset_path()
    meta_path = _dataset_meta_path()
    shap_path = _custom_shap_path()

    with FileLock(dataset_path + ".lock"):
        scored_df.to_csv(dataset_path, index=False)

    with FileLock(meta_path + ".lock"):
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    with FileLock(shap_path + ".lock"):
        with open(shap_path, "w", encoding="utf-8") as f:
            json.dump(shap_payload, f)

    # Clear previously appended cases when replacing the full dataset
    added_path = _added_cases_path()
    if os.path.isfile(added_path):
        os.remove(added_path)
    added_shap = _added_shap_path()
    if os.path.isfile(added_shap):
        os.remove(added_shap)


def append_added_cases(new_cases_df, shap_per_case_by_idx):
    """Append newly scored cases (single case or CSV) to data/added_cases.csv and data/added_shap.json."""
    _ensure_dir()
    added_path = _added_cases_path()
    added_shap_path = _added_shap_path()

    df_to_save = new_cases_df.copy().reset_index(drop=True)
    shap_keys = []
    case_ids = []
    for i, row in df_to_save.iterrows():
        uid = f"added_{uuid.uuid4().hex[:10]}"
        shap_keys.append(uid)
        existing_cid = str(row.get("case_id", "")).strip() if "case_id" in df_to_save.columns else ""
        if existing_cid and existing_cid.lower() != "nan":
            case_ids.append(existing_cid)
        else:
            dist = str(row.get("district", "DC")).strip() or "DC"
            cno = int(pd.to_numeric(row.get("court_no", 1), errors="coerce") or 1)
            case_ids.append(f"{dist}-{cno}-ADD-{uid[-5:].upper()}")

    df_to_save["_shap_key"] = shap_keys
    df_to_save["case_id"] = case_ids

    with FileLock(added_path + ".lock"):
        if os.path.isfile(added_path):
            try:
                existing_df = pd.read_csv(added_path)
                combined_df = pd.concat([existing_df, df_to_save], ignore_index=True)
            except Exception:
                combined_df = df_to_save
        else:
            combined_df = df_to_save
        combined_df.to_csv(added_path, index=False)

    with FileLock(added_shap_path + ".lock"):
        existing_shap = {}
        if os.path.isfile(added_shap_path):
            try:
                with open(added_shap_path, "r", encoding="utf-8") as f:
                    existing_shap = json.load(f)
            except Exception:
                existing_shap = {}
        for i, uid in enumerate(shap_keys):
            existing_shap[uid] = shap_per_case_by_idx.get(str(i), [])
        with open(added_shap_path, "w", encoding="utf-8") as f:
            json.dump(existing_shap, f)

    return df_to_save


def reset_custom_data():
    """Remove custom uploaded dataset and added cases, restoring the default synthetic dataset."""
    for p in (_custom_dataset_path(), _added_cases_path(), _dataset_meta_path(), _custom_shap_path(), _added_shap_path()):
        if os.path.isfile(p):
            os.remove(p)


def has_custom_or_added_data():
    return os.path.isfile(_custom_dataset_path()) or os.path.isfile(_added_cases_path())


def get_added_case_count():
    added_path = _added_cases_path()
    if not os.path.isfile(added_path):
        return 0
    try:
        return len(pd.read_csv(added_path))
    except Exception:
        return 0


def load_active_cases():
    """
    Load the currently active base dataset (custom or default scored_pending_cases.csv)
    merged with any user-added pending cases from data/added_cases.csv.
    """
    custom_path = _custom_dataset_path()
    if os.path.isfile(custom_path):
        try:
            base_df = pd.read_csv(custom_path)
        except Exception:
            base_df = pd.DataFrame()
    else:
        base_df = load_cases()

    if not base_df.empty:
        base_df = base_df.copy().reset_index(drop=True)
        base_df["_shap_key"] = base_df.index.astype(str)
        base_df["_source"] = "custom" if os.path.isfile(custom_path) else "default"
        if "case_id" not in base_df.columns:
            base_df["case_id"] = [
                f"{row.get('district', 'DC')}-{int(pd.to_numeric(row.get('court_no', 1), errors='coerce') or 1)}-{idx + 1000}"
                for idx, row in base_df.iterrows()
            ]
        else:
            base_df["case_id"] = [
                str(row["case_id"]).strip()
                if pd.notna(row["case_id"]) and str(row["case_id"]).strip()
                else f"{row.get('district', 'DC')}-{int(pd.to_numeric(row.get('court_no', 1), errors='coerce') or 1)}-{idx + 1000}"
                for idx, row in base_df.iterrows()
            ]

    added_path = _added_cases_path()
    if os.path.isfile(added_path):
        try:
            added_df = pd.read_csv(added_path)
            if not added_df.empty:
                added_df = added_df.copy()
                added_df["_source"] = "added"
                if base_df.empty:
                    return added_df.reset_index(drop=True)
                return pd.concat([base_df, added_df], ignore_index=True)
        except Exception:
            pass

    return base_df


def load_active_shap_payload():
    """Load global SHAP summary and combined per-case SHAP reasons for active cases."""
    custom_shap = _custom_shap_path()
    if os.path.isfile(_custom_dataset_path()) and os.path.isfile(custom_shap):
        try:
            with open(custom_shap, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            payload = {"global_top": [], "per_case": {}}
    else:
        try:
            with open("shap_reasons.json", "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            payload = {"global_top": [], "per_case": {}}

    per_case = dict(payload.get("per_case", {}))
    added_shap = _added_shap_path()
    if os.path.isfile(added_shap):
        try:
            with open(added_shap, "r", encoding="utf-8") as f:
                per_case.update(json.load(f))
        except Exception:
            pass

    return {"global_top": payload.get("global_top", []), "per_case": per_case}
