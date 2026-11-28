import csv
import os
from filelock import FileLock
import uuid
from datetime import datetime, timezone
import pandas as pd

DATA_DIR = "data"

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

def load_cases():
    try:
        df = pd.read_csv("scored_pending_cases.csv")
        return df
    except Exception:
        return pd.DataFrame()
