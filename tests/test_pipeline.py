import json
import os
import tempfile
import pandas as pd
import storage


def test_scored_pending_cases_integrity():
    df = pd.read_csv("scored_pending_cases.csv")
    assert len(df) == 1891, f"Expected 1891 pending cases, got {len(df)}"
    assert (df["priority_score"] >= 0).all() and (df["priority_score"] <= 100).all()
    assert (df["days_since_filing"] <= 720).all()

    recomputed = (
        df["delay_risk_prob"] * 40
        + df["normalized_days"] * 30
        + df["severity_weight"] * 30
    )
    max_diff = (df["priority_score"] - recomputed).abs().max()
    assert max_diff < 1e-6, f"Priority formula mismatch: max diff {max_diff}"
    assert df["priority_score"].is_monotonic_decreasing


def test_shap_reasons_integrity():
    with open("shap_reasons.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert len(payload["global_top"]) > 0
    assert len(payload["per_case"]) == 1891
    sample_reasons = payload["per_case"]["0"]
    assert len(sample_reasons) == 3
    for r in sample_reasons:
        assert "feature" in r and "shap" in r and "direction" in r


def test_storage_sanitization_and_override_roundtrip():
    orig_dir = storage.DATA_DIR
    with tempfile.TemporaryDirectory() as tmpdir:
        storage.DATA_DIR = tmpdir
        try:
            storage.save_override({
                "override_id": "ov-1",
                "case_id": "Pune-4-1000",
                "recommended_rank": 1,
                "action": "Move up — hearing requested urgently",
                "reason": "=CMD_INJECTION_TEST",
                "timestamp": "2026-12-09T00:00:00+00:00",
            })
            loaded = storage.load_overrides()
            assert len(loaded) == 1
            assert loaded.iloc[0]["reason"] == "'=CMD_INJECTION_TEST"
        finally:
            storage.DATA_DIR = orig_dir


if __name__ == "__main__":
    test_scored_pending_cases_integrity()
    test_shap_reasons_integrity()
    test_storage_sanitization_and_override_roundtrip()
    print("All pipeline and storage tests passed.")
