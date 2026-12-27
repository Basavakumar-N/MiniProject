import tempfile
from datetime import date
import pandas as pd

import scoring
import storage


def test_single_case_scoring_and_fast_track():
    model = scoring.load_model()

    # Standard civil suit
    std_df, std_shap = scoring.score_single_case(
        {
            "case_id": "TEST-CV-1",
            "state": "Maharashtra",
            "district": "Pune",
            "court_no": 3,
            "case_type": "Civil Suit",
            "act": "Unknown",
            "section": "Sec_9",
            "date_of_filing": "2020-06-01",
        },
        reference_date=date(2020, 12, 31),
        model=model,
    )
    assert len(std_df) == 1
    assert not bool(std_df.iloc[0]["fast_track"])
    assert 0.0 <= float(std_df.iloc[0]["priority_score"]) <= 100.0
    assert len(std_shap) == 3

    # Fast-track serious IPC (bare numeric section '302')
    ft_df, _ = scoring.score_single_case(
        {
            "state": "Karnataka",
            "district": "Bengaluru Urban",
            "court_no": 1,
            "case_type": "Criminal Case",
            "act": "IPC",
            "section": "302",
            "date_of_filing": "2020-01-15",
        },
        reference_date=date(2020, 12, 31),
        model=model,
    )
    assert bool(ft_df.iloc[0]["fast_track"])
    assert "Serious IPC offense" in str(ft_df.iloc[0]["fast_track_reason"])

    # Statutory fast-track flag (e.g., senior citizen)
    sr_df, _ = scoring.score_single_case(
        {
            "state": "Delhi",
            "district": "New Delhi",
            "court_no": 2,
            "case_type": "Civil Suit",
            "act": "Unknown",
            "section": "Unknown",
            "date_of_filing": "2020-10-01",
            "statutory_fast_track": True,
        },
        reference_date=date(2020, 12, 31),
        model=model,
    )
    assert bool(sr_df.iloc[0]["fast_track"])


def test_dataset_upload_normalization_and_prioritization():
    model = scoring.load_model()

    # Simulate an uploaded CSV with NJDG/DevDataLab column aliases + 1 decided row + unseen state
    raw_df = pd.DataFrame(
        [
            {
                "case_id": "U-1",
                "state_name": "Tamil Nadu",
                "dist_name": "Chennai",
                "court_no": 5,
                "type_name": "Motor Accident Claim",
                "act": "Motor Vehicles Act",
                "section": "Sec_166",
                "filing_date": "2019-03-01",
                "decision_date": "",
            },
            {
                "case_id": "U-2",
                "state_name": "Maharashtra",
                "dist_name": "Mumbai",
                "court_no": 2,
                "type_name": "Criminal Case",
                "act": "POCSO Act",
                "section": "Sec_4",
                "filing_date": "2020-04-10",
                "decision_date": None,
            },
            {
                "case_id": "U-DECIDED",
                "state_name": "Delhi",
                "dist_name": "New Delhi",
                "court_no": 1,
                "type_name": "Civil Suit",
                "act": "Unknown",
                "section": "Sec_10",
                "filing_date": "2018-01-01",
                "decision_date": "2020-05-01",
            },
        ]
    )

    prepared, summary = scoring.normalize_and_prepare_cases(
        raw_df, reference_date=date(2020, 12, 31)
    )
    assert summary["total_rows"] == 3
    assert summary["decided_rows"] == 1
    assert summary["pending_rows"] == 2

    scored = scoring.score_cases(prepared, model=model)
    assert len(scored) == 2
    # POCSO fast-track case U-2 must be prioritized first
    assert scored.iloc[0]["case_id"] == "U-2"
    assert bool(scored.iloc[0]["fast_track"])
    assert (scored["priority_score"] >= 0).all() and (scored["priority_score"] <= 100).all()

    shap_payload = scoring.compute_shap_explanations(scored, model=model)
    assert len(shap_payload["global_top"]) > 0
    assert len(shap_payload["per_case"]) == 2


def test_storage_append_replace_and_reset_roundtrip():
    model = scoring.load_model()
    orig_dir = storage.DATA_DIR
    with tempfile.TemporaryDirectory() as tmpdir:
        storage.DATA_DIR = tmpdir
        try:
            # 1. Append a single case on top of default 1891 cases
            scored_row, shap_reasons = scoring.score_single_case(
                {
                    "case_id": "ADD-999",
                    "state": "Maharashtra",
                    "district": "Pune",
                    "court_no": 4,
                    "case_type": "Criminal Case",
                    "act": "POCSO Act",
                    "section": "Sec_6",
                    "date_of_filing": "2020-05-10",
                },
                reference_date=date(2020, 12, 31),
                model=model,
            )
            storage.append_added_cases(scored_row, {"0": shap_reasons})
            active = storage.load_active_cases()
            assert len(active) == 1892
            added_rows = active[active["case_id"] == "ADD-999"]
            assert len(added_rows) == 1
            shap_key = added_rows.iloc[0]["_shap_key"]
            active_shap = storage.load_active_shap_payload()
            assert len(active_shap["per_case"][shap_key]) == 3

            # 2. Replace with custom dataset
            custom_raw = pd.DataFrame(
                [
                    {
                        "case_id": "CUST-1",
                        "state": "Delhi",
                        "district": "New Delhi",
                        "court_no": 1,
                        "case_type": "Writ Petition",
                        "act": "Constitution",
                        "section": "Art_226",
                        "date_of_filing": "2024-06-01",
                    },
                    {
                        "case_id": "CUST-2",
                        "state": "Karnataka",
                        "district": "Mysuru",
                        "court_no": 2,
                        "case_type": "Criminal Case",
                        "act": "IPC",
                        "section": "Sec_302",
                        "date_of_filing": "2025-01-10",
                    },
                ]
            )
            prep_c, summary_c = scoring.normalize_and_prepare_cases(custom_raw)
            scored_c = scoring.score_cases(prep_c, model=model)
            shap_c = scoring.compute_shap_explanations(scored_c, model=model)
            storage.save_custom_dataset(
                scored_c,
                {
                    "mode": "custom",
                    "dataset_name": "custom_test.csv",
                    "cutoff_date": summary_c["reference_date"],
                },
                shap_c,
            )
            active_custom = storage.load_active_cases()
            assert len(active_custom) == 2
            assert active_custom.iloc[0]["case_id"] == "CUST-2"
            assert storage.load_dataset_meta()["mode"] == "custom"

            # 3. Reset back to default
            storage.reset_custom_data()
            assert not storage.has_custom_or_added_data()
            assert len(storage.load_active_cases()) == 1891
        finally:
            storage.DATA_DIR = orig_dir


if __name__ == "__main__":
    test_single_case_scoring_and_fast_track()
    test_dataset_upload_normalization_and_prioritization()
    test_storage_append_replace_and_reset_roundtrip()
    print("All dynamic scoring and storage tests passed.")
