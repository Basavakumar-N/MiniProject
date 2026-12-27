import os
import pandas as pd

def test_data_separation():
    # Expected columns based on requirements
    visitor_cols = {"visitor_id", "name", "age_confirmed", "notice_accepted", "purpose", "looking_for", "other_notes"}
    feedback_cols = {"rating", "section", "page", "feedback_text"}
    override_cols = {"override_id", "case_id", "recommended_rank", "action", "reason"}
    case_cols = {"state", "district", "court_no", "case_type", "act", "section", "date_of_filing", "filing_year", "priority_score"}

    # Load datasets
    case_df = pd.read_csv("scored_pending_cases.csv") if os.path.exists("scored_pending_cases.csv") else pd.DataFrame()
    visitor_df = pd.read_csv("data/visitor_insights.csv") if os.path.exists("data/visitor_insights.csv") else pd.DataFrame()
    feedback_df = pd.read_csv("data/feedback_log.csv") if os.path.exists("data/feedback_log.csv") else pd.DataFrame()
    override_df = pd.read_csv("data/override_log.csv") if os.path.exists("data/override_log.csv") else pd.DataFrame()

    if not case_df.empty:
        case_actual = set(case_df.columns)
        assert len(case_actual.intersection(visitor_cols)) == 0, "Case data contains visitor columns!"
        assert len(case_actual.intersection(feedback_cols - {"section"})) == 0, "Case data contains feedback columns!"
        assert len(case_actual.intersection(override_cols)) == 0, "Case data contains override columns!"

    if not visitor_df.empty:
        visitor_actual = set(visitor_df.columns)
        assert len(visitor_actual.intersection(case_cols)) == 0, "Visitor data contains case columns!"
        assert len(visitor_actual.intersection(feedback_cols)) == 0, "Visitor data contains feedback columns!"
        assert len(visitor_actual.intersection(override_cols)) == 0, "Visitor data contains override columns!"

    if not feedback_df.empty:
        feedback_actual = set(feedback_df.columns)
        assert len(feedback_actual.intersection(case_cols - {"section"})) == 0, "Feedback data contains case columns!"
        assert len(feedback_actual.intersection(visitor_cols)) == 0, "Feedback data contains visitor columns!"
        assert len(feedback_actual.intersection(override_cols)) == 0, "Feedback data contains override columns!"

    if not override_df.empty:
        override_actual = set(override_df.columns)
        assert len(override_actual.intersection(visitor_cols)) == 0, "Override log contains visitor PII!"
        assert len(override_actual.intersection(feedback_cols)) == 0, "Override log contains feedback columns!"

if __name__ == "__main__":
    test_data_separation()
    print("Test passed: Data separation is maintained.")
