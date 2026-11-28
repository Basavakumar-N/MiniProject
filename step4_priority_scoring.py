import pandas as pd
import joblib

def score_pending_cases():
    print("Loading pending cases and the trained model...")
    df = pd.read_csv('pending_for_step4.csv')
    rf_pipeline = joblib.load('best_model.pkl')
    
    # We kept 'date_of_filing' and 'days_since_filing' for scoring
    # But the model expects the same columns as training (without these)
    # We will pass the dataframe to the pipeline, the pipeline will ignore extra columns?
    # No, ColumnTransformer might complain if extra columns are passed? Let's drop them for prediction.
    
    X_predict = df.drop(columns=['date_of_filing', 'days_since_filing', 'delayed'], errors='ignore')
    
    print("Predicting delay-risk probabilities...")
    delay_probs = rf_pipeline.predict_proba(X_predict)[:, 1]
    df['delay_risk_prob'] = delay_probs
    
    # Priority Scoring logic
    # 1. Severity Weight based on case_type
    severity_map = {
        'Criminal Case': 1.0,      # Highest severity
        'Writ Petition': 0.8,      # High severity (constitutional/fundamental rights)
        'Family Dispute': 0.6,     # Medium severity (sensitive, personal impact)
        'Civil Suit': 0.5,         # Medium severity (property/contract disputes)
        'Motor Accident Claim': 0.4 # Lower severity (insurance/compensation)
    }
    df['severity_weight'] = df['case_type'].map(severity_map).fillna(0.5)
    
    # 2. Normalize days pending (since these are all <= 24 months, we divide by ~730 days)
    # Max possible days_since_filing in this subset is 730
    df['normalized_days'] = df['days_since_filing'] / 730.0
    
    # 3. Calculate Final Priority Score (Max possible is roughly 100)
    # 40% weight on Model's Risk Probability
    # 30% weight on Time Already Pending
    # 30% weight on Case Severity
    df['priority_score'] = (df['delay_risk_prob'] * 40) + (df['normalized_days'] * 30) + (df['severity_weight'] * 30)
    
    # Sort descending by priority score
    df_sorted = df.sort_values(by='priority_score', ascending=False).reset_index(drop=True)
    
    # Save the full scored list for the dashboard later
    df_sorted.to_csv('scored_pending_cases.csv', index=False)
    
    print("\n--- Top 20 Highest-Priority Pending Cases ---")
    cols_to_display = ['case_type', 'state', 'district', 'days_since_filing', 'delay_risk_prob', 'priority_score']
    
    # Format for printing
    top_20 = df_sorted.head(20).copy()
    top_20['delay_risk_prob'] = top_20['delay_risk_prob'].apply(lambda x: f"{x:.2f}")
    top_20['priority_score'] = top_20['priority_score'].apply(lambda x: f"{x:.2f}")
    
    print(top_20[cols_to_display].to_string(index=False))

if __name__ == '__main__':
    score_pending_cases()
