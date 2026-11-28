import pandas as pd
import numpy as np

def clean_and_label():
    print("Loading synthetic_cases.csv...")
    df = pd.read_csv('synthetic_cases.csv')
    
    # Convert dates to datetime
    df['date_of_filing'] = pd.to_datetime(df['date_of_filing'])
    df['date_of_decision'] = pd.to_datetime(df['date_of_decision'])
    
    initial_len = len(df)
    
    # Drop rows where any date is before 2010
    df = df[df['date_of_filing'] >= '2010-01-01']
    df = df[(df['date_of_decision'].isnull()) | (df['date_of_decision'] >= '2010-01-01')]
    
    # Drop rows where filing date is after decision date
    df = df[(df['date_of_decision'].isnull()) | (df['date_of_filing'] <= df['date_of_decision'])]
    
    print(f"Dropped {initial_len - len(df)} invalid rows.")
    
    last_tracked_date = pd.to_datetime('2020-12-31')
    
    # Feature engineering: extract month and year from filing date
    df['filing_year'] = df['date_of_filing'].dt.year
    df['filing_month'] = df['date_of_filing'].dt.month
    
    # Keep only required features + dates for duration calculation
    features_to_keep = ['state', 'district', 'court_no', 'case_type', 'act', 'section', 
                        'date_of_filing', 'filing_year', 'filing_month', 'date_of_decision']
    df = df[features_to_keep]
    
    # Process cases WITH a decision date
    decided_mask = df['date_of_decision'].notnull()
    df.loc[decided_mask, 'duration_days'] = (df.loc[decided_mask, 'date_of_decision'] - df.loc[decided_mask, 'date_of_filing']).dt.days
    df.loc[decided_mask, 'delayed'] = (df.loc[decided_mask, 'duration_days'] > (24 * 30)).astype(int)
    
    # Process cases WITHOUT a decision date
    pending_mask = df['date_of_decision'].isnull()
    df.loc[pending_mask, 'days_since_filing'] = (last_tracked_date - df.loc[pending_mask, 'date_of_filing']).dt.days
    
    # Delayed pending cases (duration > 24 months)
    delayed_pending_mask = pending_mask & (df['days_since_filing'] > (24 * 30))
    df.loc[delayed_pending_mask, 'delayed'] = 1
    
    # Pending cases <= 24 months (to be excluded and saved for Step 4)
    open_pending_mask = pending_mask & (df['days_since_filing'] <= (24 * 30))
    
    # Split into labeled dataset and step4 prediction dataset
    step4_pending_cases = df[open_pending_mask].copy()
    labeled_cases = df[~open_pending_mask].copy()
    
    # Drop intermediate date/duration columns from final modeling sets
    # We keep date_of_filing and days_since_filing in step4_pending_cases for priority scoring
    cols_to_drop_labeled = ['date_of_decision', 'duration_days', 'days_since_filing']
    labeled_cases = labeled_cases.drop(columns=[c for c in cols_to_drop_labeled if c in labeled_cases.columns])
    
    # Save datasets
    labeled_cases.to_csv('labeled_cases.csv', index=False)
    step4_pending_cases.to_csv('pending_for_step4.csv', index=False)
    
    print("\n--- Summary ---")
    print(f"Labeled cases saved: {len(labeled_cases)}")
    print(f"Pending cases for Step 4 saved: {len(step4_pending_cases)}")
    
    print("\n--- Class Balance (Labeled Set) ---")
    balance = labeled_cases['delayed'].value_counts(normalize=True) * 100
    print(f"Delayed (1): {balance.get(1, 0):.2f}%")
    print(f"On-Time (0): {balance.get(0, 0):.2f}%")

if __name__ == '__main__':
    clean_and_label()
