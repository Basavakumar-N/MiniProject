import pandas as pd

def explore_data():
    print("Loading synthetic_cases.csv...")
    df = pd.read_csv('synthetic_cases.csv')
    
    print("\n--- Columns ---")
    print(df.columns.tolist())
    
    print(f"\n--- Row Count ---\nTotal rows: {len(df)}")
    
    print("\n--- Missing Value Summary ---")
    print(df.isnull().sum())
    
    print("\n--- Last-Tracked Date ---")
    # Determine last tracked date based on latest decision date
    if df['date_of_decision'].notnull().sum() > 0:
        last_date = pd.to_datetime(df['date_of_decision']).max()
        print(f"Determined via latest decision date in the data: {last_date}")
    else:
        print("Determined via documented coverage end date: 2020-12-31")

if __name__ == '__main__':
    explore_data()
