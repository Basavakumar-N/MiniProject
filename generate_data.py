import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_synthetic_data(num_cases=100000, output_file='synthetic_cases.csv'):
    np.random.seed(42)
    random.seed(42)
    
    # DevDataLab typical columns we need: 
    # state_name, dist_name, court_no, type_name (case type), act, section
    # date_of_filing, date_of_decision
    
    state_districts = {
        'Maharashtra': ['Pune', 'Mumbai', 'Nagpur', 'Thane', 'Nashik'],
        'Karnataka': ['Bengaluru Urban', 'Mysuru', 'Belagavi', 'Hubballi', 'Mangaluru'],
        'Delhi': ['New Delhi', 'South Delhi', 'Central Delhi', 'North Delhi', 'East Delhi'],
        'Uttar Pradesh': ['Lucknow', 'Kanpur', 'Agra', 'Varanasi', 'Prayagraj']
    }
    case_types = ['Criminal Case', 'Civil Suit', 'Motor Accident Claim', 'Family Dispute', 'Writ Petition']
    acts = ['IPC', 'Motor Vehicles Act', 'Hindu Marriage Act', 'Negotiable Instruments Act']
    
    data = []
    
    # To simulate the "last tracked date" around 2020, we'll make the max decision date end of 2020.
    start_date = datetime(2010, 1, 1)
    end_date = datetime(2020, 12, 31)
    
    for _ in range(num_cases):
        state = random.choice(list(state_districts.keys()))
        dist = random.choice(state_districts[state])
        court_no = random.randint(1, 20)
        case_type = random.choice(case_types)
        act = random.choice(acts)
        section = f"Sec_{random.randint(1, 500)}"
        
        # Random filing date between 2010 and 2019
        filing_offset = random.randint(0, 3650)
        date_of_filing = start_date + timedelta(days=filing_offset)
        
        # 80% of cases are decided, 20% are pending
        is_decided = random.random() < 0.8
        
        if is_decided:
            # Add a random duration between 1 month and 60 months
            duration_days = random.randint(30, 1800)
            date_of_decision = date_of_filing + timedelta(days=duration_days)
            # Cap decision date at 2020-12-31 to match the dataset scope
            if date_of_decision > end_date:
                date_of_decision = end_date
            decision_str = date_of_decision.strftime('%Y-%m-%d')
        else:
            decision_str = np.nan
            
        # Introduce a few missing values in Act/Section
        if random.random() < 0.05:
            act = np.nan
        if random.random() < 0.1:
            section = np.nan
            
        data.append({
            'state': state,
            'district': dist,
            'court_no': court_no,
            'case_type': case_type,
            'act': act,
            'section': section,
            'date_of_filing': date_of_filing.strftime('%Y-%m-%d'),
            'date_of_decision': decision_str
        })
        
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"Generated {num_cases} synthetic cases in {output_file}")

if __name__ == '__main__':
    generate_synthetic_data()
