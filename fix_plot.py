import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def fix_plot():
    # Load model
    rf_pipeline = joblib.load('best_model.pkl')
    
    # Get feature names
    numeric_cols = ['filing_year', 'filing_month']
    categorical_cols = ['state', 'district', 'court_no', 'case_type', 'act', 'section']
    
    ohe_feature_names = rf_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_cols)
    
    # Clean names to be more readable
    clean_names = []
    for name in numeric_cols:
        if name == 'filing_year':
            clean_names.append("Filing Year")
        elif name == 'filing_month':
            clean_names.append("Filing Month")
        else:
            clean_names.append(name)
            
    for name in ohe_feature_names:
        parts = name.split('_', 1)
        if len(parts) == 2:
            feat, val = parts
            # Make the prefix readable
            feat = feat.replace('_', ' ').title()
            val = val.replace('_', ' ')
            clean_names.append(f"{feat}: {val}")
        else:
            clean_names.append(name)
            
    all_feature_names = np.array(clean_names)
    importances = rf_pipeline.named_steps['classifier'].feature_importances_
    
    # Top 20 features
    indices = np.argsort(importances)[-20:]
    
    plt.figure(figsize=(12, 8))
    plt.title("Key Factors Driving Case Delays (Top 20 Features)", fontsize=14, pad=15)
    plt.barh(range(len(indices)), importances[indices], align="center", color='#3498db', edgecolor='black')
    
    # Add values at the end of the bars
    for i, v in enumerate(importances[indices]):
        plt.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=10)
        
    plt.yticks(range(len(indices)), all_feature_names[indices], fontsize=11)
    plt.xlabel("Importance Score (Impact on Delay Risk)", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Use bbox_inches='tight' to ensure labels aren't cut off
    plt.tight_layout()
    plt.savefig('feature_importance.png', bbox_inches='tight', dpi=300)
    print("Fixed plot saved to feature_importance.png")

if __name__ == '__main__':
    fix_plot()
