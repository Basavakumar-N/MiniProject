import json
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

def generate_shap_plots():
    print("Loading data and model...")
    # Load 100 random pending cases to run SHAP on (SHAP is slow on large datasets)
    df = pd.read_csv('pending_for_step4.csv').sample(100, random_state=42).reset_index(drop=True)
    rf_pipeline = joblib.load('best_model.pkl')
    
    # We drop extra columns
    X = df.drop(columns=['date_of_filing', 'days_since_filing', 'delayed'], errors='ignore')
    
    preprocessor = rf_pipeline.named_steps['preprocessor']
    classifier = rf_pipeline.named_steps['classifier']
    
    # Preprocess the data to feed into SHAP
    X_transformed = preprocessor.transform(X)
    
    # Get feature names
    numeric_cols = ['filing_year', 'filing_month']
    categorical_cols = ['state', 'district', 'court_no', 'case_type', 'act', 'section']
    ohe_feature_names = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_cols)
    
    # Clean names (reusing logic from Step 3)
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
            feat = feat.replace('_', ' ').title()
            val = val.replace('_', ' ')
            if feat == "Case":
                if val.startswith("type "):
                    feat, val = "Case Type", val[len("type "):]
            elif feat == "Court":
                if val.startswith("no "):
                    feat, val = "Court No", val[len("no "):]
            clean_names.append(f"{feat}: {val}")
        else:
            clean_names.append(name)
    all_feature_names = np.array(clean_names)
    
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(classifier)
    
    if hasattr(X_transformed, "toarray"):
        X_dense = X_transformed.toarray()
    else:
        X_dense = X_transformed
    X_dense = X_dense.astype(float)
    
    shap_values_all = explainer.shap_values(X_dense, check_additivity=False)
    
    if isinstance(shap_values_all, list):
        shap_values = shap_values_all[1]
    else:
        if len(shap_values_all.shape) == 3:
            shap_values = shap_values_all[:, :, 1]
        else:
            shap_values = shap_values_all

    print("Generating custom SHAP Summary Bar Plot...")
    
    if hasattr(X_transformed, "toarray"):
        X_dense = X_transformed.toarray()
    else:
        X_dense = X_transformed
    X_dense = X_dense.astype(float)
    
    # Calculate mean absolute SHAP values across all cases
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    # Get top 15 features
    top_indices = np.argsort(mean_abs_shap)[-15:]
    top_shap_means = mean_abs_shap[top_indices]
    top_names = all_feature_names[top_indices]
    
    # Clean up names for better display
    cleaner_names = []
    for name in top_names:
        if name.startswith("Case: type "):
            cleaner_names.append(name.replace("Case: type ", "Case Type: "))
        elif name.startswith("Court: no "):
            cleaner_names.append(name.replace("Court: no ", "Court No: "))
        else:
            cleaner_names.append(name)
            
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_shap_means)), top_shap_means, color='#3498db', edgecolor='black', alpha=0.8)
    plt.yticks(range(len(top_shap_means)), cleaner_names, fontsize=12)
    
    # Add value labels
    for idx, val in enumerate(top_shap_means):
        plt.text(val + 0.003, idx, f"{val:.3f}", va='center', fontsize=10)
        
    plt.xlim(0, max(top_shap_means) * 1.15)
    plt.xlabel(
        "Average Impact on Delay Risk\n"
        "(Higher values indicate stronger drivers of > 24-month delay)",
        fontsize=11,
        labelpad=12,
        fontweight='bold',
    )
    plt.title("Top 15 Most Important Features Overall", fontsize=14, pad=15, fontweight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    
    # Ensure generous layout padding so x-axis isn't cut off
    plt.tight_layout(pad=2.0)
    plt.savefig('shap_summary.png', bbox_inches='tight', dpi=300)
    plt.close()
    
    print("Generating SHAP Waterfall plots for 2 individual cases...")
    for i in range(2):
        plt.figure(figsize=(10, 6))
        
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1]
            
        # Create an Explanation object for the waterfall plot
        exp = shap.Explanation(values=shap_values[i], 
                               base_values=base_value, 
                               data=X_dense[i], 
                               feature_names=list(all_feature_names))
        
        shap.plots.waterfall(exp, show=False)
        plt.title(f"Why did the model predict this risk? (Case {i+1})", pad=20)
        plt.tight_layout()
        plt.savefig(f'shap_case{i+1}.png', bbox_inches='tight', dpi=300)
        plt.close()

    print("SHAP plots generated and saved.")


def export_pending_shap_reasons(output_file="shap_reasons.json"):
    """Precompute global SHAP summary and top 3 active SHAP drivers per scored pending case."""
    print("Computing per-case SHAP reasons for scored_pending_cases.csv...")
    df = pd.read_csv("scored_pending_cases.csv")
    rf_pipeline = joblib.load("best_model.pkl")

    drop_cols = [
        "date_of_filing", "days_since_filing", "delayed",
        "delay_risk_prob", "severity_weight", "normalized_days", "priority_score",
    ]
    X = df.drop(columns=drop_cols, errors="ignore")

    preprocessor = rf_pipeline.named_steps["preprocessor"]
    classifier = rf_pipeline.named_steps["classifier"]
    X_transformed = preprocessor.transform(X)
    X_dense = X_transformed.toarray().astype(float) if hasattr(X_transformed, "toarray") else X_transformed.astype(float)

    numeric_cols = ["filing_year", "filing_month"]
    categorical_cols = ["state", "district", "court_no", "case_type", "act", "section"]
    ohe_feature_names = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_cols)

    clean_names = ["Filing Year", "Filing Month"]
    for name in ohe_feature_names:
        parts = name.split("_", 1)
        if len(parts) == 2:
            feat, val = parts
            feat = feat.replace("_", " ").title()
            val = val.replace("_", " ")
            if feat == "Case" and val.startswith("type "):
                feat, val = "Case Type", val[len("type "):]
            elif feat == "Court" and val.startswith("no "):
                feat, val = "Court No", val[len("no "):]
            clean_names.append(f"{feat}: {val}")
        else:
            clean_names.append(name)

    explainer = shap.TreeExplainer(classifier)
    shap_values_all = explainer.shap_values(X_dense, check_additivity=False)
    if isinstance(shap_values_all, list):
        shap_values = shap_values_all[1]
    elif len(shap_values_all.shape) == 3:
        shap_values = shap_values_all[:, :, 1]
    else:
        shap_values = shap_values_all

    # Global top features across all scored pending cases
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_global_idx = np.argsort(mean_abs)[::-1][:8]
    global_top = [
        {"feature": clean_names[idx], "mean_abs_shap": round(float(mean_abs[idx]), 4)}
        for idx in top_global_idx
    ]

    # Per-case top 3 active drivers
    per_case = {}
    n_num = len(numeric_cols)
    for i in range(len(df)):
        active_indices = [j for j in range(len(clean_names)) if j < n_num or X_dense[i, j] > 0.5]
        ranked = sorted(active_indices, key=lambda j: abs(shap_values[i, j]), reverse=True)[:3]
        reasons = []
        for j in ranked:
            val = float(shap_values[i, j])
            label = clean_names[j]
            if j == 0:
                label = f"Filing Year: {int(X.iloc[i]['filing_year'])}"
            elif j == 1:
                label = f"Filing Month: {int(X.iloc[i]['filing_month'])}"
            reasons.append({
                "feature": label,
                "shap": round(val, 4),
                "direction": "increases risk" if val >= 0 else "reduces risk",
            })
        per_case[str(i)] = reasons

    payload = {"global_top": global_top, "per_case": per_case}
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved SHAP reasons for {len(df)} cases to {output_file}.")


if __name__ == '__main__':
    generate_shap_plots()
    export_pending_shap_reasons()
