import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def train_models():
    print("Loading labeled cases...")
    df = pd.read_csv('labeled_cases.csv')
    
    # Drop date_of_filing (we have month and year extracted)
    X = df.drop(columns=['delayed', 'date_of_filing'])
    y = df['delayed']
    
    # Stratified split 70/15/15
    # First split 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    # Then split temp into 15% val, 15% test (which is 50% of temp)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)
    
    print(f"Train size: {len(X_train)} | Val size: {len(X_val)} | Test size: {len(X_test)}")
    
    # Identify categorical columns
    categorical_cols = ['state', 'district', 'court_no', 'case_type', 'act', 'section']
    numeric_cols = ['filing_year', 'filing_month']
    
    # Preprocessing pipeline
    # Impute missing categories with 'Unknown' and apply OneHotEncoder
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # Model 1: Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
    lr_pipeline.fit(X_train, y_train)
    
    # Evaluate LR on Test Set
    lr_preds = lr_pipeline.predict(X_test)
    lr_probs = lr_pipeline.predict_proba(X_test)[:, 1]
    
    print("\n--- Logistic Regression Test Metrics ---")
    print(f"Accuracy: {accuracy_score(y_test, lr_preds):.4f}")
    print(f"Weighted F1: {f1_score(y_test, lr_preds, average='weighted'):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, lr_probs):.4f}")
    
    # Model 2: Random Forest
    print("\nTraining Random Forest...")
    rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1))])
    rf_pipeline.fit(X_train, y_train)
    
    # Evaluate RF on Test Set
    rf_preds = rf_pipeline.predict(X_test)
    rf_probs = rf_pipeline.predict_proba(X_test)[:, 1]
    
    print("\n--- Random Forest Test Metrics ---")
    print(f"Accuracy: {accuracy_score(y_test, rf_preds):.4f}")
    print(f"Weighted F1: {f1_score(y_test, rf_preds, average='weighted'):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, rf_probs):.4f}")
    
    # Save the RF pipeline for Step 4
    import joblib
    joblib.dump(rf_pipeline, 'best_model.pkl')
    
    # Feature Importance for Random Forest
    print("\nGenerating Feature Importance Plot...")
    # Get feature names from one hot encoder
    ohe_feature_names = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_cols)
    all_feature_names = numeric_cols + list(ohe_feature_names)
    
    importances = rf_pipeline.named_steps['classifier'].feature_importances_
    
    # Top 20 features
    indices = np.argsort(importances)[-20:]
    
    plt.figure(figsize=(10, 8))
    plt.title("Feature Importances (Top 20) - Random Forest")
    plt.barh(range(len(indices)), importances[indices], align="center")
    plt.yticks(range(len(indices)), [all_feature_names[i] for i in indices])
    plt.xlabel("Relative Importance")
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("Saved feature_importance.png")

if __name__ == '__main__':
    train_models()
