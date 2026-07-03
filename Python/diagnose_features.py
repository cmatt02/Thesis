# diagnose_features.py
"""Diagnose why URL features outperform HTML features"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt

# Load datasets
url_df = pd.read_csv(r"F:\Thesis\Datasets\url_features_with_split.csv")
html_df = pd.read_csv(r"F:\Thesis\Datasets\html_features_with_split.csv")
hybrid_df = pd.read_csv(r"F:\Thesis\Datasets\hybrid_features_with_split.csv")

print("="*60)
print("DIAGNOSTIC ANALYSIS")
print("="*60)

# 1. Check feature counts
print(f"\n📊 FEATURE COUNTS:")
print(f"   URL features:   {len([c for c in url_df.columns if c not in ['label','rec_id','split']])}")
print(f"   HTML features:  {len([c for c in html_df.columns if c not in ['label','rec_id','split']])}")
print(f"   Hybrid features:{len([c for c in hybrid_df.columns if c not in ['label','rec_id','split']])}")

# 2. Check for missing values
print(f"\n🔍 MISSING VALUES:")
print(f"   URL features:   {url_df.isnull().sum().sum()}")
print(f"   HTML features:  {html_df.isnull().sum().sum()}")
print(f"   Hybrid features:{hybrid_df.isnull().sum().sum()}")

# 3. Check variance (low variance features are useless)
def check_low_variance(df, name):
    feature_cols = [c for c in df.columns if c not in ['label','rec_id','split']]
    variances = df[feature_cols].var()
    zero_var = (variances == 0).sum()
    low_var = (variances < 0.01).sum()
    print(f"   {name}: {zero_var} zero-variance, {low_var} low-variance (<0.01)")
    
check_low_variance(url_df, "URL")
check_low_variance(html_df, "HTML")

# 4. Check correlation with label
def check_correlation(df, name):
    feature_cols = [c for c in df.columns if c not in ['label','rec_id','split']]
    correlations = df[feature_cols].corrwith(df['label']).abs()
    print(f"   {name} - Top 3 avg correlation: {correlations.nlargest(3).mean():.4f}")
    print(f"   {name} - Mean correlation: {correlations.mean():.4f}")
    
print(f"\n📈 FEATURE CORRELATION WITH LABEL:")
check_correlation(url_df, "URL")
check_correlation(html_df, "HTML")

# 5. Train quick models to compare
print(f"\n🤖 QUICK MODEL COMPARISON (100 estimators):")

def quick_evaluate(df, name):
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()
    
    X_train = train_df.drop(columns=["label", "rec_id", "split"])
    y_train = train_df["label"]
    X_test = test_df.drop(columns=["label", "rec_id", "split"])
    y_test = test_df["label"]
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    
    # Get feature importance
    importance = pd.Series(model.feature_importances_, index=X_train.columns)
    
    return f1, importance

url_f1, url_imp = quick_evaluate(url_df, "URL")
html_f1, html_imp = quick_evaluate(html_df, "HTML")
hybrid_f1, hybrid_imp = quick_evaluate(hybrid_df, "Hybrid")

print(f"   URL F1:    {url_f1:.4f}")
print(f"   HTML F1:   {html_f1:.4f}")
print(f"   Hybrid F1: {hybrid_f1:.4f}")

# 6. Identify which URL features are most important
print(f"\n⭐ TOP 5 URL FEATURES:")
print(url_imp.nlargest(5).to_string())

print(f"\n⭐ TOP 5 HTML FEATURES:")
print(html_imp.nlargest(5).to_string())