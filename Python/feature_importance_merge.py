import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# LOAD FEATURE IMPORTANCE FILES
rf_df = pd.read_csv(r"F:\Thesis\Results\hybrid_all_features_importance.csv")
xgb_df = pd.read_csv(r"F:\Thesis\Results\hybrid_xgboost_top_features.csv")

# RENAME COLUMNS
rf_df = rf_df.rename(columns={'importance': 'Random Forest'})
xgb_df = xgb_df.rename(columns={'importance': 'XGBoost'})

# MERGE DATA
combined_df = pd.merge(
    rf_df,
    xgb_df,
    on='feature',
    how='inner'
)

# CREATE AVERAGE SCORE FOR SORTING
combined_df['average'] = (
    combined_df['Random Forest'] +
    combined_df['XGBoost']
) / 2

# SORT BY AVERAGE IMPORTANCE
combined_df = combined_df.sort_values(
    'average',
    ascending=False
).head(10)

# BAR POSITIONS
x = np.arange(len(combined_df))
width = 0.35

# CREATE CHART
# CREATE CHART
plt.figure(figsize=(12, 7))

plt.barh(
    x - width/2,
    combined_df['Random Forest'],
    height=width,
    label='Random Forest'
)

plt.barh(
    x + width/2,
    combined_df['XGBoost'],
    height=width,
    label='XGBoost'
)

# BIGGER TEXT
plt.yticks(x, combined_df['feature'], fontsize=13)
plt.xticks(fontsize=12)

plt.gca().invert_yaxis()

plt.xlabel('Importance Score', fontsize=14)
plt.ylabel('Feature', fontsize=14)

plt.title(
    'Feature Importance Comparison: Random Forest vs XGBoost',
    fontsize=16,
    fontweight='bold'
)

plt.legend(fontsize=12)

plt.tight_layout()

# SAVE HIGH QUALITY IMAGE
plt.savefig(
    r"F:\Thesis\Results\rf_vs_xgboost_feature_importance.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("💾 Comparison chart saved successfully")