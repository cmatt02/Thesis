import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_auc_score, roc_curve
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

df = pd.read_csv(r"F:\Thesis\Datasets\hybrid_features_with_split_v2.csv")

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

X_train = train_df.drop(columns=["label", "rec_id", "split"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label", "rec_id", "split"])
y_test = test_df["label"]

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]  # Get probability scores for AUC-ROC

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))
print("AUC-ROC  :", roc_auc_score(y_test, y_pred_proba))
print(classification_report(y_test, y_pred))

# TOP 10 FEATURES for XGBoost
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

# FEATURE IMPORTANCE BAR CHART
top_features = feature_importance.head(10)

plt.figure(figsize=(10, 6))
plt.barh(top_features['feature'], top_features['importance'])
plt.gca().invert_yaxis()

plt.xlabel('Importance')
plt.ylabel('Feature')
plt.title('Top 10 Feature Importance - XGBoost (Hybrid)')

plt.tight_layout()
plt.savefig(r"F:\Thesis\Results\hybrid_xgboost_feature_importance.png", dpi=300)
plt.show()

print("💾 Feature importance chart saved to: F:\\Thesis\\Results\\hybrid_xgboost_feature_importance.png")

print("\n" + "="*50)
print("TOP 10 MOST IMPORTANT FEATURES")
print("="*50)
feature_importance.to_csv(
    r"F:\Thesis\Results\hybrid_xgboost_all_features.csv",
    index=False
)

# Plot ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'XGBoost (AUC = {roc_auc_score(y_test, y_pred_proba):.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - XGBoost (hybrid Features)')
plt.legend()
plt.savefig(r"F:\Thesis\Results\hybrid_xgboost_roc_curve.png", dpi=300, bbox_inches='tight')
plt.show()

print(f"\n💾 ROC Curve saved to: F:\\Thesis\\Results\\hybrid_xgboost_roc_curve.png")

# Save metrics and features to CSV
results = pd.DataFrame([{
    'Model': 'XGBoost (hybrid)',
    'Accuracy': accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred),
    'Recall': recall_score(y_test, y_pred),
    'F1-Score': f1_score(y_test, y_pred),
    'AUC-ROC': roc_auc_score(y_test, y_pred_proba)
}])
results.to_csv(r"F:\Thesis\Results\hybrid_xgboost_metrics.csv", index=False)

feature_importance.head(10).to_csv(r"F:\Thesis\Results\hybrid_xgboost_top_features.csv", index=False)
print(f"💾 Metrics saved to: F:\\Thesis\\Results\\hybrid_xgboost_metrics.csv")
print(f"💾 Top features saved to: F:\\Thesis\\Results\\hybrid_xgboost_top_features.csv")