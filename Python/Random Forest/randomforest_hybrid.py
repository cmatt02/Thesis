import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

df = pd.read_csv(r"F:\Thesis\Datasets\hybrid_features_with_split_v2.csv")

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

X_train = train_df.drop(columns=["label", "rec_id", "split"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label", "rec_id", "split"])
y_test = test_df["label"]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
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

# TOP 10 FEATURES
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "="*50)
print("TOP 10 MOST IMPORTANT FEATURES")
print("="*50)
for i, row in feature_importance.head(10).iterrows():
    print(f"{i+1}. {row['feature']:30s} : {row['importance']:.4f}")

# SAVE TOP FEATURES TO FILE
# Save top 10 features
feature_importance.head(10).to_csv(r"F:\Thesis\Results\hybrid_top_rf_features.csv", index=False)
print(f"\n💾 Top 10 features saved to: F:\\Thesis\\Results\\hybrid_top_features.csv")

top_features = feature_importance.head(10)

plt.figure(figsize=(10, 6))
plt.barh(top_features['feature'], top_features['importance'])
plt.gca().invert_yaxis()

plt.xlabel('Imprtance')
plt.ylabel('Feature')
plt.title('Top 10 Feature Importance - Random Forest (Hybrid)')

plt.tight_layout()
plt.savefig(r"F:\Thesis\Results\hybrid_top_features_chart.png", dpi=300)
plt.show()

print("💾 Top features chart saved to: F:\\Thesis\\Results\\hybrid_top_features_chart.png")

# Save all features with importance (for reference)
feature_importance.to_csv(r"F:\Thesis\Results\hybrid_all_features_importance.csv", index=False)
print(f"💾 All features importance saved to: F:\\Thesis\\Results\\hybrid_all_features_importance.csv")

# Save metrics to CSV
metrics_df = pd.DataFrame([{
    'Model': 'Random Forest (hybrid)',
    'Accuracy': accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred),
    'Recall': recall_score(y_test, y_pred),
    'F1-Score': f1_score(y_test, y_pred),
    'AUC-ROC': roc_auc_score(y_test, y_pred_proba)
}])
metrics_df.to_csv(r"F:\Thesis\Results\hybrid_rf_metrics.csv", index=False)
print(f"💾 Metrics saved to: F:\\Thesis\\Results\\hybrid_rf_metrics.csv")

# Plot ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'hybrid Model (AUC = {roc_auc_score(y_test, y_pred_proba):.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - hybrid Model')
plt.legend()
plt.savefig(r"F:\Thesis\Results\hybrid_roc_curve.png", dpi=300, bbox_inches='tight')
plt.show()

print(f"\n💾 ROC Curve saved to: F:\\Thesis\\Results\\hybrid_roc_curve.png")