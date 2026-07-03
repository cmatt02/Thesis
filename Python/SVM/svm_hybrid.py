import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

df = pd.read_csv(r"F:\Thesis\Datasets\hybrid_features_with_split_v2.csv")

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

X_train = train_df.drop(columns=["label", "rec_id", "split"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label", "rec_id", "split"])
y_test = test_df["label"]

model = make_pipeline(
    StandardScaler(),
    LinearSVC(class_weight="balanced", random_state=42, max_iter=5000)
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# For AUC-ROC, we need probability scores (LinearSVC doesn't have predict_proba by default)
# So we use decision_function instead
y_scores = model.decision_function(X_test)
y_pred_proba = 1 / (1 + np.exp(-y_scores))  # Convert decision function to probability-like scores

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))
print("AUC-ROC  :", roc_auc_score(y_test, y_pred_proba))
print(classification_report(y_test, y_pred))

# TOP 10 FEATURES for SVM
# Get the coefficients from LinearSVC (after scaler)
svm_model = model.named_steps['linearsvc']
coefficients = svm_model.coef_[0]

feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'coefficient': coefficients,
    'abs_coefficient': np.abs(coefficients)
}).sort_values('abs_coefficient', ascending=False)

print("\n" + "="*50)
print("TOP 10 MOST IMPORTANT FEATURES (by coefficient magnitude)")
print("="*50)
for i, row in feature_importance.head(10).iterrows():
    direction = "🔴 PHISHING" if row['coefficient'] > 0 else "🟢 LEGITIMATE"
    print(f"{i+1}. {row['feature']:30s} : {row['coefficient']:+.4f} | {direction}")

# Plot ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'SVM Linear (AUC = {roc_auc_score(y_test, y_pred_proba):.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - SVM (hybrid Features)')
plt.legend()
plt.savefig(r"F:\Thesis\Results\hybrid_svm_roc_curve.png", dpi=300, bbox_inches='tight')
plt.show()

print(f"\n💾 ROC Curve saved to: F:\\Thesis\\Results\\hybrid_svm_roc_curve.png")

# Save metrics and features to CSV
results = pd.DataFrame([{
    'Model': 'SVM Linear (hybrid)',
    'Accuracy': accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred),
    'Recall': recall_score(y_test, y_pred),
    'F1-Score': f1_score(y_test, y_pred),
    'AUC-ROC': roc_auc_score(y_test, y_pred_proba)
}])
results.to_csv(r"F:\Thesis\Results\hybrid_svm_metrics.csv", index=False)

feature_importance.head(10).to_csv(r"F:\Thesis\Results\hybrid_svm_top_features.csv", index=False)
print(f"💾 Metrics saved to: F:\\Thesis\\Results\\hybrid_svm_metrics.csv")
print(f"💾 Top features saved to: F:\\Thesis\\Results\\hybrid_svm_top_features.csv")