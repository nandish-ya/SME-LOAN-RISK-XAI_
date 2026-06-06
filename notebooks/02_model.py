import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

sns.set_theme(style="whitegrid")

# ═══════════════════════════════════════════════════════════════════════
# STEP 1 — Load & Prepare Data
# ═══════════════════════════════════════════════════════════════════════
print("="*50)
print("STEP 1 — Loading and preparing data...")
print("="*50)

df = pd.read_csv("../data/raw_data.csv")

# Drop LoanID — not useful for prediction
df.drop(columns=["LoanID"], inplace=True)

# Encode categorical columns (convert text → numbers)
cat_cols = ["Education", "EmploymentType", "MaritalStatus",
            "HasMortgage", "HasDependents", "LoanPurpose", "HasCoSigner"]

le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

print(f" Data prepared: {df.shape}")
print(f"   Features used: {df.shape[1] - 1}")

# ═══════════════════════════════════════════════════════════════════════
# STEP 2 — Split Features and Target
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("STEP 2 — Splitting features and target...")
print("="*50)

X = df.drop(columns=["Default"])
y = df["Default"]

print(f" Features (X): {X.shape}")
print(f"   Target  (y): {y.shape}")
print(f"   Class balance before SMOTE:")
print(f"   No Default: {(y==0).sum():,} | Default: {(y==1).sum():,}")

# ═══════════════════════════════════════════════════════════════════════
# STEP 3 — Train/Test Split
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("STEP 3 — Train/Test split (80/20)...")
print("="*50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f" Training set : {X_train.shape[0]:,} rows")
print(f"   Test set     : {X_test.shape[0]:,} rows")

# ═══════════════════════════════════════════════════════════════════════
# STEP 4 — Apply SMOTE (fix class imbalance)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("STEP 4 — Applying SMOTE to balance classes...")
print("="*50)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print(f" After SMOTE:")
print(f"   No Default: {(y_train_bal==0).sum():,} | Default: {(y_train_bal==1).sum():,}")

# ═══════════════════════════════════════════════════════════════════════
# STEP 5 — Train 3 Models and Compare
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("STEP 5 — Training 3 models...")
print("="*50)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost"            : XGBClassifier(n_estimators=100, random_state=42,
                                         use_label_encoder=False,
                                         eval_metric="logloss", n_jobs=-1)
}

results = {}

for name, model in models.items():
    print(f"\n   Training {name}...")
    model.fit(X_train_bal, y_train_bal)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    results[name] = {
        "model"    : model,
        "auc"      : auc,
        "f1"       : report["1"]["f1-score"],
        "precision": report["1"]["precision"],
        "recall"   : report["1"]["recall"],
        "y_pred"   : y_pred,
        "y_prob"   : y_prob,
    }
    print(f"    {name} — AUC: {auc:.4f} | F1: {report['1']['f1-score']:.4f}")

# ═══════════════════════════════════════════════════════════════════════
# STEP 6 — Compare Models (Chart)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("STEP 6 — Comparing models...")
print("="*50)

metrics   = ["auc", "f1", "precision", "recall"]
m_labels  = ["AUC-ROC", "F1 Score", "Precision", "Recall"]
model_names = list(results.keys())
colors    = ["#185FA5", "#1D9E75", "#534AB7"]

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
for i, (metric, label) in enumerate(zip(metrics, m_labels)):
    vals = [results[m][metric] for m in model_names]
    bars = axes[i].bar(model_names, vals, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, vals):
        axes[i].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.005,
                     f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
    axes[i].set_title(label, fontsize=12, fontweight="bold")
    axes[i].set_ylim(0, 1.15)
    axes[i].tick_params(axis="x", rotation=20)

fig.suptitle("Model Comparison — All 3 Models", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart6_model_comparison.png", dpi=150)
plt.show()
print(" Chart 6 saved")

# ═══════════════════════════════════════════════════════════════════════
# STEP 7 — ROC Curve
# ═══════════════════════════════════════════════════════════════════════
plt.figure(figsize=(8, 6))
for name, color in zip(model_names, colors):
    fpr, tpr, _ = roc_curve(y_test, results[name]["y_prob"])
    plt.plot(fpr, tpr, color=color, lw=2,
             label=f"{name} (AUC = {results[name]['auc']:.3f})")
plt.plot([0,1],[0,1],"k--", lw=1, label="Random baseline")
plt.xlabel("False Positive Rate", fontsize=11)
plt.ylabel("True Positive Rate", fontsize=11)
plt.title("ROC Curve — All Models", fontsize=13, fontweight="bold")
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("../data/chart7_roc_curve.png", dpi=150)
plt.show()
print(" Chart 7 saved")

# ═══════════════════════════════════════════════════════════════════════
# STEP 8 — Best Model Confusion Matrix
# ═══════════════════════════════════════════════════════════════════════
best_name  = max(results, key=lambda x: results[x]["auc"])
best_model = results[best_name]["model"]
best_pred  = results[best_name]["y_pred"]

print(f"\n Best model: {best_name} (AUC: {results[best_name]['auc']:.4f})")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix(y_test, best_pred),
    display_labels=["No Default", "Default"]
).plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart8_confusion_matrix.png", dpi=150)
plt.show()
print(" Chart 8 saved")

# ═══════════════════════════════════════════════════════════════════════
# STEP 9 — Save Best Model
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("STEP 9 — Saving best model...")
print("="*50)

joblib.dump(best_model, "../backend/model.pkl")
joblib.dump(X.columns.tolist(), "../backend/feature_names.pkl")
print(f" Model saved = backend/model.pkl")
print(f" Features saved = backend/feature_names.pkl")

# ═══════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print(" MODEL TRAINING SUMMARY")
print("="*50)
for name in model_names:
    r = results[name]
    print(f"\n  {name}")
    print(f"    AUC-ROC  : {r['auc']:.4f}")
    print(f"    F1 Score : {r['f1']:.4f}")
    print(f"    Precision: {r['precision']:.4f}")
    print(f"    Recall   : {r['recall']:.4f}")
print("\n" + "="*50)
print(f" Winner: {best_name}")
print("="*50)
print(" Phase 3 complete — model trained and saved!")