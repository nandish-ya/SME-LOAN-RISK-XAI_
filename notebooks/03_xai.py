import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ═══════════════════════════════════════════════════════════════════════
# SETUP — Load model and data
# ═══════════════════════════════════════════════════════════════════════
print("="*50)
print("PHASE 4 — Explainable AI with SHAP")
print("="*50)

# Load data
df = pd.read_csv("../data/raw_data.csv")
df.drop(columns=["LoanID"], inplace=True)

cat_cols = ["Education", "EmploymentType", "MaritalStatus",
            "HasMortgage", "HasDependents", "LoanPurpose", "HasCoSigner"]
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop(columns=["Default"])
y = df["Default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Load saved model
model = joblib.load("../backend/model.pkl")
print(" Model loaded")

# SHAP explainer — use a sample of 500 rows for speed
X_sample = X_test.sample(500, random_state=42)
explainer  = shap.Explainer(model, X_sample)
shap_values = explainer(X_sample)
print(" SHAP values computed")

# ═══════════════════════════════════════════════════════════════════════
# CHART 9 — SHAP Summary Bar (Global Feature Importance)
# ═══════════════════════════════════════════════════════════════════════
print("\nGenerating Chart 9 — Global Feature Importance...")

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_sample,
                  plot_type="bar", show=False,
                  color="#534AB7")
plt.title("Global Feature Importance (SHAP)",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart9_shap_global.png", dpi=150, bbox_inches="tight")
plt.show()
print(" Chart 9 saved")

# ═══════════════════════════════════════════════════════════════════════
# CHART 10 — SHAP Beeswarm (impact direction)
# ═══════════════════════════════════════════════════════════════════════
print("\nGenerating Chart 10 — SHAP Beeswarm...")

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_sample, show=False)
plt.title("SHAP Beeswarm — Feature Impact Direction",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart10_shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.show()
print(" Chart 10 saved")

# ═══════════════════════════════════════════════════════════════════════
# CHART 11 — Waterfall Chart (Single loan explanation)
# ═══════════════════════════════════════════════════════════════════════
print("\nGenerating Chart 11 — Single Loan Explanation...")

# Pick a high-risk loan (predicted default)
y_prob_sample = model.predict_proba(X_sample)[:, 1]
high_risk_idx = np.argmax(y_prob_sample)  # highest risk loan

plt.figure(figsize=(10, 6))
shap.waterfall_plot(shap_values[high_risk_idx], show=False)
plt.title(f"Why is this loan HIGH RISK? — Loan #{high_risk_idx}",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart11_shap_waterfall.png", dpi=150, bbox_inches="tight")
plt.show()
print(" Chart 11 saved")

# ═══════════════════════════════════════════════════════════════════════
# CHART 12 — Waterfall Chart (Low risk loan)
# ═══════════════════════════════════════════════════════════════════════
print("\nGenerating Chart 12 — Low Risk Loan Explanation...")

low_risk_idx = np.argmin(y_prob_sample)  # lowest risk loan

plt.figure(figsize=(10, 6))
shap.waterfall_plot(shap_values[low_risk_idx], show=False)
plt.title(f"Why is this loan LOW RISK? — Loan #{low_risk_idx}",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart12_shap_waterfall_low.png", dpi=150, bbox_inches="tight")
plt.show()
print(" Chart 12 saved")

# ═══════════════════════════════════════════════════════════════════════
# PLAIN ENGLISH EXPLANATION GENERATOR
# This function is what the backend API will use in Phase 5
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("PLAIN ENGLISH EXPLANATION GENERATOR")
print("="*50)

def explain_loan_in_english(loan_index, shap_vals, X_data, model):
    """
    Takes a loan record and returns a plain English explanation
    of why the model flagged it as high or low risk.
    """
    risk_prob   = model.predict_proba(X_data.iloc[[loan_index]])[:, 1][0]
    risk_label  = "HIGH RISK " if risk_prob > 0.5 else "LOW RISK "

    # Get top 3 factors driving the decision
    sv          = shap_vals[loan_index].values
    feature_names = X_data.columns.tolist()
    top_indices = np.argsort(np.abs(sv))[::-1][:3]

    explanations = []
    for i in top_indices:
        fname = feature_names[i]
        fval  = X_data.iloc[loan_index][fname]
        sval  = sv[i]
        direction = "increases" if sval > 0 else "decreases"

        # Human readable labels
        labels = {
            "CreditScore"    : f"Credit score of {fval:.0f}",
            "DTIRatio"       : f"Debt-to-income ratio of {fval:.2f}",
            "Income"         : f"Annual income of {fval:,.0f}",
            "LoanAmount"     : f"Loan amount of {fval:,.0f}",
            "InterestRate"   : f"Interest rate of {fval:.1f}%",
            "Age"            : f"Applicant age of {fval:.0f}",
            "MonthsEmployed" : f"Employment of {fval:.0f} months",
            "LoanTerm"       : f"Loan term of {fval:.0f} months",
            "NumCreditLines" : f"{fval:.0f} existing credit lines",
        }
        readable = labels.get(fname, f"{fname} = {fval:.2f}")
        explanations.append(f"  • {readable} {direction} default risk")

    print(f"\nLoan #{loan_index}")
    print(f"Risk Score : {risk_prob*100:.1f}%")
    print(f"Assessment : {risk_label}")
    print(f"Top reasons:")
    for e in explanations:
        print(e)
    return risk_prob, explanations

# Test on 3 loans
print("\n--- Testing on 3 different loans ---")
for idx in [high_risk_idx, low_risk_idx, 42]:
    explain_loan_in_english(idx, shap_values, X_sample, model)

# Save explainer for backend use
joblib.dump(explainer, "../backend/explainer.pkl")
print("\n Explainer saved = backend/explainer.pkl")

print("\n" + "="*50)
print(" Phase 4 complete — XAI layer built!")
print("   4 SHAP charts saved to data/")
print("   Plain English explanation function ready")
print("   explainer.pkl saved for API use")
print("="*50)