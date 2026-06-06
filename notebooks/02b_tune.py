import pandas as pd, joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

df = pd.read_csv("../data/raw_data.csv")
df.drop(columns=["LoanID"], inplace=True)

cat_cols = ["Education","EmploymentType","MaritalStatus",
            "HasMortgage","HasDependents","LoanPurpose","HasCoSigner"]
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop(columns=["Default"])
y = df["Default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# ── Tuned XGBoost ──────────────────────────────────────────
model = XGBClassifier(
    n_estimators     = 300,
    max_depth        = 6,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    scale_pos_weight = 7,      # handles imbalance
    random_state     = 42,
    eval_metric      = "logloss",
    n_jobs           = -1
)
print("Training tuned XGBoost — takes ~3 mins...")
model.fit(X_train_bal, y_train_bal)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

print(f"\nAUC-ROC : {roc_auc_score(y_test, y_prob):.4f}")
print(classification_report(y_test, y_pred,
      target_names=["No Default","Default"]))

joblib.dump(model, "../backend/model.pkl")
print("Tuned model saved = backend/model.pkl")