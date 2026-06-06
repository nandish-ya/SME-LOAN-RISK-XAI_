import os
import numpy as np
import pandas as pd
import joblib
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE      = os.path.dirname(os.path.abspath(__file__))
model     = joblib.load(os.path.join(BASE, "model.pkl"))
explainer = joblib.load(os.path.join(BASE, "explainer.pkl"))
features  = joblib.load(os.path.join(BASE, "feature_names.pkl"))

app = FastAPI(title="SME Loan Risk API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class LoanApplication(BaseModel):
    Age:int; Income:float; LoanAmount:float; CreditScore:int
    MonthsEmployed:int; NumCreditLines:int; InterestRate:float
    LoanTerm:int; DTIRatio:float; Education:int; EmploymentType:int
    MaritalStatus:int; HasMortgage:int; HasDependents:int
    LoanPurpose:int; HasCoSigner:int

LABELS = {
    "CreditScore"    : lambda v: f"Credit score of {v:.0f}",
    "DTIRatio"       : lambda v: f"Debt-to-income ratio of {v:.2f}",
    "Income"         : lambda v: f"Annual income of Rs.{v:,.0f}",
    "LoanAmount"     : lambda v: f"Loan amount of Rs.{v:,.0f}",
    "InterestRate"   : lambda v: f"Interest rate of {v:.1f}%",
    "Age"            : lambda v: f"Applicant age of {v:.0f}",
    "MonthsEmployed" : lambda v: f"Employment of {v:.0f} months",
    "LoanTerm"       : lambda v: f"Loan term of {v:.0f} months",
    "NumCreditLines" : lambda v: f"{v:.0f} existing credit lines",
    "HasMortgage"    : lambda v: f"{'Has' if v else 'No'} existing mortgage",
    "HasDependents"  : lambda v: f"{'Has' if v else 'No'} dependents",
    "HasCoSigner"    : lambda v: f"{'Has' if v else 'No'} co-signer",
}

def build_explanation(shap_vals, input_df):
    sv = shap_vals[0].values
    top3 = np.argsort(np.abs(sv))[::-1][:3]
    reasons = []
    for i in top3:
        fname = features[i]; fval = input_df.iloc[0][fname]; sval = sv[i]
        direction = "increases" if sval > 0 else "decreases"
        readable = LABELS.get(fname, lambda v: f"{fname} = {v:.2f}")(fval)
        reasons.append({"factor":fname,"value":float(fval),"impact":float(sval),
                        "direction":direction,"sentence":f"{readable} {direction} default risk"})
    return reasons

@app.get("/")
def root(): return {"message": "SME Loan Risk API is running!"}

@app.get("/health")
def health(): return {"status":"ok","model":"XGBoost","version":"1.0"}

@app.post("/predict")
def predict(loan: LoanApplication):
    input_dict = {f:getattr(loan,f) for f in features}
    input_df   = pd.DataFrame([input_dict])[features]
    risk_prob  = float(model.predict_proba(input_df)[:,1][0])
    risk_score = round(risk_prob*100,1)
    risk_label = "HIGH RISK" if risk_prob>0.5 else "LOW RISK"
    shap_vals  = explainer(input_df)
    reasons    = build_explanation(shap_vals, input_df)
    level = "danger" if risk_score>=70 else "warning" if risk_score>=40 else "safe"
    return {"risk_score":risk_score,"risk_label":risk_label,"risk_level":level,
            "explanation":reasons,
            "summary":f"This loan has a {risk_score}% probability of default. "
                      f"Top factors: {', '.join([r['sentence'] for r in reasons])}."}
