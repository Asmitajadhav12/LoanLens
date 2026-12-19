"""Feature engineering for LoanLens. Everything here is stateless -> leak-free inside a Pipeline."""
import numpy as np
import pandas as pd

CS_BINS = [-np.inf, 650, 700, 750, 800, 850, np.inf]   # rate moves in 50-pt steps
CS_LABELS = [0, 1, 2, 3, 4, 5]
EMP = ["Salaried", "Self-employed", "Business", "Gig worker"]
PURPOSE = ["Personal", "Home", "Car", "Education", "Business", "Gold"]


def emi(principal, annual_rate_pct, months):
    """Standard reducing-balance EMI, principal in rupees."""
    r = annual_rate_pct / 1200.0
    r = np.where(r <= 0, 1e-6, r)
    return principal * r * (1 + r) ** months / ((1 + r) ** months - 1)


def build(df, ref_rate=12.0):
    X = pd.DataFrame(index=df.index)
    inc = df["income_lakh"].clip(lower=0.5)
    amt = df["loan_amount_lakh"].clip(lower=0.1)
    cs = df["credit_score"]
    cs_f = cs.fillna(cs.median() if cs.notna().any() else 745.0)

    # ---- raw numerics
    for c in ["age", "income_lakh", "experience_yrs", "loan_amount_lakh", "tenure_months",
              "city_tier", "dependents", "owns_house", "past_delinquencies",
              "credit_utilisation_pct", "bank_relationship_yrs", "existing_emis"]:
        X[c] = df[c]

    # ---- credit score: missing flag, step band, smooth versions
    X["cs_missing"] = cs.isna().astype(int)
    X["credit_score"] = cs_f
    X["cs_band"] = pd.cut(cs_f, CS_BINS, labels=CS_LABELS).astype(int)
    X["cs_inv"] = 1000.0 / cs_f
    X["cs_sq"] = (cs_f / 100.0) ** 2
    X["cs_below_650"] = (cs_f < 650).astype(int)
    X["cs_above_800"] = (cs_f >= 800).astype(int)

    # ---- affordability: EMI, FOIR, LTI
    X["emi"] = emi(amt * 1e5, ref_rate, df["tenure_months"].clip(lower=6))
    X["emi_to_income"] = X["emi"] / (inc * 1e5)                       # monthly EMI / monthly income
    X["foir"] = X["emi"] / (inc * 1e5) + 0.03 * df["existing_emis"]   # + assumed existing obligations
    X["loan_to_income"] = amt / inc
    X["log_loan_amount"] = np.log1p(amt)
    X["log_income"] = np.log1p(inc)
    X["income_per_head"] = inc / (df["dependents"] + 1)
    X["loan_per_month"] = amt / df["tenure_months"].clip(lower=6)
    X["tenure_yrs"] = df["tenure_months"] / 12.0
    X["amt_x_tenure"] = np.log1p(amt * df["tenure_months"])

    # ---- behaviour / stability
    X["delinq_flag"] = (df["past_delinquencies"] > 0).astype(int)
    X["delinq_x_util"] = df["past_delinquencies"] * df["credit_utilisation_pct"]
    X["util_band"] = pd.cut(df["credit_utilisation_pct"], [-1, 20, 40, 60, 101], labels=[0, 1, 2, 3]).astype(int)
    X["high_util"] = (df["credit_utilisation_pct"] > 60).astype(int)
    X["exp_ratio"] = df["experience_yrs"] / df["age"].clip(lower=18)
    X["age_minus_exp"] = df["age"] - df["experience_yrs"]
    X["rel_per_age"] = df["bank_relationship_yrs"] / df["age"].clip(lower=18)
    X["no_rel"] = (df["bank_relationship_yrs"] == 0).astype(int)

    X["tenure_cat"] = df["tenure_months"].astype(str)

    # ---- categoricals (fixed categories so train/test align)
    X["employment"] = pd.Categorical(df["employment"], categories=EMP)
    X["loan_purpose"] = pd.Categorical(df["loan_purpose"], categories=PURPOSE)
    # employment risk ordering learned from EDA (Business < Salaried < Self < Gig)
    risk = {"Business": 0, "Salaried": 1, "Self-employed": 2, "Gig worker": 3}
    X["emp_risk"] = df["employment"].map(risk).fillna(1)
    # purpose risk ordering
    prisk = {"Gold": 0, "Education": 1, "Car": 2, "Business": 3, "Personal": 4, "Home": 5}
    X["purpose_risk"] = df["loan_purpose"].map(prisk).fillna(3)
    X["emp_x_purpose"] = X["emp_risk"] * 10 + X["purpose_risk"]
    return X


TARGETS = ["interest_rate", "default_12m"]
