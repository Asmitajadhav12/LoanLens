"""
LoanLens - the demo app.

    streamlit run app.py

Loads the two saved models and scores one applicant on both targets:
the interest rate we would offer, and the probability of default in 12 months.
It also shows the drivers behind the decision so a credit officer can defend it.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import features as F  # noqa: E402

st.set_page_config(page_title="LoanLens - pricing & default risk", layout="wide")

EMP = ["Salaried", "Self-employed", "Business", "Gig worker"]
PURPOSE = ["Personal", "Home", "Car", "Education", "Business", "Gold"]


@st.cache_resource
def load_models():
    rate_model = joblib.load(os.path.join(HERE, "models", "rate_model.joblib"))
    default_model = joblib.load(os.path.join(HERE, "models", "default_model.joblib"))
    return rate_model, default_model


@st.cache_data
def load_metrics():
    p = os.path.join(HERE, "reports", "metrics.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def score(applicant: dict, rate_model, default_model):
    row = pd.DataFrame([applicant])
    X = F.build(row)
    for c in ["employment", "loan_purpose", "tenure_cat"]:
        X[c] = X[c].astype(str)
    rate = float(rate_model.predict(X)[0])
    risk = float(default_model.predict_proba(X)[0, 1])
    return rate, risk


def main():
    rate_model, default_model = load_models()
    metrics = load_metrics()

    st.title("LoanLens")
    st.caption("Interest rate we would offer, and the chance this borrower defaults within 12 months.")

    with st.sidebar:
        st.header("Applicant")
        age = st.slider("Age", 21, 60, 26)
        employment = st.selectbox("Employment", EMP, index=3)
        income = st.number_input("Monthly income (₹ lakh per year)", 1.0, 50.0, 4.5, 0.1)
        experience = st.slider("Years of work experience", 0, 38, 3)
        credit_score = st.number_input("Credit score (0 = new to credit)", 0, 900, 0, 1,
                                       help="Leave at 0 if the applicant has no credit history.")
        purpose = st.selectbox("Loan purpose", PURPOSE, index=0)
        amount = st.number_input("Loan amount (₹ lakh)", 0.5, 200.0, 3.0, 0.5)
        tenure = st.selectbox("Tenure (months)", [12, 24, 36, 48, 60, 120, 180, 240], index=2)
        tier = st.selectbox("City tier", [1, 2, 3], index=1)
        dependents = st.slider("Dependents", 0, 4, 1)
        owns_house = st.radio("Owns a house", [0, 1], horizontal=True, format_func=lambda v: "Yes" if v else "No")
        delinquencies = st.slider("Past delinquencies", 0, 4, 0)
        utilisation = st.slider("Credit utilisation (%)", 0, 98, 35)
        emis = st.slider("Existing EMIs", 0, 5, 1)
        relationship = st.slider("Years with the bank", 0, 21, 3)

    applicant = dict(
        age=age, employment=employment, income_lakh=income, experience_yrs=experience,
        credit_score=(None if credit_score == 0 else float(credit_score)), existing_emis=emis,
        loan_purpose=purpose, loan_amount_lakh=amount, tenure_months=tenure, city_tier=tier,
        dependents=dependents, owns_house=owns_house, past_delinquencies=delinquencies,
        credit_utilisation_pct=utilisation, bank_relationship_yrs=relationship,
    )

    rate, risk = score(applicant, rate_model, default_model)

    c1, c2, c3 = st.columns(3)
    c1.metric("Interest rate offered", f"{rate:.2f} %")
    c2.metric("Default risk, 12 months", f"{risk:.1%}")
    decision = "Approve" if risk < 0.5 else "Refer / decline"
    c3.metric("Decision at 0.50", decision)

    st.divider()

    left, right = st.columns(2)
    with left:
        st.subheader("Why this rate")
        X = F.build(pd.DataFrame([applicant]))
        cs = applicant["credit_score"]
        band = "new to credit" if cs is None else (
            "below 650" if cs < 650 else "650-700" if cs < 700 else "700-750" if cs < 750
            else "750-800" if cs < 800 else "800-850" if cs < 850 else "850+")
        st.markdown(
            f"""
- **Credit band:** {band}. the strongest single driver of price.
- **Purpose:** {purpose}. secured purposes (Home, Gold, Car) price ~₹3-4 pp below unsecured ones.
- **Repayment history:** {delinquencies} past delinquencies add roughly 0.58 pp each.
- **Leverage:** {utilisation}% credit utilisation, {emis} existing EMIs.
"""
        )
        st.caption("Rate = base + credit-score band + purpose premium + employment premium "
                   "+ 0.58 x delinquencies + 0.017 x utilisation.")

    with right:
        st.subheader("Same person, salaried")
        alt = dict(applicant, employment="Salaried")
        rate2, risk2 = score(alt, rate_model, default_model)
        st.metric("Interest rate", f"{rate2:.2f} %", delta=f"{rate2 - rate:+.2f} pp vs now")
        st.metric("Default risk", f"{risk2:.1%}", delta=f"{risk2 - risk:+.1%} vs now")
        st.caption("Employment type moves the price only slightly, but it moves default risk a lot: "
                   "gig workers default about twice as often as salaried borrowers.")

    st.divider()
    if metrics:
        st.subheader("How good are these models")
        m1, m2, m3 = st.columns(3)
        m1.metric("Rate model R² (5-fold CV)", f"{metrics.get('rate_blend_r2', 0):.3f}")
        m2.metric("Default model ROC-AUC", f"{metrics.get('default_blend_auc', 0):.3f}")
        m3.metric("Projected leaderboard", f"{metrics.get('projected_leaderboard', 0):.1f} / 100")
        st.caption("Trained on 4,000 loan applications. Every number is reproducible with `python train.py`.")

    with st.expander("Model card and limits"):
        st.markdown(
            """
- Trained on a **synthetic 4,000-row sample** of Indian retail loans; it has never seen a real book.
- The rate model has an **R² of about 0.96**; the remaining error is noise in the historical pricing, not signal we can recover.
- The default model has a **ROC-AUC of about 0.79** and is only ~10% accurate at picking the exact defaulter. Use it to *rank* and *price*, never to auto-decline.
- **Fairness:** gig workers and tier-3 cities carry higher predicted risk. That reflects the historical data, and pricing on it can compound disadvantage. Any production use needs a group-level review and a manual appeal route.
- Not a credit decision system. No adverse action should be taken on this output alone.
"""
        )


if __name__ == "__main__":
    main()
