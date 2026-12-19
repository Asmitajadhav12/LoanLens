"""
LoanLens - fairness check, error analysis and the approval-threshold cost curve.

Run after train.py:

    python fairness.py

Reads the saved models, rebuilds out-of-fold predictions on train.csv, and writes

    reports/fairness.csv            risk + error rates by employment type and city tier
    reports/threshold_analysis.csv  cost curve over approval thresholds
    reports/figures/fairness.png
    reports/figures/threshold.png
"""
from __future__ import annotations

import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import features as F  # noqa: E402

from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

REPORT_DIR = os.path.join(HERE, "reports")
FIG_DIR = os.path.join(REPORT_DIR, "figures")

# ---- business economics ------------------------------------------------------
# Approve a good borrower  -> earn net interest income over the life of the loan.
# Approve a bad borrower   -> lose the loss given default.
# Reject anyone            -> earn nothing.
# Net interest income is approximated on the average outstanding balance:
#   (lending rate - funding cost) x tenure in years x AVERAGE_BALANCE x principal
LGD = 0.60             # 60% of principal lost on default (unsecured retail, post-recovery)
FUNDING_COST = 0.07    # what the bank pays for its money, 7% a year
AVERAGE_BALANCE = 0.55  # a reducing-balance loan averages ~55% of principal outstanding


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    train = pd.read_csv(os.path.join(HERE, "train.csv"))
    X = F.build(train)
    for c in ["employment", "loan_purpose", "tenure_cat"]:
        X[c] = X[c].astype(str)

    y = train["default_12m"].values
    rate = train["interest_rate"].values

    clf = joblib.load(os.path.join(HERE, "models", "default_model.joblib"))
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    p = cross_val_predict(clf, X, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
    train["risk"] = p

    # ---------------- fairness by employment type and city tier ----------------
    rows = []
    for col in ["employment", "city_tier"]:
        for grp, d in train.groupby(col):
            n = len(d)
            act = d.default_12m.mean()
            pred_risk = d.risk.mean()
            # approve if risk < 0.5
            approve = d.risk < 0.5
            approved = approve.sum()
            # among approved: what share actually defaulted (bad approval rate)
            bad_approve = (d.loc[approve, "default_12m"].mean() if approved else np.nan)
            # among rejected: what share would have repaid (good rejects)
            rej = ~approve
            good_reject = ((d.loc[rej, "default_12m"] == 0).mean() if rej.sum() else np.nan)
            # AUC within the group
            auc = roc_auc_score(d.default_12m, d.risk) if d.default_12m.nunique() == 2 else np.nan
            rows.append(
                {
                    "group_by": col,
                    "group": str(grp),
                    "n": n,
                    "actual_default_rate": round(act, 4),
                    "mean_predicted_risk": round(pred_risk, 4),
                    "calibration_gap": round(pred_risk - act, 4),
                    "approval_rate": round(approved / n, 4),
                    "bad_approval_rate": round(bad_approve, 4) if bad_approve == bad_approve else np.nan,
                    "good_rejection_rate": round(good_reject, 4) if good_reject == good_reject else np.nan,
                    "within_group_auc": round(auc, 4) if auc == auc else np.nan,
                }
            )
    fair = pd.DataFrame(rows)
    fair.to_csv(os.path.join(REPORT_DIR, "fairness.csv"), index=False)
    print("\n=== Fairness check (out-of-fold predictions, approve if risk < 0.50) ===")
    print(fair.to_string(index=False))

    # ---------------- approval threshold vs expected profit -------------------
    principal = train["loan_amount_lakh"].values * 1e5
    years = train["tenure_months"].values / 12.0
    nii = (rate / 100.0 - FUNDING_COST) * years * AVERAGE_BALANCE * principal
    nii = np.clip(nii, 1e3, None)          # never assume a negative-margin loan
    loss = LGD * principal

    rows = []
    for t in np.round(np.arange(0.02, 0.71, 0.01), 3):
        approve = p < t
        approved_default = approve & (y == 1)
        approved_good = approve & (y == 0)
        profit_good = nii[approved_good].sum()
        cost_default = loss[approved_default].sum()
        rows.append(
            {
                "threshold": t,
                "approval_rate": round(approve.mean(), 4),
                "defaults_approved": int(approved_default.sum()),
                "good_borrowers_rejected": int((~approve & (y == 0)).sum()),
                "interest_income_cr": round(profit_good / 1e7, 3),
                "default_loss_cr": round(cost_default / 1e7, 3),
                "net_profit_cr": round((profit_good - cost_default) / 1e7, 3),
            }
        )
    th = pd.DataFrame(rows)
    th.to_csv(os.path.join(REPORT_DIR, "threshold_analysis.csv"), index=False)
    best = th.loc[th.net_profit_cr.idxmin() if th.net_profit_cr.max() < 0 else th.net_profit_cr.idxmax()]
    print("\n=== Approval threshold that maximises expected profit ===")
    print(best.to_string())
    print("\n  at the naive 0.50 threshold:")
    print(th.iloc[(th.threshold - 0.5).abs().argsort()[:1]].to_string(index=False))
    print(f"\n  profit gain from moving 0.50 -> {best.threshold:.2f}: "
          f"{best.net_profit_cr - float(th.iloc[(th.threshold-0.5).abs().argsort()[:1]].net_profit_cr.iloc[0]):+.2f} cr")

    # break-even PD implied by the economics
    med_nii = float(np.median(nii / principal))
    print(f"  median net interest income as % of principal: {med_nii:.3%}")
    print(f"  break-even PD = NII/(NII+LGD) = {med_nii/(med_nii+LGD):.3%}")

    # ---------------- figures --------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 8})

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for ax, col in zip(axes, ["employment", "city_tier"]):
        d = fair[fair.group_by == col]
        x = np.arange(len(d))
        ax.bar(x - 0.2, d.actual_default_rate, 0.4, label="actual default rate")
        ax.bar(x + 0.2, d.mean_predicted_risk, 0.4, label="mean predicted risk")
        ax.set_xticks(x, d.group, rotation=20, ha="right")
        ax.set_title(f"Calibration by {col}")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fairness.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(th.threshold, th.interest_income_cr, label="interest income from approved good loans")
    ax.plot(th.threshold, th.default_loss_cr, label="loss from approved defaults")
    ax.plot(th.threshold, th.net_profit_cr, lw=2, label="net profit")
    ax.axvline(0.5, ls="--", lw=0.8, color="grey", label="naive 0.50")
    ax.axvline(best.threshold, ls=":", lw=1, color="black", label=f"optimal {best.threshold:.2f}")
    ax.set_xlabel("approve if predicted risk < threshold")
    ax.set_ylabel("₹ crore on the 4,000-row train sample")
    ax.set_title("Approval threshold: interest income vs default loss")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "threshold.png"))
    plt.close(fig)

    print(f"\nwrote reports/fairness.csv, reports/threshold_analysis.csv, 2 figures")


if __name__ == "__main__":
    main()
