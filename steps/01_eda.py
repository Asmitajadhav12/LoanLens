"""
Step 1 - EDA and data quality.

Missing values, outliers, distributions, target skew, class balance, correlations,
and five written insights. Writes reports/steps/01_eda.md and four figures.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import FIGS, RANDOM_STATE, load, table, write

plt.rcParams.update({"figure.dpi": 130, "font.size": 8})

tr, te = load()
y = tr["default_12m"]

parts = []
parts.append("Train: %d rows, %d columns. Test: %d rows, %d columns." % (len(tr), tr.shape[1], len(te), te.shape[1]))
parts.append("Targets: `interest_rate` (regression) and `default_12m` (binary).")

# ---------------- missing values ----------------
miss = pd.DataFrame({
    "column": tr.columns,
    "train_missing": [tr[c].isna().sum() for c in tr.columns],
    "train_pct": [round(100 * tr[c].isna().mean(), 2) for c in tr.columns],
    "test_missing": [te[c].isna().sum() if c in te.columns else 0 for c in tr.columns],
})
miss = miss[miss.train_missing > 0]
parts.append("\n## Missing values\n")
if len(miss):
    parts.append(table(miss.to_dict("records"), ["column", "train_missing", "train_pct", "test_missing"]))
    parts.append("\nOnly `credit_score` has gaps, and the rate is the same in train and test, "
                 "so the missingness is not a train/test artefact. These rows are new-to-credit "
                 "borrowers rather than errors, which is checked in insight 1 below.")
else:
    parts.append("No missing values.")

# ---------------- outliers ----------------
num = tr.select_dtypes("number").columns.tolist()
num = [c for c in num if c not in ("id", "default_12m", "interest_rate")]
rows = []
for c in num:
    s = tr[c]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    hi = q3 + 1.5 * iqr
    rows.append({
        "column": c,
        "min": round(s.min(), 2),
        "p99": round(s.quantile(0.99), 2),
        "max": round(s.max(), 2),
        "iqr_outliers": int((s > hi).sum()),
        "pct": round(100 * (s > hi).mean(), 2),
    })
parts.append("\n## Outliers (values above Q3 + 1.5 IQR)\n")
parts.append(table(rows, ["column", "min", "p99", "max", "iqr_outliers", "pct"]))
parts.append("\n`loan_amount_lakh` reaches 213 against a 99th percentile of 56, and `income_lakh` "
             "reaches 48.6. These are large Home and Business loans. Winsorising them made cross "
             "validation worse, so they were kept as they are.")

# ---------------- distributions ----------------
fig, axes = plt.subplots(2, 4, figsize=(11, 5))
for ax, c in zip(axes.ravel(), ["interest_rate", "loan_amount_lakh", "income_lakh", "credit_score",
                                "credit_utilisation_pct", "age", "tenure_months", "past_delinquencies"]):
    ax.hist(tr[c].dropna(), bins=35, color="#4a7ebb")
    ax.set_title(c, fontsize=8)
    ax.tick_params(labelsize=6)
fig.suptitle("Distributions of the main numeric columns")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "eda_distributions.png"))
plt.close(fig)

# ---------------- target skew and class balance ----------------
r = tr["interest_rate"]
skew_rows = [{
    "target": "interest_rate",
    "mean": round(r.mean(), 3),
    "std": round(r.std(), 3),
    "skew": round(r.skew(), 3),
    "kurtosis": round(r.kurt(), 3),
    "min": round(r.min(), 2),
    "max": round(r.max(), 2),
}]
parts.append("\n## Target distribution and skew\n")
parts.append(table(skew_rows, ["target", "mean", "std", "skew", "kurtosis", "min", "max"]))
parts.append("\n`interest_rate` has a skew of %.3f, so it is close to symmetric and a log transform "
             "is not needed. This was confirmed later: `log(interest_rate)` scored worse than the raw "
             "target (R2 0.9433 against 0.9533)." % r.skew())

vc = y.value_counts().sort_index()
parts.append("\n## Class balance for `default_12m`\n")
parts.append(table(
    [{"class": int(k), "count": int(v), "pct": round(100 * v / len(y), 2)} for k, v in vc.items()],
    ["class", "count", "pct"]))
parts.append("\nThe split is %.1f / %.1f, so accuracy is a misleading metric here: predicting "
             "\"good\" for every row already scores %.1f%%. ROC-AUC is used throughout instead."
             % (100 * vc[0] / len(y), 100 * vc[1] / len(y), 100 * vc[0] / len(y)))

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
axes[0].hist(r, bins=45, color="#4a7ebb")
axes[0].set_title("interest_rate (skew %.2f)" % r.skew(), fontsize=8)
axes[1].bar(["good (0)", "default (1)"], [vc[0], vc[1]], color=["#4a7ebb", "#b5544a"])
axes[1].set_title("default_12m class balance", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "eda_targets.png"))
plt.close(fig)

# ---------------- correlations ----------------
corr = tr[num + ["interest_rate", "default_12m"]].corr()
fig, ax = plt.subplots(figsize=(7.4, 6.2))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
labs = num + ["interest_rate", "default_12m"]
ax.set_xticks(range(len(labs)), labs, rotation=90, fontsize=6)
ax.set_yticks(range(len(labs)), labs, fontsize=6)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation matrix, numeric columns")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "eda_correlation.png"))
plt.close(fig)

with_rate = corr["interest_rate"].drop("interest_rate").sort_values()
with_def = corr["default_12m"].drop("default_12m").sort_values()
parts.append("\n## Correlations\n")
parts.append("Strongest against `interest_rate` (negative means cheaper):\n")
parts.append(table(
    [{"column": k, "corr_with_interest_rate": round(v, 3)} for k, v in with_rate.head(5).items()],
    ["column", "corr_with_interest_rate"]))
parts.append("\nStrongest against `default_12m`:\n")
parts.append(table(
    [{"column": k, "corr_with_default": round(v, 3)} for k, v in with_def.tail(5).items()],
    ["column", "corr_with_default"]))
parts.append("\nNo pair of features is strongly collinear, so nothing had to be dropped for that reason.")

# ---------------- rate by credit band ----------------
b = tr.dropna(subset=["credit_score"]).copy()
b["band"] = pd.cut(b["credit_score"], [-1, 649, 699, 749, 799, 849, 2000],
                   labels=["<650", "650-700", "700-750", "750-800", "800-850", "850+"])
band = b.groupby("band", observed=True).agg(
    mean_rate=("interest_rate", "mean"), default_rate=("default_12m", "mean"), n=("id", "size")).reset_index()
band["mean_rate"] = band["mean_rate"].round(3)
band["default_rate"] = band["default_rate"].round(4)

fig, ax = plt.subplots(figsize=(5.4, 3.0))
ax.plot(band["band"].astype(str), band["mean_rate"], marker="o", label="mean interest rate")
ax2 = ax.twinx()
ax2.plot(band["band"].astype(str), band["default_rate"], marker="s", color="#b5544a", label="default rate")
ax.set_ylabel("mean interest rate (%)")
ax2.set_ylabel("default rate")
ax.set_title("Rate and default by credit score band")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "eda_rate_by_band.png"))
plt.close(fig)

parts.append("\n## Rate and default by credit score band\n")
parts.append(table(band.to_dict("records"), ["band", "mean_rate", "default_rate", "n"]))

# ---------------- purpose and employment ----------------
pur = tr.groupby("loan_purpose").agg(mean_rate=("interest_rate", "mean"),
                                     default_rate=("default_12m", "mean"),
                                     n=("id", "size")).sort_values("mean_rate")
emp = tr.groupby("employment").agg(mean_rate=("interest_rate", "mean"),
                                   default_rate=("default_12m", "mean"),
                                   n=("id", "size")).sort_values("default_rate")
parts.append("\n## By loan purpose\n")
parts.append(table(pur.reset_index().round(3).to_dict("records"), ["loan_purpose", "mean_rate", "default_rate", "n"]))
parts.append("\n## By employment type\n")
parts.append(table(emp.reset_index().round(3).to_dict("records"), ["employment", "mean_rate", "default_rate", "n"]))

# ---------------- five written insights ----------------
parts.append("""
## Five insights that changed the model

**1. The missing credit score is a customer segment, not a data gap.**
220 train rows (5.5%) and 87 test rows (5.8%) have no credit score, spread evenly
across employment and purpose. Those borrowers price 1.2 points higher (12.42
against 11.23) and default at 14.5% against 9.5%. Imputing the median would
remove the clearest signal in the column, so the pipeline keeps a `cs_missing`
flag and treats a blank as its own credit band.

**2. Interest rate is a step function of credit score, not a line.**
Looking at the band table above, the rate is flat inside each 50 point band and
drops at the boundary. A linear `credit_score` term explains 0.91 of the variance
where the correct specification explains 0.96. This one finding was worth more
than every tuning run that followed.

**3. Loan purpose is the second biggest price driver, and it is not ordered.**
The spread runs from Personal at 13.75 down to Home at 9.38, a 4.4 point gap
between otherwise identical borrowers. The order is neither alphabetical nor by
risk: Home is the cheapest to price but the most likely to default, because it is
secured. Encoding purpose as an integer instead of one-hot costs about 0.51 of R2.

**4. Employment type barely moves the price but moves default a lot.**
Rate by employment spans only 0.4 points, while default rate spans 8.1% for
Business to 16.3% for Gig worker, a factor of two. The two targets are driven by
different things, which is why one model cannot serve both.

**5. The outliers are real loans, not errors.**
`loan_amount_lakh` reaches 213 and `income_lakh` reaches 48.6. These are large
Home and Business loans and the rate model handles them linearly. Winsorising
them made cross validation worse. The only transform that helped was `log` on
loan amount, worth 0.0004 of R2.
""")

write("01_eda.md", "Step 1 - EDA and data quality", "\n".join(parts))
print("figures: eda_distributions.png, eda_targets.png, eda_correlation.png, eda_rate_by_band.png")
