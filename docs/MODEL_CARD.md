# Model card
**Use:** portfolio demo ranking customers by churn risk. Not for real decisions about people.
**Model:** histogram gradient boosting.

| Metric | CV | Holdout |
|---|---|---|
| ROC-AUC | 0.848 | 0.846 |
| PR-AUC | 0.667 | 0.663 |
| Brier | 0.134 | 0.135 |

**Weaker groups (CV ROC-AUC):** two-year contracts 0.72, one-year 0.72, month-to-month 0.76.

**Caveats:** single sample dataset with no time split. Inputs include gender and senior status; a real deployment needs a fairness review. Brier score is reported, but no calibration curve was checked.
