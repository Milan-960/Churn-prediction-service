"""Compare models, gate on quality, then save a versioned model."""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict

from .data import CACHE, split
from .model import CANDIDATES, CV, build

FLOORS = {"roc_auc": 0.83, "pr_auc": 0.63}
SLICE_BASELINE = Path("slice_baseline.json")
TOLERANCE = 0.02


def score(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p)}


def slice_auc(X, y, p):
    out = {}
    for col in ["Contract", "InternetService", "SeniorCitizen"]:
        for value in sorted(X[col].unique()):
            m = (X[col] == value).to_numpy()
            out[f"{col}={value}"] = float(roc_auc_score(y[m], p[m]))
    return out


def track(results):
    try:
        import mlflow
    except ImportError:  # the Docker image does not ship MLflow
        return
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("churn")
    for name, metrics in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name)
            mlflow.log_metrics(metrics)


def main():
    Xtr, Xte, ytr, yte = split()
    oof = {n: cross_val_predict(build(n), Xtr, ytr, cv=CV, method="predict_proba")[:, 1]
           for n in CANDIDATES}
    results = {n: score(ytr, p) for n, p in oof.items()}
    track(results)

    # Keep the simpler model unless boosting is clearly better.
    gain = results["boosting"]["pr_auc"] - results["logreg"]["pr_auc"]
    best = "boosting" if gain > 0.005 else "logreg"
    p = oof[best]
    slices = slice_auc(Xtr, ytr.to_numpy(), p)

    failed = [k for k, v in FLOORS.items() if results[best][k] < v]
    if SLICE_BASELINE.exists():
        base = json.loads(SLICE_BASELINE.read_text())
        failed += [s for s, v in base.items() if slices.get(s, 0) < v - TOLERANCE]
    else:
        SLICE_BASELINE.write_text(json.dumps(slices, indent=2))
    print(json.dumps({"cv": results, "selected": best, "slice_auc": slices}, indent=2))
    if failed:
        sys.exit(f"EVAL GATE FAILED: {failed}")

    grid = np.linspace(0.1, 0.9, 81)
    threshold = float(max(grid, key=lambda t: f1_score(ytr, p >= t)))
    model = build(best).fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    pred = prob >= threshold
    test = score(yte, prob) | {"recall": recall_score(yte, pred),
                               "precision": precision_score(yte, pred)}

    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    folder = Path("models") / version
    folder.mkdir(parents=True)
    joblib.dump(model, folder / "model.joblib")
    reference = {c: (float(Xtr[c].median()) if Xtr[c].dtype.kind in "if" else Xtr[c].mode()[0])
                 for c in Xtr.columns}
    meta = {"reference": reference, "version": version, "model": best, "threshold": threshold,
            "cv": results[best], "test": test,
            "data_sha256": hashlib.sha256(CACHE.read_bytes()).hexdigest()}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    Path("models/current.txt").write_text(version)
    print("EVAL GATE PASSED\n" + json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
