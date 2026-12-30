# Architecture

    data -> src/train.py -> quality and slice gate -> models/<version>/ -> FastAPI -> UI

## Decisions
- Preprocessing is inside the sklearn pipeline, so training and serving cannot drift apart and folds do not leak.
- Boosting replaces logistic regression only if CV PR-AUC improves by more than 0.005.
- Model choice and threshold use out-of-fold training predictions, not the test set.
- The gate fails on low overall scores, or if a customer group's AUC drops more than 0.02 below `slice_baseline.json`.
- Each model is stored with metadata and a data hash. `models/current.txt` names the live one.

## Rollback (local)
Put an older version name in `models/current.txt` and restart. The Docker image holds the model built into it, so roll back by running an older image.

## Limits
No authentication, rate limiting, drift monitoring or remote model registry.
