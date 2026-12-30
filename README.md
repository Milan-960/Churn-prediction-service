# Churn prediction service

Predicts which telecom customers are likely to leave, and serves the prediction through a web UI and REST API.

Screenshots: save them in docs/images/, then move these two lines outside this comment.
![Web UI](docs/images/ui.png)

![API docs](docs/images/api.png)

## Highlights

- **Leakage-aware evaluation:** preprocessing is fitted inside each cross-validation fold.
- **Quality gate:** training fails if overall scores, or a customer group's score, fall too far.
- **Versioned models:** each one is saved with its metrics and a data hash.
- **Served and tested:** FastAPI with input validation, a web UI, Docker and a CI workflow.

## How it works

```mermaid
flowchart LR
    D[Telco data] --> T[Train and compare] --> G{Quality gate}
    G -- pass --> M[(Versioned model)] --> A[FastAPI] --> U[Web UI]
    G -- fail --> X[Stop the build]
```

## Results

| Metric                        | Cross-validation | Holdout |
| ----------------------------- | ---------------- | ------- |
| ROC-AUC                       | 0.848            | 0.846   |
| PR-AUC                        | 0.667            | 0.663   |
| Brier score (lower is better) | 0.134            | 0.135   |

Gradient boosting was selected over logistic regression (CV PR-AUC 0.667 vs 0.658). Ranking is weaker within one-year and two-year contracts (CV ROC-AUC about 0.72).

## Quick start

    docker compose up --build

Then open the [UI](http://localhost:8000) or the [API docs](http://localhost:8000/docs). The first build needs internet access.

To run without Docker, see [Development](docs/DEVELOPMENT.md).

## Project layout

| Path                 | Contents                                         |
| -------------------- | ------------------------------------------------ |
| `src/`               | Data loading, model pipelines, training and gate |
| `app/`               | API and web UI                                   |
| `tests/`             | Leakage and API tests                            |
| `.github/workflows/` | CI: train, test, build image                     |
| `docs/`              | Detailed documentation                           |

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Model card](docs/MODEL_CARD.md) · [Development](docs/DEVELOPMENT.md) · [Roadmap](docs/ROADMAP.md)

## Limitations

A portfolio demo on sample data: no authentication, drift monitoring or fairness review.
