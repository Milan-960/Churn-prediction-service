# API
| Method | Path | Purpose |
|---|---|---|
| GET | /health | Status and model version |
| GET | /model | Metadata and metrics |
| POST | /predict | Churn probability |

    curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"tenure": 2, "Contract": "Month-to-month"}'

`factors` lists up to five inputs with the largest effect: the change in score compared with a typical value. It is not a causal explanation.

Omitted fields use example defaults (shown at /docs). Unknown fields and invalid values return 422.
A real system should require all fields.
