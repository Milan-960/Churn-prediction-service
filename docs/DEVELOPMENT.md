# Development

## Local setup (Python 3.12)
    python3 -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements-dev.txt
    python -m src.train
    python -m pytest -q
    uvicorn app.main:app --reload

## Experiments
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

Local training records runs here. Training inside Docker does not.

## Troubleshooting
| Problem | Fix |
|---|---|
| Docker reports "read-only file system" | Check disk space and restart Docker |
| Port 8000 is in use | Stop the other process, or change the mapping to `"8001:8000"` in `docker-compose.yml` |
| `models/current.txt` not found | Run `python -m src.train` first |
