install:
	pip install -r requirements-dev.txt
train:
	python -m src.train
test:
	python -m pytest -q
run:
	uvicorn app.main:app --reload
mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
docker:
	docker compose up --build
