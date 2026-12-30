from fastapi.testclient import TestClient

from app.main import app


def test_health_and_predict():
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/predict", json={})
        assert r.status_code == 200 and 0 <= r.json()["churn_probability"] <= 1


def test_explains_prediction():
    with TestClient(app) as c:
        factors = c.post("/predict", json={"tenure": 1}).json()["factors"]
        assert 0 < len(factors) <= 5


def test_rejects_bad_input():
    with TestClient(app) as c:
        for bad in ({"tenure": -1}, {"Contract": "Weekly"}, {"extra": 1}):
            assert c.post("/predict", json=bad).status_code == 422
