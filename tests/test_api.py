from fastapi.testclient import TestClient

from app import EXAMPLE_VISIT, app

client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_valid_probability():
    response = client.post("/predict", json=EXAMPLE_VISIT)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["class"] in ("target", "non_target")


def test_predict_rejects_invalid_month():
    payload = {**EXAMPLE_VISIT, "visit_month": 13}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
