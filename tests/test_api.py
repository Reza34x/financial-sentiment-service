from fastapi.testclient import TestClient

from sentiment.api import app


def test_health():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_label_and_scores():
    with TestClient(app) as client:
        body = client.post("/predict", json={"text": "Profits rose sharply."}).json()
    assert body["label"] in {"negative", "neutral", "positive"}
    assert set(body["scores"]) == {"negative", "neutral", "positive"}


def test_empty_text_returns_422():
    with TestClient(app) as client:
        assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_long_text_is_truncated():
    with TestClient(app) as client:
        assert client.post("/predict", json={"text": "revenue " * 500}).status_code == 200


def test_emoji_and_mixed_script_return_200():
    with TestClient(app) as client:
        assert client.post("/predict", json={"text": "Stocks 📈 was good"}).status_code == 200


def test_drift_endpoint_reports_insufficient_data_at_start():
    with TestClient(app) as client:
        assert client.get("/drift").json() == {"status": "insufficient_data"}