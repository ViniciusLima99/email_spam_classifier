import pytest

from app import SpamClassifier, create_app


@pytest.fixture(scope="module")
def client():
    app = create_app(SpamClassifier())
    app.config["TESTING"] = True
    return app.test_client()


SPAM = "Congratulations! You won a free iPhone. Click here to claim your prize now!"
HAM = "Hi John, can we move tomorrow's meeting to 3pm? Thanks."


def test_home(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Email Spam Classifier" in res.data


def test_api_detects_spam(client):
    res = client.post("/api/predict", json={"content": SPAM})
    assert res.status_code == 200
    assert res.get_json()["is_spam"] is True


def test_api_detects_normal_email(client):
    body = client.post("/api/predict", json={"content": HAM}).get_json()
    assert body["is_spam"] is False
    assert 0 <= body["spam_probability"] < 0.5


@pytest.mark.parametrize("payload", [{}, {"content": ""}, {"content": "   "}, {"content": 123}])
def test_api_rejects_invalid_input(client, payload):
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_api_rejects_non_json(client):
    res = client.post("/api/predict", data="not json", content_type="text/plain")
    assert res.status_code == 400


def test_form_shows_result(client):
    res = client.post("/predict", data={"email": SPAM})
    assert res.status_code == 200
    assert b"Spam probability" in res.data


def test_form_rejects_empty(client):
    res = client.post("/predict", data={"email": ""})
    assert res.status_code == 400


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}
