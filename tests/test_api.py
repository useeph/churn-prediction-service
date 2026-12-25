import pytest
from fastapi.testclient import TestClient

from app.main import MODEL_PATH, app

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `make train` first")

LOW_RISK = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes", "tenure": 70,
    "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
    "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
    "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 65.0, "TotalCharges": 4550.0,
}
HIGH_RISK = {
    "gender": "Female", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No", "tenure": 1,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0, "TotalCharges": 95.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_shape(client):
    r = client.post("/predict", json=HIGH_RISK)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["label"] in {"churn", "stay"}
    assert body["churn"] == (body["label"] == "churn")


def test_predict_orders_risk_sensibly(client):
    hi = client.post("/predict", json=HIGH_RISK).json()["churn_probability"]
    lo = client.post("/predict", json=LOW_RISK).json()["churn_probability"]
    assert hi > lo
    assert hi > 0.5 > lo


def test_predict_blank_total_charges(client):
    new_customer = {**HIGH_RISK, "tenure": 0, "TotalCharges": None}
    r = client.post("/predict", json=new_customer)
    assert r.status_code == 200


def test_predict_validation_error(client):
    bad = {**LOW_RISK, "Contract": "Ten year"}
    assert client.post("/predict", json=bad).status_code == 422
    missing = {k: v for k, v in LOW_RISK.items() if k != "tenure"}
    assert client.post("/predict", json=missing).status_code == 422


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"customers": [LOW_RISK, HIGH_RISK]})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    assert preds[0]["churn_probability"] < preds[1]["churn_probability"]
