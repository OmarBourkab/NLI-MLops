import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app import app
import app as app_module
from unittest.mock import MagicMock

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "Veritas AI" in response.text or "NLI Fact-Checking" in response.text

def test_predict_endpoint_mocked(monkeypatch):
    # Mock the get_model function so it doesn't try to read MLflow locally in CI
    mock_model = MagicMock()
    # Let's say predict always returns [0] (Entailment)
    mock_model.predict.return_value = [0]
    
    monkeypatch.setattr(app_module, "get_model", lambda: mock_model)
    
    response = client.post(
        "/predict",
        json={"premise": "Test premise.", "hypothesis": "Test hypothesis."}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["label_index"] == 0
    assert "Entailment" in data["label"]

def test_predict_endpoint_no_model(monkeypatch):
    # If get_model returns None
    monkeypatch.setattr(app_module, "get_model", lambda: None)
    
    response = client.post(
        "/predict",
        json={"premise": "Test premise.", "hypothesis": "Test hypothesis."}
    )
    
    assert response.status_code == 500
    assert "NLI model is not loaded" in response.text
