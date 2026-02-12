"""End-to-end checks for the FastAPI surface."""
from __future__ import annotations

import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"healthy", "degraded"}


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200


def test_model_info_states_service_status(client):
    response = client.get("/model/info")
    assert response.status_code in {200, 404, 503}


def test_predict_rejects_empty_payload(client):
    assert client.post("/predict", json={}).status_code == 422


def test_predict_rejects_negative_income(client):
    payload = {
        "amt_income_total": -100,
        "amt_credit": 100000,
        "amt_annuity": 5000,
        "age": 30,
        "employ_years": 5,
    }
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_rejects_empty_list(client):
    response = client.post("/predict/batch", json={"data": []})
    assert response.status_code in {400, 422}


def test_batch_rejects_invalid_shape(client):
    response = client.post("/predict/batch", json={"invalid": "data"})
    assert response.status_code in {400, 422}
