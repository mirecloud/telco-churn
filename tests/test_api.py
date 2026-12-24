import os

os.environ["OTEL_SDK_DISABLED"] = "true"

import pytest
from fastapi.testclient import TestClient

from telco_churn.api import app
from telco_churn.data import load_data


client = TestClient(app)


@pytest.fixture
def exemples():
    df = load_data("data/raw/Telco-Customer-Churn.csv")

    return (
        df.drop(columns=["Churn"])
        .head(3)
        .to_dict(orient="records")
    )


def test_health():
    response = client.get("/health")
    assert response.status_code == 200


def test_score_valide(exemples):
    response = client.post("/score", json=exemples[0])

    assert response.status_code == 200

    resultat = response.json()

    assert resultat["customerID"] == exemples[0]["customerID"]
    assert 0 <= resultat["proba"] <= 1


def test_tenure_invalide(exemples):
    invalide = exemples[0].copy()
    invalide["tenure"] = -1

    response = client.post("/score", json=invalide)

    assert response.status_code == 422


def test_contract_invalide(exemples):
    invalide = exemples[0].copy()
    invalide["Contract"] = "Five year"

    response = client.post("/score", json=invalide)

    assert response.status_code == 422


def test_liste_top_k(exemples):
    response = client.post("/liste?k=2", json=exemples)

    assert response.status_code == 200

    predictions = response.json()["predictions"]

    assert len(predictions) == 2

    probabilites = [
        p["probabilite_depart"] for p in predictions
    ]

    assert probabilites == sorted(
        probabilites, reverse=True
    )

def test_liste_vide():
    response = client.post("/liste?k=2", json=[])

    assert response.status_code == 200
    assert response.json()["predictions"] == []


def test_k_invalide(exemples):
    response = client.post("/liste?k=0", json=exemples)

    assert response.status_code == 422