from pathlib import Path

import pytest

from telco_churn.data import load_data

CSV = Path(__file__).resolve().parents[1] / "data/raw/Telco-Customer-Churn.csv"


@pytest.fixture(scope="session")
def df():
    """Le vrai jeu de données (chargé une seule fois pour tous les tests)."""
    if not CSV.exists():
        pytest.skip(f"CSV absent : {CSV}")
    return load_data(CSV)
