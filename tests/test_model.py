import pytest

from telco_churn.data import split_data
from telco_churn.model import construire_boosting, construire_logistique


@pytest.fixture(scope="module")
def donnees(df):
    X_train, X_val, _, y_train, _, _ = split_data(df, seed=42)
    return X_train, X_val, y_train.eq("Yes").astype(int)


@pytest.mark.parametrize("construire", [construire_logistique, construire_boosting])
def test_probabilites_entre_0_et_1(donnees, construire):
    X_train, X_val, y_train = donnees

    modele = construire().fit(X_train, y_train)
    proba = modele.predict_proba(X_val)[:, 1]

    assert proba.shape == (len(X_val),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_categorie_inconnue_ne_plante_pas(donnees):
    X_train, X_val, y_train = donnees
    modele = construire_logistique().fit(X_train, y_train)

    client = X_val.head(1).copy()
    client["Contract"] = "Five year"  # jamais vu à l'entraînement

    proba = modele.predict_proba(client)[:, 1]

    assert 0 <= proba[0] <= 1


def test_customerid_ignore(donnees):
    # customerID n'est dans aucune liste : changer sa valeur ne change rien
    X_train, X_val, y_train = donnees
    modele = construire_logistique().fit(X_train, y_train)

    client = X_val.head(1).copy()
    autre = client.copy()
    autre["customerID"] = "0000-XXXXX"

    assert modele.predict_proba(client)[0, 1] == modele.predict_proba(autre)[0, 1]
