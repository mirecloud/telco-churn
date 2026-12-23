import pandas as pd

from telco_churn.evaluation import metriques_top_k

# L'exemple de 10 clients de l'étape 3 : 4 partants (A, C, F, H)
Y = pd.Series(
    ["Yes", "No", "Yes", "No", "No", "Yes", "No", "Yes", "No", "No"],
    index=list("ABCDEFGHIJ"),
)


def test_exemple_10_clients():
    resultat = metriques_top_k(Y, ["A", "C", "F"])

    assert resultat["VP"] == 3
    assert resultat["precision@k"] == 1.0
    assert resultat["recall@k"] == 0.75


def test_selection_melangee():
    resultat = metriques_top_k(Y, ["A", "B", "D", "H"])

    assert resultat["VP"] == 2
    assert resultat["precision@k"] == 0.5
    assert resultat["recall@k"] == 0.5


def test_selection_vide_ne_plante_pas():
    resultat = metriques_top_k(Y, [])

    assert resultat == {"VP": 0, "precision@k": 0.0, "recall@k": 0.0}


def test_types_python_pour_json():
    # json.dump refuse les types numpy : la fonction doit renvoyer int / float
    resultat = metriques_top_k(Y, ["A", "C", "F"])

    assert type(resultat["VP"]) is int
    assert type(resultat["precision@k"]) is float
    assert type(resultat["recall@k"]) is float
