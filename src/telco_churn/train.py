import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score

from telco_churn.data import load_data, split_data
from telco_churn.model import construire_logistique
from telco_churn.evaluation import metriques_top_k


def main() -> None:
    """Entraîne, évalue et sauvegarde le modèle."""

    data_path = Path("data/raw/Telco-Customer-Churn.csv")
    artifacts = Path("artifacts")

    seed = 42
    k = 200

    # 1. Chargement et découpage
    df = load_data(data_path)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df, seed=seed
    )

    # 2. Entraînement final
    print("Starting the training process...")

    X_final = pd.concat([X_train, X_val])
    y_final = pd.concat([y_train, y_val])

    y_final_binary = y_final.eq("Yes").astype(int)

    modele = construire_logistique()

    modele.fit(X_final, y_final_binary)

    print("Training completed successfully.")

    # 3. Évaluation sur le test
    probabilites = pd.Series(
        modele.predict_proba(X_test)[:, 1],
        index=X_test.index,
    )

    selection = probabilites.nlargest(k).index

    metriques = metriques_top_k(y_test, selection)

    y_test_binary = y_test.eq("Yes").astype(int)

    metriques["ROC-AUC"] = float(
        roc_auc_score(y_test_binary, probabilites)
    )

    metriques["PR-AUC"] = float(
        average_precision_score(y_test_binary, probabilites)
    )

    # Calcul de la référence métier
    mask = X_test["Contract"] == "Month-to-month"

    reference = k * y_test.loc[mask].eq("Yes").mean()

    metriques["reference"] = float(reference)
    metriques["Lift@200"] = float(metriques["VP"] / reference)

    metriques["k"] = k
    metriques["seed"] = seed

    # Création du dossier artifacts
    artifacts.mkdir(parents=True, exist_ok=True)

    # 4. Sauvegarde du modèle
    joblib.dump(modele, artifacts / "model.joblib")

    # 5. Sauvegarde des métriques
    with (artifacts / "metrics.json").open(
        "w", encoding="utf-8"
    ) as fichier:
        json.dump(metriques, fichier, indent=4, allow_nan=False)

    print(json.dumps(metriques, indent=4))
    print("Model and metrics saved successfully.")


if __name__ == "__main__":
    main()