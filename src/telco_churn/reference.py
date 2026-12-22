def liste_reference(X, k=200, seed=42):
    candidats = X[X["Contract"] == "Month-to-month"]

    selection = candidats.sample(
        n=min(k, len(candidats)),
        random_state=seed
    )

    return selection.index