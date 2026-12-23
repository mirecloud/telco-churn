def metriques_top_k(y_true, selection):
    k = len(selection)

    vp = (y_true.loc[selection] == "Yes").sum()
    total_positifs = (y_true == "Yes").sum()

    return {
        "VP": int(vp),
        "precision@k": float(vp / k) if k > 0 else 0.0,
        "recall@k": float(vp / total_positifs) if total_positifs > 0 else 0.0,
    }
