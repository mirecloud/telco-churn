import pandas as pd
import pytest

from telco_churn.data import load_data, split_data


def test_totalcharges_vide_devient_zero(tmp_path):
    # Petit CSV fabriqué : un client à tenure=0 avec TotalCharges vide
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "customerID,tenure,MonthlyCharges,TotalCharges,Churn\n"
        "A,0,50.0, ,No\n"
        "B,12,70.0,840.0,Yes\n"
    )

    df = load_data(csv)

    assert pd.api.types.is_float_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == 0
    assert df.loc[df["customerID"] == "A", "TotalCharges"].item() == 0


def test_vrai_csv_totalcharges_propre(df):
    assert pd.api.types.is_float_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == 0


def test_split_tailles_60_20_20(df):
    X_train, X_val, X_test, _y_train, _y_val, _y_test = split_data(df, seed=42)

    n = len(df)
    assert len(X_train) + len(X_val) + len(X_test) == n
    assert len(X_train) == pytest.approx(0.6 * n, abs=2)
    assert len(X_val) == pytest.approx(0.2 * n, abs=2)
    assert len(X_test) == pytest.approx(0.2 * n, abs=2)


def test_split_sans_chevauchement(df):
    X_train, X_val, X_test, *_ = split_data(df, seed=42)

    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)


def test_split_stratifie(df):
    *_, y_train, y_val, y_test = split_data(df, seed=42)

    taux = df["Churn"].eq("Yes").mean()
    for y in (y_train, y_val, y_test):
        assert y.eq("Yes").mean() == pytest.approx(taux, abs=0.005)


def test_split_reproductible(df):
    a = split_data(df, seed=42)[2]
    b = split_data(df, seed=42)[2]

    assert a.index.equals(b.index)
