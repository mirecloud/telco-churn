from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIQUES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORIELLES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def construire_logistique():
    preprocessing = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIQUES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORIELLES,
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def construire_boosting():
    preprocessing = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIQUES),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORIELLES,
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", HistGradientBoostingClassifier(random_state=42)),
        ]
    )
