import pandas as pd
from sklearn.model_selection import train_test_split

#path = "../../data/raw/Telco-Customer-Churn.csv"
#df = pd.read_csv(path)
def load_data(path):
    """
    Charge les données depuis le fichier CSV et retourne un DataFrame pandas.
    """
    df = pd.read_csv(path)
    
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

# Remplacement par zéro pour les nouveaux clients
    df.loc[
        (df["tenure"] == 0) & df["TotalCharges"].isna(),
        "TotalCharges"
    ] = 0
    return df

def split_data(df,seed=42):
    """
    Sépare les données en ensembles d'entraînement, de validation et de test.
    Retourne X_train, X_val, X_test, y_train, y_val, y_test.
    """
    # Séparation des caractéristiques et de la cible
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # 80 % développement, 20 % test
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=seed,
        stratify=y
    )

    # 60 % entraînement, 20 % validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev,
        test_size=0.25,
        random_state=seed,
        stratify=y_dev
    )
    return X_train, X_val, X_test, y_train, y_val, y_test  
 
# Séparation des caractéristiques et de la cible
 

