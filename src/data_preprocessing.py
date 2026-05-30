
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_preprocess(path):
    df = pd.read_csv(path)
    df = df.dropna().copy()

    if "Gender" in df.columns:
        df = pd.get_dummies(df, columns=["Gender"], drop_first=True)

    features = [
        col for col in ["Age", "Annual Income (k$)", "Spending Score (1-100)", "Gender_Male"]
        if col in df.columns
    ]

    if not features:
        raise ValueError("Dataset does not contain the expected feature columns.")

    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X_scaled, scaler
