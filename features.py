import pandas as pd

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalChargesPerTenure"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["ServiceCount"] = df[SERVICE_COLS].apply(lambda x: (x == "Yes").sum(), axis=1)
    return df
