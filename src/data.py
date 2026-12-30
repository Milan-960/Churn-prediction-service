from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
CACHE = Path("data/churn.csv")
SEED = 42


def load():
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        pd.read_csv(URL).to_csv(CACHE, index=False)
    df = pd.read_csv(CACHE)
    assert df.customerID.is_unique, "duplicate customers could leak across splits"
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce")
    y = (df.pop("Churn") == "Yes").astype(int)
    return df.drop(columns="customerID"), y


def split():
    """Returns X_train, X_test, y_train, y_test. Test is never used to make choices."""
    X, y = load()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
