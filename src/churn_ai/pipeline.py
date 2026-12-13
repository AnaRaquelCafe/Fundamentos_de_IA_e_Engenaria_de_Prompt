import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria atributos sem modificar o DataFrame original."""
    out = df.copy()
    out = out.drop(columns=["customerID"], errors="ignore")
    if "TotalCharges" in out:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    present = [c for c in ADDON_COLS if c in out.columns]
    out["active_addons_count"] = (out[present] == "Yes").sum(axis=1) if present else 0
    if "tenure" in out:
        out["is_new_customer"] = (out["tenure"].fillna(0) <= 3).astype(int)
    if {"TotalCharges", "tenure", "MonthlyCharges"}.issubset(out.columns):
        safe_tenure = out["tenure"].fillna(0).clip(lower=1)
        implied = out["TotalCharges"] / safe_tenure
        out["implied_monthly_charge"] = implied
        out["charge_delta_ratio"] = np.where(out["MonthlyCharges"] > 0, implied / out["MonthlyCharges"].replace(0, np.nan), 1.0)
    if "Churn" in out and out["Churn"].dtype == object:
        out["Churn"] = out["Churn"].map({"No": 0, "Yes": 1})
    return out

def create_churn_pipeline(numeric_cols, categorical_cols, random_state=42):
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))])
    prep = ColumnTransformer([("num", num, numeric_cols), ("cat", cat, categorical_cols)])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
    return Pipeline([("prep", prep), ("clf", clf)])

