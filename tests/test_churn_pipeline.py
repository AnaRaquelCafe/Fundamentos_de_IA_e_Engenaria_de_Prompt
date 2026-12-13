import numpy as np
import pandas as pd
from src.churn_ai.pipeline import build_features, create_churn_pipeline

def sample_df():
    return pd.DataFrame({
        "customerID": ["C1", "C2", "C3", "C4", "C5", "C6"],
        "gender": ["F", "M", "F", "M", "F", "M"],
        "SeniorCitizen": [0, 1, 0, 0, 1, 0],
        "Partner": ["Yes", "No", "No", "Yes", "No", "Yes"],
        "tenure": [1, 24, 2, 48, 0, 12],
        "InternetService": ["Fiber", "DSL", "Fiber", "DSL", "No", "DSL"],
        "Contract": ["Month", "Year", "Month", "Two", "Month", "Year"],
        "PaymentMethod": ["Electronic", "Card", "Electronic", "Bank", "Mail", "Electronic"],
        "MonthlyCharges": [89.5, 65.0, 79.0, 55.0, 20.0, 45.0],
        "TotalCharges": ["89.5", "1560", "158", "2640", " ", "540"],
        "Churn": ["Yes", "No", "Yes", "No", "No", "No"]
    })

def test_features_nao_mutam_entrada_e_convertem_target():
    raw = sample_df(); original = raw.copy(deep=True)
    feat = build_features(raw)
    pd.testing.assert_frame_equal(raw, original)
    assert pd.isna(feat.loc[4, "TotalCharges"])
    assert set(feat["Churn"].dropna().unique()).issubset({0, 1})

def test_pipeline_aceita_nulos_e_categoria_inedita():
    df = build_features(sample_df())
    X = df.drop(columns=["Churn"]); y = df["Churn"]
    num = X.select_dtypes(include=["number"]).columns.tolist()
    cat = X.select_dtypes(include=["object"]).columns.tolist()
    pipe = create_churn_pipeline(num, cat); pipe.fit(X, y)
    caso = X.iloc[[0]].copy()
    caso["tenure"] = np.nan; caso["MonthlyCharges"] = np.nan
    caso["PaymentMethod"] = "Categoria_Nova"
    prob = pipe.predict_proba(caso)[:, 1]
    assert prob.shape == (1,)
    assert 0.0 <= prob[0] <= 1.0

