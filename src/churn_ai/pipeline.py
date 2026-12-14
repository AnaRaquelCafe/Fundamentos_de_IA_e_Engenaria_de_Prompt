import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

# Constante global mapeando os serviços adicionais avaliados pelo modelo
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Realiza a engenharia de atributos (feature engineering) de forma segura para produção.

    Parâmetros:
    -----------
    df : pd.DataFrame
        DataFrame bruto carregado da base Telco.

    Retorna:
    --------
    pd.DataFrame
        Novo DataFrame tratado com as novas colunas e livre do ID original.
    """
    # Evitamos efeitos colaterais garantindo que não vamos alterar o DataFrame em memória que nos foi passado
    out = df.copy()

    # Removendo identificador irrelevante para a modelagem preditiva
    out = out.drop(columns=["customerID"], errors="ignore")

    # Conversão robusta de TotalCharges: transforma espaços vazios em NaN de forma coerativa
    if "TotalCharges" in out:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

    # Engenharia de Feature: Conta quantos serviços adicionais o cliente assinou
    present = [c for c in ADDON_COLS if c in out.columns]
    out["active_addons_count"] = (out[present] == "Yes").sum(axis=1) if present else 0

    # Engenharia de Feature: Flag binária de novos clientes com até 3 meses de casa
    if "tenure" in out:
        out["is_new_customer"] = (out["tenure"].fillna(0) <= 3).astype(int)

    # Engenharia de Feature: Razão de cobrança e custos implícitos mensais
    if {"TotalCharges", "tenure", "MonthlyCharges"}.issubset(out.columns):
        safe_tenure = out["tenure"].fillna(0).clip(lower=1) # Evita divisão por zero
        implied = out["TotalCharges"] / safe_tenure
        out["implied_monthly_charge"] = implied
        # Se MonthlyCharges for zero, retornamos a razão como 1.0 de forma segura
        out["charge_delta_ratio"] = np.where(out["MonthlyCharges"] > 0, implied / out["MonthlyCharges"].replace(0, np.nan), 1.0)

    # Mapeamento numérico binário do target (Churn)
    if "Churn" in out and out["Churn"].dtype == object:
        out["Churn"] = out["Churn"].map({"No": 0, "Yes": 1})

    return out

def create_churn_pipeline(numeric_cols: list, categorical_cols: list, random_state: int = 42) -> Pipeline:
    """
    Instancia e configura o Pipeline integrado do Scikit-Learn (Pré-processador + Estimador).

    Parâmetros:
    -----------
    numeric_cols : list
        Nomes das variáveis numéricas.
    categorical_cols : list
        Nomes das variáveis categóricas.
    random_state : int
        Semente pseudo-aleatória para reprodutibilidade estocástica.

    Retorna:
    --------
    sklearn.pipeline.Pipeline
        Pipeline completo pronto para fit() e predict_proba().
    """
    # Pipeline Numérico: Imputação pela mediana seguida de normalização (StandardScaler)
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Pipeline Categórico: Imputação pela moda (mais frequente) seguida de One-Hot Encoding
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))
    ])

    # Junta os dois caminhos aplicando as regras de forma específica baseada nas colunas de entrada
    prep = ColumnTransformer([
        ("num", num, numeric_cols),
        ("cat", cat, categorical_cols)
    ])

    # Classificador final usando Regressão Logística ponderada para classes desbalanceadas
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)

    return Pipeline([
        ("prep", prep),
        ("clf", clf)
    ])

