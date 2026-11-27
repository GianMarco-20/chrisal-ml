import pandas as pd
import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             confusion_matrix, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

Path("models").mkdir(exist_ok=True)

def entrenar(csv, target, nombre):
    df = pd.read_csv(csv)
    X, y = df.drop(columns=[target]), df[target]
    cat = X.select_dtypes("object").columns.tolist()
    num = [c for c in X.columns if c not in cat]

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("num", "passthrough", num)])
    pipe = Pipeline([("pre", pre),
                     ("m", RandomForestClassifier(n_estimators=300, max_depth=8,
                                                  class_weight="balanced", random_state=42))])

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    pipe.fit(Xtr, ytr)
    proba = pipe.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(yte, proba)

    metricas = {
        "auc": roc_auc_score(yte, proba),
        "precision": precision_score(yte, pred),
        "recall": recall_score(yte, pred),
        "cm": confusion_matrix(yte, pred).tolist(),
        "fpr": fpr.tolist(), "tpr": tpr.tolist(),
    }
    joblib.dump({"pipe": pipe, "metricas": metricas}, f"models/{nombre}.joblib")
    print(f"{nombre}: AUC={metricas['auc']:.3f} | Prec={metricas['precision']:.3f} | Recall={metricas['recall']:.3f}")

entrenar("data/usuarios_campana.csv", "agendo_cita", "conversion")
entrenar("data/pacientes.csv", "churn", "churn")