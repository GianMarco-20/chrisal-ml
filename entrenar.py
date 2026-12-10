import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# XGBoost si está instalado; si no, se usa HistGradientBoostingClassifier
# (otro boosting de árboles, incluido en scikit-learn) como sustituto.
try:
    from xgboost import XGBClassifier
    USA_XGBOOST = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    USA_XGBOOST = False
NOMBRE_BOOSTING = "XGBoost" if USA_XGBOOST else "HistGradientBoosting (sustituto de XGBoost)"

Path("models").mkdir(exist_ok=True)


def algoritmos(y_train, balancear):
    """Algoritmos de la comparación. El que usa la app es LogisticRegression.
    `balancear` (solo churn) activa el ponderado de clases en los que lo admiten."""
    cw = "balanced" if balancear else None
    if USA_XGBOOST:
        peso = (y_train == 0).sum() / (y_train == 1).sum() if balancear else 1.0
        boosting = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 scale_pos_weight=peso, eval_metric="logloss",
                                 random_state=42)
    else:
        boosting = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                                                  class_weight=cw, random_state=42)
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8,
                                               class_weight=cw, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight=cw),
        NOMBRE_BOOSTING: boosting,
        "MLP (64, 32)": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                      max_iter=500, random_state=42),
    }


def tabla_coeficientes(pipe, cat):
    """Coeficientes de la regresión logística (numéricas estandarizadas) y razones de momios."""
    pre, modelo = pipe["pre"], pipe["m"]
    nombres = [f"{c} = {k}" for c, ks in zip(cat, pre.named_transformers_["cat"].categories_) for k in ks]
    nombres += [f"{c} (+1 desv. est.)" for c in pre.transformers_[1][2]]
    coef = modelo.coef_[0]
    assert len(nombres) == len(coef)
    t = pd.DataFrame({"variable": nombres, "coeficiente": coef, "razon_momios": np.exp(coef)})
    t["efecto"] = np.where(t.coeficiente > 0, "Sube la probabilidad", "Baja la probabilidad")
    return (t.reindex(t.coeficiente.abs().sort_values(ascending=False).index)
             .reset_index(drop=True))


def entrenar(csv, target, nombre):
    df = pd.read_csv(csv)
    X, y = df.drop(columns=[target]), df[target]
    cat = X.select_dtypes(["object", "str"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    balancear = nombre == "churn"   # conversión: tasa base ~42 %, sin desbalance

    # Mismo preprocesamiento para todos los algoritmos.
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                             ("num", StandardScaler(), num)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    # Comparación de algoritmos: validación cruzada estratificada de 5 pliegues.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    filas = []
    for alg, modelo in algoritmos(y, balancear).items():
        aucs = cross_val_score(Pipeline([("pre", clone(pre)), ("m", modelo)]),
                               X, y, cv=cv, scoring="roc_auc")
        filas.append({"modelo": nombre, "algoritmo": alg,
                      "AUC-ROC media": aucs.mean(), "AUC-ROC desv. est.": aucs.std()})
    comparacion = pd.DataFrame(filas)

    # Modelo final (el que usa la app): LogisticRegression entrenada con el split de entrenamiento.
    pipe = Pipeline([("pre", clone(pre)),
                     ("m", algoritmos(ytr, balancear)["LogisticRegression"])])
    pipe.fit(Xtr, ytr)
    proba = pipe.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(yte, proba)
    tasa_base = float(y.mean())                      # calculada desde los datos
    precision = precision_score(yte, pred)

    metricas = {
        "auc": roc_auc_score(yte, proba),
        "precision": precision,
        "recall": recall_score(yte, pred),
        "exactitud": accuracy_score(yte, pred),
        "cm": confusion_matrix(yte, pred).tolist(),
        "fpr": fpr.tolist(), "tpr": tpr.tolist(),
        "tasa_base": tasa_base,
        "lift": precision / tasa_base,
        "coeficientes": tabla_coeficientes(pipe, cat),
        "comparacion": comparacion,
    }
    if nombre == "conversion":
        # Por campaña, sobre el conjunto de prueba (no visto por el modelo).
        t = Xte[["campana"]].assign(real=yte.values, predicha=proba)
        metricas["por_campana"] = (t.groupby("campana")
            .agg(tasa_observada=("real", "mean"), prob_predicha=("predicha", "mean"),
                 n=("real", "size")).reset_index())
    joblib.dump({"pipe": pipe, "metricas": metricas}, f"models/{nombre}.joblib")
    return metricas


if __name__ == "__main__":
    res = {}
    for csv, target, nombre in [("data/usuarios_campana.csv", "agendo_cita", "conversion"),
                                ("data/pacientes.csv", "churn", "churn")]:
        res[nombre] = entrenar(csv, target, nombre)

    tabla = pd.concat([m["comparacion"] for m in res.values()], ignore_index=True)
    tabla.to_csv("models/comparacion_algoritmos.csv", index=False)
    print("=== Comparación de algoritmos (validación cruzada estratificada, 5 pliegues) ===")
    print(tabla.round(4).to_string(index=False))

    print("\n=== Métricas del modelo de la app (LogisticRegression, conjunto de prueba) ===")
    mt = pd.DataFrame([{"modelo": n, "AUC-ROC": m["auc"], "Precisión": m["precision"],
                        "Exhaustividad": m["recall"], "Exactitud": m["exactitud"],
                        "Tasa base": m["tasa_base"], "Lift": m["lift"]} for n, m in res.items()])
    mt.to_csv("models/metricas_app.csv", index=False)
    print(mt.round(3).to_string(index=False))
    for n, m in res.items():
        print(f"\nMatriz de confusión — {n} (filas: real 0/1; columnas: predicho 0/1)")
        print(pd.DataFrame(m["cm"], index=["Real 0", "Real 1"], columns=["Pred 0", "Pred 1"]).to_string())

    for n, m in res.items():
        print(f"\n=== Razones de momios — {n} (ordenadas por |coeficiente|) ===")
        print(m["coeficientes"].round(3).to_string(index=False))

    print("\n=== Conversión por campaña (conjunto de prueba) ===")
    print(res["conversion"]["por_campana"].round(3).to_string(index=False))
