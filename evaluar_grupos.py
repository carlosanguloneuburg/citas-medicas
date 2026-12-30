# evaluar_grupos.py
"""
Mide si el modelo funciona distinto según sexo, edad, beca o barrio.
Usa los mismos datos de prueba que train_model.py, con pacientes que el modelo no vio.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_processing import preprocess_data_for_modeling, split_by_patient

BASE = Path(__file__).parent
MIN_CITAS = 300  # Con menos citas, el resultado de un grupo no es confiable


def metricas(g: pd.DataFrame) -> pd.Series:
    faltas, alertas = g[g.falta == 1], g[g.alerta == 1]
    return pd.Series({
        "citas": len(g),
        "inasistencia_%": 100 * g.falta.mean(),
        "citas_marcadas_%": 100 * g.alerta.mean(),
        "recall_%": 100 * faltas.alerta.mean(),
        "precision_%": 100 * alertas.falta.mean(),
        "asisten_y_marcados_%": 100 * g[g.falta == 0].alerta.mean(),
        "AUC": roc_auc_score(g.falta, g.prob),
    })


def main():
    data = pd.read_csv(BASE / "Data" / "dataset.csv")
    X = preprocess_data_for_modeling(data.copy())
    y = X.pop("Absent").map({"Yes": 1, "No": 0})
    _, test = split_by_patient(y, data["PatientId"])

    info = json.loads((BASE / "Models" / "best_model_info.json").read_text())
    preprocessor = joblib.load(BASE / "Models" / "column_transformer.joblib")
    model = joblib.load(BASE / "Models" / info["path"])

    r = X.iloc[test].copy()
    r["falta"] = y.iloc[test]
    r["prob"] = model.predict_proba(preprocessor.transform(X.iloc[test]))[:, 1]
    r["alerta"] = (r.prob >= 0.5).astype(int)
    r["Edad"] = pd.cut(r.Age, [-2, 17, 39, 59, 200], labels=["0 a 17", "18 a 39", "40 a 59", "60 o más"])

    print(f"Modelo: {info['model_name']}\n")
    print(metricas(r).round(3).to_string(), "\n")
    for col in ["Gender", "Edad", "Scholarship", "Neighbourhood"]:
        t = pd.DataFrame({k: metricas(g) for k, g in r.groupby(col, observed=True) if len(g) >= MIN_CITAS}).T
        print(f"--- {col} ---\n{t.sort_values('recall_%').round(3).to_string()}\n")


if __name__ == "__main__":
    main()
