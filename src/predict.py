"""Validation and inference for the original AI4I pipeline."""
import csv
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/model.joblib"
DATA = ROOT / "data/ai4i2020.csv"
COLS = ['Type', 'Air temperature [K]', 'Process temperature [K]',
        'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
NUM = COLS[1:]
TARGET = "Machine failure"
SCORE = "Score de défaillance"
CLASS = "Classe prédite"


def load_model(path=MODEL):
    bundle = joblib.load(path)
    if (bundle["features"] != COLS or list(bundle["model"].classes_) != [0, 1]
            or not 0 <= bundle["threshold"] <= 1):
        raise ValueError("Format du modèle incompatible.")
    return bundle


def validate(frame):
    if frame.empty:
        raise ValueError("Ajoutez au moins une observation.")
    missing = [c for c in COLS if c not in frame]
    if missing:
        raise ValueError("Colonnes manquantes : " + ", ".join(missing))
    inputs = frame[COLS].copy()
    inputs["Type"] = inputs["Type"].astype("string").str.strip().str.upper()
    bad = ~inputs["Type"].isin(["L", "M", "H"])
    if bad.any():
        raise ValueError(f"Observation {np.flatnonzero(bad)[0] + 1} : le type doit être L, M ou H.")
    for col in NUM:
        values = pd.to_numeric(inputs[col], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isfinite(values) | (values < 0)
        if col in NUM[:2]:
            bad |= values == 0
        if bad.any():
            raise ValueError(f"Observation {np.flatnonzero(bad)[0] + 1} : mesure invalide ({col}).")
        inputs[col] = values
    return inputs


def predict(bundle, frame):
    inputs = validate(frame)
    with np.errstate(over="ignore", invalid="ignore"):
        engineered = bundle["model"].named_steps["features"].transform(inputs)
    if not np.isfinite(engineered.select_dtypes("number").to_numpy()).all():
        raise ValueError("Les mesures dépassent la plage de calcul.")
    scores = bundle["model"].predict_proba(inputs)[:, 1]
    return scores, (scores >= bundle["threshold"]).astype(int)


def analyze_csv(bundle, content):
    try:
        text = content.decode("utf-8-sig")
        delimiter = max((",", ";"), key=lambda marker: text.partition("\n")[0].count(marker))
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        header = next(reader, [])
        if len(set(header)) != len(header):
            raise ValueError("Le CSV contient des noms de colonnes en double.")
        rows = []
        for row in reader:
            if row:
                if len(row) != len(header):
                    raise ValueError(f"Ligne CSV {reader.line_num} : nombre de champs incorrect.")
                rows.append(row)
        table = pd.DataFrame(rows, columns=header)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("CSV illisible. Utilisez UTF-8 et une virgule ou un point-virgule.") from exc
    scores, classes = predict(bundle, table)
    # Insert without overwriting user columns, even on a previously exported CSV.
    for name, values in ((SCORE, scores), (CLASS, classes)):
        output_name = name
        while output_name in table:
            output_name += " (nouveau)"
        table[output_name] = values
    return table, scores, classes


def explain(bundle, frame):
    import shap

    model = bundle["model"]
    transformed = model[:-1].transform(validate(frame))
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = model.named_steps["preprocessor"].get_feature_names_out().tolist()
    explainer = shap.TreeExplainer(model.named_steps["model"])
    values = explainer.shap_values(transformed)
    contributions = values[1] if isinstance(values, list) else values[:, :, 1]
    return shap.Explanation(values=contributions[0],
                            base_values=float(explainer.expected_value[1]),
                            feature_names=names)
