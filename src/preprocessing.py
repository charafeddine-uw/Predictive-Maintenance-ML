"""Rebuild the preprocessing and model from the notebook configuration."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import create_features
from src.predict import NUM


def build_pipeline(physical=True):
    numeric = list(NUM)
    if physical:
        numeric += ["Temperature difference", "Angular speed", "Mechanical power",
                    "Wear torque interaction"]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
    steps = [("features", FunctionTransformer(create_features))] if physical else []
    steps.extend([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                         max_depth=20, min_samples_leaf=4, n_jobs=1,
                                         random_state=42)),
    ])
    return Pipeline(steps)
