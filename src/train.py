"""Train a candidate without modifying the original Random Forest artifact."""
import argparse
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.evaluate import best_threshold, split_data
from src.predict import COLS, MODEL, TARGET, load_model
from src.preprocessing import build_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL.with_name("reproduced.joblib"))
    parser.add_argument("--grid-search", action="store_true",
                        help="Repeat the original 48-candidate search on training data.")
    args = parser.parse_args()
    train, val, test = split_data()
    pipeline = build_pipeline()
    if args.grid_search:
        grid = GridSearchCV(build_pipeline(physical=False), {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_leaf": [1, 2, 4],
            "model__class_weight": [None, "balanced"],
        }, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="f1", n_jobs=2)
        grid.fit(train[COLS], train[TARGET])
        print(f"CV F1 {grid.best_score_:.6f} | {grid.best_params_}")
        pipeline.set_params(**grid.best_params_)
    pipeline.fit(train[COLS], train[TARGET])
    threshold = best_threshold(val[TARGET], pipeline.predict_proba(val[COLS])[:, 1])
    candidate = {"model": pipeline, "threshold": threshold, "features": COLS}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / "candidate.joblib"
        joblib.dump(candidate, path, compress=3)
        restored = load_model(path)
        # The test set is read only after all choices have been frozen.
        scores = pipeline.predict_proba(test[COLS])
        np.testing.assert_array_equal(scores, restored["model"].predict_proba(test[COLS]))
        assert threshold == restored["threshold"]
        if MODEL.exists():
            reference = load_model()
            np.testing.assert_allclose(scores, reference["model"].predict_proba(test[COLS]),
                                       atol=1e-12, rtol=0)
            assert threshold == reference["threshold"]
        # Publish only the validated artifact, failing if the destination already exists.
        os.link(path, args.output)
    print(f"{args.output} | seuil {threshold:.2f} | scores reproduits et sauvegarde vérifiée")


if __name__ == "__main__":
    main()
