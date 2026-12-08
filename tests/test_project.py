import io
import unittest

import numpy as np
import pandas as pd

from src.evaluate import best_threshold, metrics, split_data
from src.predict import CLASS, COLS, ROOT, SCORE, TARGET, analyze_csv, explain, load_model, predict


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model()
        cls.sample = pd.read_csv(ROOT / "data/example.csv")

    def test_reference_evaluation(self):
        train, val, test = split_data()
        self.assertEqual((len(train), len(val), len(test)), (7000, 1500, 1500))
        self.assertEqual(len(set(train.index) | set(val.index) | set(test.index)), 10000)
        threshold = self.bundle["threshold"]
        val_scores, _ = predict(self.bundle, val[COLS])
        self.assertEqual(best_threshold(val[TARGET], val_scores), threshold)
        scores, classes = predict(self.bundle, test[COLS])
        matrix = pd.crosstab(test[TARGET], classes.tolist())
        self.assertEqual(matrix.values.tolist(), [[1447, 2], [9, 42]])
        result = metrics(test[TARGET], scores, threshold)
        self.assertAlmostEqual(result["ROC-AUC"], .9864, places=4)
        self.assertAlmostEqual(result["AP"], .9030, places=4)

    def test_csv_and_single_prediction_agree(self):
        sample = self.sample.assign(identifier=["A", "B", "C", "D"])
        raw = sample.to_csv(index=False, sep=";").encode("utf-8-sig")
        table, scores, classes = analyze_csv(self.bundle, raw)
        single_score, single_class = predict(self.bundle, sample.iloc[[0]])
        self.assertAlmostEqual(scores[0], single_score[0], places=14)
        self.assertEqual(classes[0], single_class[0])
        exported = pd.read_csv(io.StringIO(table.to_csv(index=False)))
        np.testing.assert_allclose(exported[SCORE], scores)
        np.testing.assert_array_equal(exported[CLASS], classes)
        self.assertEqual(exported.identifier.tolist(), sample.identifier.tolist())
        repeated, _, _ = analyze_csv(self.bundle, table.to_csv(index=False).encode())
        self.assertIn(f"{SCORE} (nouveau)", repeated)

    def test_bad_values_and_csv_structure(self):
        for column, value in [("Type", "Z"), (COLS[1], 0), (COLS[3], np.inf),
                              (COLS[4], -5), (COLS[5], "??"), (COLS[3], 1e308)]:
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                malformed = self.sample.astype(object)
                malformed.loc[0, column] = value
                predict(self.bundle, malformed)
        for raw in [b"", b"Type,other\nM,1\n", b"Type,Type\nM,L\n", b"Type,other\nM,1,2\n",
                    b"\xff", b'Type,other\nM,"unterminated']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                analyze_csv(self.bundle, raw)

    def test_shap_recovers_score(self):
        for row in (0, 2):
            observation = self.sample.iloc[[row]]
            scores, _ = predict(self.bundle, observation)
            values = explain(self.bundle, observation)
            self.assertEqual(len(values.values), len(values.feature_names))
            self.assertAlmostEqual(values.base_values + values.values.sum(), scores[0], places=10)


class InterfaceTests(unittest.TestCase):
    def test_navigation_and_forms(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=75).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 6)
        for page in ("Prédiction individuelle", "Analyse CSV", "Explicabilité SHAP", "À propos"):
            with self.subTest(page=page):
                app.selectbox[0].select(page).run()
                self.assertFalse(app.exception)
                if page in ("Prédiction individuelle", "Explicabilité SHAP"):
                    app.button[0].click().run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    self.assertIn(SCORE, [item.label for item in app.metric])


if __name__ == "__main__":
    unittest.main()
