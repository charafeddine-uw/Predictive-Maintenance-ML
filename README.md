# Predictive Maintenance AI

[Version française](README_FR.md) · [Project walkthrough (FR)](PROJECT_WALKTHROUGH.md)

A machine learning portfolio project for detecting industrial failures from six contemporaneous operating inputs. The Streamlit app includes an evaluation dashboard, an individual prediction form, CSV scoring and export, SHAP explanations, and a project overview. It uses the original trained Random Forest pipeline and its validation-selected 0.61 threshold.

## Run locally

Validated on macOS with Python 3.9.6. Use an isolated environment with the pinned versions.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Try a dataset example in the form or upload [data/example.csv](data/example.csv). CSV files use UTF-8, a comma or semicolon, and the six column names shown in the template. Temperatures are in kelvin, rotation speed in rpm, torque in N·m, and wear in minutes.

## Verified holdout results

| Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 99.27% | 95.45% | 82.35% | 88.42% | 98.64% | 90.30% |

On 1,500 test rows, the original pipeline detects 42 of 51 failures and raises 2 false alerts. The 70/15/15 stratified split is reconstructed with seed 42. Training and cross-validation use the training split, and threshold selection uses the validation split.

## Reproduce

```bash
python -m src.evaluate
python -m src.train
python -m src.train --grid-search --output models/grid-reproduction.joblib
python -m unittest discover -s tests -v
```

The optional grid search reproduces the notebook's 48 candidates without engineered variables, then applies the selected configuration to the enriched pipeline. The training scripts write a new candidate and compare its scores with those of the original model.

## Structure

| Location | Role |
| --- | --- |
| `data/`, `notebooks/` | AI4I dataset, example CSV and historical experiments |
| `features.py`, `src/` | Physical features, preprocessing, training, evaluation and inference |
| `models/model.joblib` | Original fitted pipeline and threshold |
| `reports/` | Recomputed holdout report and historical validation comparison |
| `app.py`, `.streamlit/` | Streamlit interface and theme |
| `tests/`, `docs/` | Regression tests, scientific audit and learning notes |

## Data and scope

The synthetic **AI4I 2020 Predictive Maintenance Dataset** is attributed to UCI Machine Learning Repository, DOI 10.24432/C5HS5C, under CC BY 4.0. [Dataset source](https://archive.ics.uci.edu/dataset/601/ai4i) · [Licenses](docs/LICENCES.md)

The random split measures performance within the simulator. The task is contemporaneous detection. Future forecasting would require a prediction horizon and temporal evaluation. Scores have not been verified as calibrated probabilities. BioPredict AI would require real device histories and domain-specific validation. [Scientific audit](docs/AUDIT.md)
