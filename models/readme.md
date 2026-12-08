# Artéfact historique

`model.joblib` contient le pipeline Random Forest entraîné dans le notebook, le seuil 0,61 et l'ordre des six entrées. Il référence `features.create_features` et utilise scikit-learn 1.6.1.

`python -m src.train` crée par défaut `models/reproduced.joblib`. Charger des fichiers Joblib de provenance connue uniquement.
