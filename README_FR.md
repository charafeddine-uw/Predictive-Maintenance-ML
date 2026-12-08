# Predictive Maintenance AI

[English](README.md) · [Parcours de lecture](PROJECT_WALKTHROUGH.md)

Ce projet détecte des défaillances industrielles à partir de six informations de fonctionnement. Streamlit propose un tableau de bord, un formulaire, l'analyse et l'export CSV, des explications SHAP et une page de présentation. Les prédictions utilisent le Random Forest d'origine et le seuil 0,61.

## Lancer l'application

Environnement testé sur macOS avec Python 3.9.6.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Le formulaire propose des exemples tirés d'AI4I. Pour le CSV, partez de [data/example.csv](data/example.csv). Conservez les six en-têtes, les valeurs numériques avec un point décimal et les unités du modèle. Les séparateurs virgule et point-virgule sont acceptés.

## Résultats vérifiés

Sur 1 500 lignes, le modèle détecte 42 pannes sur 51 et produit 2 fausses alertes. Il classe correctement 1 447 observations normales. Exactitude 99,27 %, précision 95,45 %, rappel 82,35 %, F1 88,42 %, ROC-AUC 98,64 % et AP 90,30 %.

```bash
python -m src.evaluate
python -m src.train
python -m src.train --grid-search --output models/grid-reproduction.joblib
python -m unittest discover -s tests -v
```

`src/evaluate.py` reproduit le découpage stratifié 70/15/15. `src/train.py` entraîne un candidat et choisit le seuil uniquement sur la validation. Le mode grille répète la recherche historique. Le fichier candidat est distinct de `models/model.joblib`.

## Organisation

- `data/` contient AI4I et un exemple d'import. `notebooks/` conserve les expérimentations.
- `features.py` et `src/` couvrent préparation, entraînement, évaluation, inférence et SHAP.
- `app.py` et `.streamlit/` servent l'interface. `reports/` contient les résultats et la comparaison historique.
- `tests/`, `docs/` et le parcours de lecture accompagnent la reproduction et l'apprentissage.

## Données et limites

**AI4I 2020 Predictive Maintenance Dataset**, UCI Machine Learning Repository, CC BY 4.0, DOI 10.24432/C5HS5C. Le projet utilise des mesures synthétiques contemporaines. La généralisation entre machines, la calibration et l'anticipation à un horizon donné restent à démontrer. BioPredict AI demanderait des données et une validation spécifiques aux équipements biomédicaux. [Source UCI](https://archive.ics.uci.edu/dataset/601/ai4i) · [Licences](docs/LICENCES.md) · [Audit](docs/AUDIT.md)

## Préparer la publication

Relire l'audit et la liste des fichiers à publier, choisir la licence du code, puis créer un dépôt Git local et vérifier le contenu indexé avec `git diff --cached --stat`. Créer ensuite un dépôt vide sur GitHub, ajouter son URL comme remote et pousser la branche principale quand vous êtes prêt.
