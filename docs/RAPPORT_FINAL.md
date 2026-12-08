# Rapport de finalisation

La version est livrée dans une copie locale du projet, en partant du notebook et du modèle du dossier de travail sur le Bureau et de l'ébauche Streamlit retrouvée séparément. Le modèle d'origine a été comparé par SHA-256 et conservé octet pour octet. Le fichier des données brutes et les formules existantes ont été conservés. Dans le notebook distribuable, les chemins locaux des sorties ont été anonymisés.

## Inventaire

| Fichiers | Travail livré |
| --- | --- |
| `app.py`, `.streamlit/config.toml` | Adaptation de l'ébauche à cinq pages, navigation compacte, graphiques et thème, données et modèle réels |
| `src/__init__.py`, `src/preprocessing.py`, `src/train.py`, `src/evaluate.py`, `src/predict.py` | Reconstruction du pipeline, réentraînement, évaluation et inférence partagée |
| `data/example.csv`, `reports/evaluation.json`, `reports/validation_history.csv` | Exemples issus d'AI4I, résultats recalculés, comparaison historique sur la validation |
| `notebooks/maintenance.ipynb`, `models/readme.md` | Anonymisation des chemins affichés et documentation du bundle |
| `requirements.txt`, `.gitignore`, `tests/test_project.py` | Versions testées, exclusions Git, tests scientifiques et d'interface |
| `README.md`, `README_FR.md`, `PROJECT_WALKTHROUGH.md`, `docs/` | Installation, attribution, audit, guide pédagogique et rapport |

## Tests exécutés

- Installation des dépendances en environnement isolé sur macOS avec Python 3.9.6. `pip check` sans conflit.
- Chargement du modèle d'origine, reconstitution du seuil et vérification des résultats sur les 1 500 lignes de test. L'audit donne les six métriques et la matrice.
- Grille historique de 48 candidats sur cinq plis. Comparaison des scores avant et après sauvegarde, puis avec le modèle d'origine.
- Tests automatisés sur le découpage, les entrées invalides, la cohérence entre formulaire et CSV, les colonnes d'export et la reconstruction du score par SHAP.
- Lancement local de Streamlit et test dans le navigateur des cinq pages. Le formulaire de démonstration a affiché les quatre variables dérivées. Le CSV invalide a déclenché un message lisible. Le CSV AI4I a permis de filtrer les alertes et de télécharger un export de quatre lignes, avec deux alertes. Le graphique SHAP individuel s'est affiché.
- Le diagnostic dans le navigateur a repéré des valeurs par défaut entières dans des champs décimaux et une référence CSV résiduelle à une variable supprimée. Les deux parcours ont été rejoués après correction.

Les métriques historiques des autres algorithmes ont été reprises du notebook. Le notebook complet et XGBoost n'ont pas été réexécutés. Aucune validation indépendante sur données industrielles ou biomédicales réelles n'a été effectuée. Voir [l'audit](AUDIT.md) pour les limites de portée et de calibration.

## Démarrage et publication

Suivre [README_FR.md](../README_FR.md) pour l'installation et le lancement. Le [parcours de lecture](../PROJECT_WALKTHROUGH.md) présente le code dans l'ordre des traitements et le [guide des notions](CONCEPTS.md) fournit les exemples et les erreurs courantes.

Pour publier, initialiser Git dans le dossier décompressé, examiner les fichiers à indexer et choisir la licence du code. Créer ensuite un dépôt vide sur GitHub puis associer son URL et pousser la branche principale quand vous êtes prêt. L'attribution du dataset et les licences des bibliothèques sont documentées dans [LICENCES.md](LICENCES.md). Aucun push n'a été effectué.
