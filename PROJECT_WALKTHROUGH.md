# Comprendre le projet de bout en bout

1. **Données brutes.** Ouvrir `data/ai4i2020.csv` puis les cellules 0 à 9 du notebook. Repérer le type L, M ou H, les cinq mesures numériques, la cible et les colonnes retirées. Comparer les 339 pannes et les 9 661 observations normales.
2. **Séparation.** Lire `split_data()` dans `src/evaluate.py`. Observer le premier découpage 70/30 et le second 15/15. La stratification préserve le ratio de pannes.
3. **Premier repère.** Lire les essais du notebook (cellules 10–29). Comparer la classe majoritaire, la régression logistique, sa version pondérée, l'arbre et la forêt. Regarder pourquoi la précision et le rappel changent ensemble quand le seuil varie.
4. **Sélection.** Suivre les cellules 30–49, puis `src/preprocessing.py` et `src/train.py`. La grille ajuste les paramètres des arbres sur les plis d'entraînement. La forêt sélectionnée est réajustée après ajout des variables de `features.py`. Sur la validation, le seuil 0,61 maximise le F1 de cette forêt sur la grille explorée.
5. **Évaluation.** Lancer `python -m src.evaluate`. Relier la matrice de confusion aux métriques et examiner les courbes calculées à partir des scores de test. Lire [l'audit](docs/AUDIT.md) avant de généraliser ces résultats.
6. **Sauvegarde.** Lire la cellule 68 et le module d'entraînement. Le bundle enregistre le pipeline ajusté, les noms de colonnes et le seuil. Le script de reproduction écrit un nouvel artefact et vérifie ses scores après rechargement.
7. **Inférence.** Suivre `load_model → validate → predict` dans `src/predict.py`. Comparer les valeurs d'une ligne de `data/example.csv` à celles du formulaire.
8. **Explication.** Lire `explain()`. Le même prétraitement prépare l'entrée pour SHAP. Additionner les contributions à la référence puis comparer le résultat au score.
9. **Application.** Lancer Streamlit et ouvrir les cinq pages. Importer le CSV d'exemple, filtrer les alertes et exporter les résultats. Lire `app.py` pour relier chaque action à son module.
10. **Tests.** Lire `tests/test_project.py` et reproduire les contrôles. Revenir au [guide des notions](docs/CONCEPTS.md) pour les extraits et erreurs courantes.
