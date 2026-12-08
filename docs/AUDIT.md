# Audit scientifique et technique

## Provenance et intégrité

Projet source retrouvé avec le notebook, le CSV, le module de variables physiques et le bundle Joblib. Une ébauche Streamlit séparée utilisait déjà ce bundle, mais affichait des métriques codées en dur et des scénarios fictifs. La version livrée réutilise le bundle d'origine. Le notebook conserve ses cellules et résultats. Les chemins personnels de ses sorties textuelles ont été anonymisés dans la copie destinée à GitHub.

Le CSV local correspond octet pour octet à celui de l'archive AI4I locale. 10 000 lignes, 14 colonnes, 339 défaillances, zéro valeur manquante et zéro ligne intégralement dupliquée. Les lots reconstitués comptent 7 000, 1 500 et 1 500 lignes et respectivement 237, 51 et 51 défaillances.

## Fuite, séparation et sélection

- Le notebook exclut la cible, les deux identifiants et les cinq indicateurs de modes de défaillance. Le pipeline reçoit les six entrées en exploitation.
- Le scaler initial apprend sur l'entraînement. La recherche sur grille enveloppe le prétraitement dans le pipeline et le réajuste dans chaque pli. Les quatre calculs physiques sont ligne par ligne.
- Les indices des lots sont disjoints et le test intervient après le choix du modèle et du seuil dans la procédure observée. La stratification aléatoire mélange les périodes. Elle ne démontre ni indépendance temporelle, ni généralisation entre machines.
- La forêt réutilise les hyperparamètres déterminés en validation croisée sans les variables physiques. Les qualificatifs « optimisé » décrivent cette grille historique. Le pipeline enrichi n'a pas fait l'objet de sa propre grille.
- La classe rare justifie F1, rappel, précision et AP. Le poids `balanced` pénalise davantage les erreurs sur la classe rare. Le notebook compare aussi la pondération par ratio de XGBoost.
- La puissance, l'écart thermique et l'interaction usure–couple sont proches des variables qui gouvernent certaines règles de panne du simulateur. Leur intérêt pour une détection contemporaine est cohérent. Un système d'anticipation devrait définir un horizon et n'utiliser que les signaux antérieurs à cet horizon.
- Le notebook transforme le lot de test avant son évaluation finale avec un scaler déjà appris. Cela ne change pas les paramètres. Le script de reproduction consulte ses entrées uniquement après avoir gelé le candidat et son seuil.

## Évaluation reproduite

Random Forest, 100 arbres, profondeur maximale 20, minimum 4 observations par feuille, poids de classes équilibrés, graine 42. La grille de 240 ajustements retrouve les mêmes paramètres et un F1 moyen de 0,627076. La validation retrouve le seuil de 0,61. Le réentraînement reproduit les scores du modèle historique à une tolérance absolue de 10⁻¹². Les scores du nouveau pipeline sont identiques avant et après sauvegarde.

| Lot | Exactitude | Précision | Rappel | F1 | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 99,07 % | 91,11 % | 80,39 % | 85,42 % | 98,13 % | 87,72 % |
| Test | 99,27 % | 95,45 % | 82,35 % | 88,42 % | 98,64 % | 90,30 % |

Matrice de test, lignes réelles et colonnes prédites, ordre 0 puis 1. `[[1447, 2], [9, 42]]`. Les comparaisons des autres algorithmes dans le dashboard reprennent les sorties historiques des cellules 23, 38 et 49. Le réentraînement automatisé concerne le Random Forest de référence.

## Correctifs et limites

L'application charge les résultats recalculés, utilise de vraies lignes AI4I, partage la validation entre formulaire et CSV et applique le seuil enregistré. L'import vérifie le schéma, les champs mal formés, les mesures non finies et les catégories. SHAP explique la sortie de classe 1 et les tests vérifient son additivité. Le notebook et le fichier Joblib d'origine conservent leurs rôles distincts d'archive d'expérimentation et d'artefact d'inférence.

Le score n'a pas fait l'objet d'une étude de calibration. L'import vérifie les contraintes physiques élémentaires et la lisibilité des valeurs, sans certifier les unités ni la similarité au domaine d'entraînement. Les résultats reposent sur un simulateur et un seul découpage historique. BioPredict AI nécessitera des données biomédicales réelles, un horizon et un protocole de validation propres à l'usage prévu.
