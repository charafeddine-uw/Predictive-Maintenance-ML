# Les notions du projet, en pratique

Les extraits illustrent les opérations du notebook ou du code de production. Les indices de cellules ci-dessous commencent à zéro.

## 1. Machine learning supervisé

Un classifieur apprend à associer des entrées à une classe à partir d'exemples annotés. Ici, les six mesures et le type de produit servent à détecter une défaillance observée. Par exemple, deux observations de couple proche peuvent avoir des labels différents si leur vitesse diffère.

```python
pipeline.fit(train[COLS], train[TARGET])  # src/train.py
```

Éviter de donner le label au modèle comme entrée. Définir d'abord le moment où chaque entrée est disponible.

## 2. Étapes du projet

Le découpage isole les décisions de conception de leur évaluation. Sur 10 000 lignes, 7 000 servent à entraîner et à faire la validation croisée, 1 500 à choisir le seuil et 1 500 à mesurer le résultat final. La stratification conserve environ 3,4 % de pannes dans chaque lot.

```python
train, val, test = split_data()  # src/evaluate.py
```

Éviter de modifier le modèle après avoir regardé le test. Pour des historiques réels, séparer par période et équipement selon le cas d'usage.

## 3. Prétraitement

Transformer les entrées rend les colonnes utilisables par les estimateurs. Le scaler centre et réduit les mesures numériques et facilite notamment l'ajustement de la régression logistique. Le codage one-hot crée des indicateurs par type, par exemple `Type_M = 1` pour une qualité M. Le pipeline final conserve ce prétraitement pour reproduire le modèle historique.

```python
ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
])  # src/preprocessing.py
```

Ajuster les transformations apprises uniquement sur le lot d'entraînement, y compris au sein de chaque pli. Un arbre n'a généralement pas besoin de standardisation.

## 4. Pipeline

Un pipeline enchaîne les mêmes étapes à l'entraînement et à l'inférence. Il calcule la puissance, normalise la colonne et la transmet à la forêt à partir de la ligne brute.

```python
pipeline = build_pipeline()  # src/preprocessing.py
scores = pipeline.fit(train[COLS], train[TARGET]).predict_proba(val[COLS])
```

Éviter de reproduire manuellement le prétraitement dans l'application ou de transformer les données deux fois.

## 5. Régression logistique

Elle combine les entrées avec des poids pour classer les observations. C'est un premier repère simple à comparer à des modèles non linéaires. Par exemple, si un signal augmente la sortie et un autre la diminue, leurs effets s'additionnent dans le logit.

```python
LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
# notebook, variantes avec et sans pondération
```

Le signe d'un coefficient dépend des autres entrées. Éviter d'en tirer une relation causale.

## 6. Arbre de décision

Un arbre découpe les observations par questions successives, par exemple « la vitesse dépasse-t-elle ce seuil ? ». Il sert à explorer des règles non linéaires faciles à visualiser.

```python
DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced")
# notebook, cellule 21
```

Un arbre très profond peut mémoriser les exemples. Vérifier ses erreurs sur des observations tenues à part.

## 7. Random Forest

Une forêt moyenne les estimations de plusieurs arbres entraînés sur des échantillons et sous-ensembles de variables différents. Elle peut combiner des signaux comme l'usure et le couple en réduisant la variabilité d'un arbre isolé.

```python
RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=4,
                       class_weight="balanced", random_state=42, n_jobs=1)
# src/preprocessing.py
```

La sortie moyenne des arbres ne garantit pas la calibration. La pondération des classes influence également les scores.

## 8. XGBoost

Le boosting construit des arbres successifs qui corrigent la fonction de perte de l'ensemble. Le notebook l'utilise comme concurrent de la forêt. Par exemple, une panne sous-estimée peut bénéficier d'une correction au tour suivant.

```python
ratio = (y_train == 0).sum() / (y_train == 1).sum()
XGBClassifier(n_estimators=200, max_depth=4, learning_rate=.05,
              scale_pos_weight=ratio, eval_metric="logloss", random_state=42)
# notebook, cellules 42–49
```

Calculer le ratio sur l'entraînement uniquement et comparer les modèles sur la même validation.

## 9. Validation croisée

On partitionne les données d'entraînement en plis, puis on alterne la partie servant à évaluer. Avec cinq plis, environ 1 400 des 7 000 observations évaluent chaque ajustement. La stratification répartit les rares pannes.

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

Passer le pipeline entier à la validation croisée. Un scaler préajusté sur les cinq plis expose les statistiques des plis tenus à part.

## 10. GridSearchCV

Une grille teste des configurations selon le F1 moyen sur les plis. Le notebook a testé 48 combinaisons, dont 100 ou 200 arbres et plusieurs limites de profondeur.

```bash
python -m src.train --grid-search --output models/grid-reproduction.joblib
```

La configuration gagnante a été cherchée sans variables physiques, puis transférée au pipeline enrichi. Considérer ce transfert comme un choix, avec un optimum potentiellement différent sur les nouvelles entrées.

## 11. Variables physiques

On combine les mesures pour rendre un signal pertinent plus facile à exploiter. À 1 500 tr/min, la vitesse angulaire vaut environ 157 rad/s. À 40 N·m, la puissance vaut environ 6,28 kW.

```python
angular_speed = rpm * 2 * np.pi / 60
power = torque * angular_speed  # features.py, en watts
```

Le pipeline calcule aussi l'écart de température et le produit usure × couple. Vérifier les unités et n'utiliser que des signaux disponibles au moment de la décision.

## 12. Métriques

La précision mesure la proportion de vraies pannes parmi les alertes, le rappel la proportion de pannes détectées, et le F1 leur moyenne harmonique. Sur le test, le rappel est 42/51 et la précision 42/44. ROC-AUC et AP mesurent la qualité du classement à travers les seuils. AP résume la précision en fonction du rappel, particulièrement utile quand la classe positive est rare.

```python
metrics(y_test, scores, threshold)  # src/evaluate.py
```

Ne pas se contenter de l'exactitude. Prédire toujours « normal » donne environ 96,6 % de bonnes réponses avec zéro panne détectée.

## 13. Seuil de décision

Le seuil transforme un score en alerte. À 0,61, un score de 0,63 déclenche une alerte et un score de 0,60 reste sous le seuil. Le projet retient le F1 maximal sur la validation avec une grille de 0,01 à 0,99.

```python
threshold = best_threshold(val[TARGET], validation_scores)
classes = scores >= threshold  # src/predict.py
```

Choisir le seuil sans consulter le test. En production, choisir un critère accordé au coût des fausses alertes et pannes manquées.

## 14. SHAP et explicabilité

SHAP décompose un score individuel en référence et contributions signées. Une contribution de +0,12 augmente la sortie expliquée de 0,12 point sur l'échelle 0–1 par rapport à cette référence, toutes les contributions entrant dans la somme. L'application explique la sortie de classe 1 du Random Forest.

```python
explanation = explain(bundle, inputs)  # src/predict.py
reconstructed = explanation.base_values + explanation.values.sum()
```

Les entrées expliquées sont celles du pipeline après transformation. Ne pas confondre l'importance globale des divisions d'arbres, une contribution SHAP individuelle et une cause physique.

## 15. Joblib

Joblib sauvegarde le pipeline, le seuil et l'ordre des entrées pour réutiliser le même modèle. Par exemple, après rechargement, la même ligne renvoie le même score.

```python
joblib.dump(candidate, destination)
restored = load_model(destination)  # src/train.py
```

Charger uniquement des artefacts de confiance et conserver les versions des bibliothèques. Le fichier d'origine référence `features.create_features`, donc le module racine doit être disponible.

## 16. Inférence

L'inférence applique un modèle existant à une nouvelle observation. Dans le CSV, chaque ligne fournit six entrées et reçoit un score et une classe. Les autres colonnes sont restituées à l'export.

```python
result, scores, classes = analyze_csv(bundle, uploaded_bytes)
```

Rejeter les valeurs manquantes ou infinies, les unités incohérentes et les catégories invalides. Interpréter avec prudence une mesure éloignée de la plage synthétique d'entraînement.

## 17. Architecture de l'application

Streamlit recueille les entrées et affiche les résultats. `src/predict.py` centralise les règles communes. Par exemple, la même observation importée en CSV ou saisie dans le formulaire passe par la même fonction de prédiction.

```text
Formulaire / CSV → validation → pipeline Joblib → score → seuil → classe
                                    └→ transformations + forêt → SHAP
```

Éviter de placer des chemins propres à une machine ou des métriques saisies à la main dans l'interface. Le tableau de bord charge son évaluation recalculée depuis `reports/evaluation.json`.
