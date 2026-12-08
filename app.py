import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from features import create_features
from src.predict import COLS, MODEL, ROOT, analyze_csv, explain, load_model, predict, validate

EXAMPLE = ROOT / "data/example.csv"
EXAMPLES = {f"Exemple AI4I {i + 1}": values for i, values in
            enumerate(pd.read_csv(EXAMPLE).itertuples(index=False, name=None))}
st.set_page_config(page_title="Predictive Maintenance AI", layout="wide")
st.title("Predictive Maintenance AI")
page = st.selectbox("Page", ["Dashboard", "Prédiction individuelle",
                                  "Analyse CSV", "Explicabilité SHAP", "À propos"])


@st.cache_resource
def cached_model(path, stamp):
    return load_model(path)


def input_form(prefix):
    example = st.selectbox('Exemple de départ', ["Saisie personnalisée", *EXAMPLES], key=prefix+'example')
    vals = EXAMPLES.get(example, EXAMPLES[next(iter(EXAMPLES))])
    # Une clé distincte par scénario conserve les valeurs correctement.
    key = prefix + example
    with st.form(key+'form'):
        a, b = st.columns(2)
        typ = a.selectbox('Type de produit', ['L','M','H'], index=['L','M','H'].index(vals[0]), key=key+'type')
        air = a.number_input('Température ambiante (K)', min_value=0., value=float(vals[1]), key=key+'air')
        process = b.number_input('Température du processus (K)', min_value=0., value=float(vals[2]), key=key+'process')
        rpm = a.number_input('Vitesse (tr/min)', min_value=0., value=float(vals[3]), key=key+'rpm')
        torque = b.number_input('Couple (N·m)', min_value=0., value=float(vals[4]), key=key+'torque')
        wear = b.number_input('Usure (min)', min_value=0., value=float(vals[5]), key=key+'wear')
        submitted = st.form_submit_button('Analyser la machine', type='primary')
    return pd.DataFrame([[typ, air, process, rpm, torque, wear]], columns=COLS), submitted


def show_result(score, pred):
    st.metric('Score de défaillance', f'{score:.2%}')
    st.progress(float(score))
    if pred:
        st.warning('Classe 1 · Défaillance détectée selon le modèle. Examinez cette observation.')
    else:
        st.success('Classe 0 · Le score reste sous le seuil d’alerte.')
    st.caption(f'Seuil enregistré : {threshold:.2%}. Le score n’est pas nécessairement une probabilité calibrée. Une classe 0 ne garantit pas l’absence de panne.')

if page == "Dashboard":
    st.header("Détection de défaillances industrielles")
    st.write("Six mesures de fonctionnement alimentent un Random Forest qui repère les observations compatibles avec une défaillance.")
    st.caption("AI4I 2020 · 10 000 observations synthétiques · 339 défaillances · Test de 1 500 observations")
    report = json.loads((ROOT / "reports/evaluation.json").read_text())
    for names in [("Accuracy", "Precision", "Recall"), ("F1", "ROC-AUC", "AP")]:
        labels = {"Accuracy": "Exactitude", "Precision": "Précision", "Recall": "Rappel",
                  "F1": "Score F1", "ROC-AUC": "Aire ROC", "AP": "Précision moyenne"}
        for col, name in zip(st.columns(3), names):
            col.metric(labels[name], f"{report['test'][name]:.2%}")
    st.subheader("Matrice de confusion")
    tn, fp = report["confusion"][0]
    fn, tp = report["confusion"][1]
    st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["Normal observé", "Panne observée"],
                             columns=["Normal prédit", "Panne prédite"]))
    st.write(f"Le modèle a détecté {tp} des {tp + fn} pannes. Il a manqué {fn} pannes et déclenché {fp} fausses alertes.")
    for col, key, title, labels in zip(st.columns(2), ("roc", "pr"),
            ("Courbe ROC", "Courbe précision–rappel"),
            (("Taux de fausses alertes", "Taux de pannes détectées"), ("Rappel", "Précision"))):
        with col:
            st.subheader(title)
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(*report[key], color="#007A72")
            ax.set(xlabel=labels[0], ylabel=labels[1], xlim=(0, 1.01), ylim=(0, 1.02))
            ax.grid(alpha=.22)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    st.subheader("Évolution sur la validation")
    history = pd.read_csv(ROOT / "reports/validation_history.csv")
    st.bar_chart(history.set_index("Modèle")[["F1"]], horizontal=True)
    st.dataframe(history, hide_index=True)
    st.caption("Comparaison historique issue du notebook. Les seuils des deux dernières expériences ont été choisis sur la validation.")
    st.info("Les données synthétiques et la séparation aléatoire limitent la portée des résultats. L’étude porte sur l’état mesuré au moment de l’observation.")
    st.stop()

if page == "À propos":
    st.header("À propos du projet")
    st.write("Projet d’apprentissage en machine learning appliqué à la détection de défaillances industrielles.")
    st.subheader("Méthodologie")
    st.write("Séparation stratifiée 70/15/15. Entraînement et validation croisée sur les 70 %. Choix du seuil sur les 15 % de validation. Évaluation du pipeline figé sur les 15 % de test.")
    st.subheader("Technologies et architecture")
    st.write("Python, pandas, scikit-learn, Joblib, SHAP et Streamlit. Le notebook retrace les essais. Le pipeline compose les calculs physiques, le prétraitement et la forêt. Les pages utilisent le même module d’inférence.")
    st.subheader("Perspectives biomédicales")
    st.write("BioPredict AI nécessiterait des historiques horodatés réels, une cible à horizon défini, des tests sur des appareils et périodes distincts et une validation adaptée au contexte biomédical. Ce prototype est pédagogique.")
    st.link_button("Consulter la source UCI", "https://doi.org/10.24432/C5HS5C")
    st.stop()

try:
    bundle = cached_model(str(MODEL), MODEL.stat().st_mtime_ns)
except (OSError, ValueError, ImportError) as exc:
    st.error(f"Chargement du pipeline impossible : {exc}")
    st.stop()
threshold = bundle["threshold"]

if page == 'Prédiction individuelle':
    st.header('Analyser une machine')
    X, submitted = input_form('pred')
    if submitted:
        try:
            scores, preds = predict(bundle, X)
            show_result(scores[0], preds[0])
            fe = create_features(validate(X))
            a,b,c,d = st.columns(4)
            a.metric('Écart thermique', f"{fe['Temperature difference'].iloc[0]:.1f} K")
            b.metric('Puissance mécanique', f"{fe['Mechanical power'].iloc[0]/1000:.2f} kW")
            c.metric('Usure × couple', f"{fe['Wear torque interaction'].iloc[0]:.0f}")
            d.metric('Vitesse angulaire', f"{fe['Angular speed'].iloc[0]:.1f} rad/s")
        except ValueError as exc:
            st.error(str(exc))
elif page == 'Analyse CSV':
    st.header('Analyser plusieurs observations')
    st.download_button("Télécharger un exemple CSV", EXAMPLE.read_bytes(), "exemple.csv", "text/csv")
    upload = st.file_uploader("Importer un CSV UTF-8 (virgule ou point-virgule)", type="csv")
    if upload is not None:
        try:
            result, scores, preds = analyze_csv(bundle, upload.getvalue())
            total, alerts_metric, normal = st.columns(3)
            alert_count = int(preds.sum())
            total.metric("Observations", len(result))
            alerts_metric.metric("Alertes", alert_count)
            normal.metric("Sans alerte", len(result) - alert_count)
            st.bar_chart(pd.Series({'Sans alerte': int((preds == 0).sum()), 'Alertes': int(preds.sum())}))
            alerts = st.checkbox('Afficher uniquement les alertes')
            st.dataframe(result.loc[preds == 1] if alerts else result, width="stretch")
            st.download_button('Exporter les prédictions', result.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv', 'text/csv')
        except ValueError as exc:
            st.error(f'Analyse impossible : {exc}')
else:
    st.header('Comprendre une prédiction avec SHAP')
    st.caption('Les contributions expliquent le modèle, pas les causes physiques certaines de la panne.')
    model = bundle["model"]
    names = model.named_steps["preprocessor"].get_feature_names_out()
    importance = pd.Series(model.named_steps["model"].feature_importances_, index=names)
    st.subheader("Importance globale dans la forêt")
    st.bar_chart(importance.sort_values(ascending=False), horizontal=True)
    st.caption("Ces valeurs mesurent l’usage des variables dans les séparations des arbres. Des variables corrélées peuvent se partager l’importance.")
    st.subheader("Contribution à un score individuel")
    X, submitted = input_form('shap')
    if submitted:
        try:
            import shap
            scores, preds = predict(bundle, X)
            show_result(scores[0], preds[0])
            explanation = explain(bundle, X)
            shap.plots.waterfall(explanation, show=False)
            fig = plt.gcf()
            st.pyplot(fig)
            plt.close(fig)
            table = pd.DataFrame({'Caractéristique':names, 'Contribution SHAP':explanation.values})
            st.dataframe(table.sort_values('Contribution SHAP', key=abs, ascending=False), width="stretch")
            st.caption('Contribution positive : augmente la sortie expliquée ; négative : la diminue. Le score de départ et les contributions s’additionnent pour retrouver le score de défaillance.')
        except ImportError:
            st.error('SHAP est absent ou incompatible. Installez les dépendances dans le même environnement Python.')
        except (ValueError, RuntimeError) as exc:
            st.error(f'Explication impossible : {exc}')
