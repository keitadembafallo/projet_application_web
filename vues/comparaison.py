"""Page Meilleur modèle : essayer toutes les méthodes adaptées, garder la meilleure, comparer les modèles entraînés."""

import streamlit as st

from mlapp import etat, evaluation, graphiques, interface
from mlapp.modeles import CLASSIFICATION, CLUSTERING, REGRESSION

st.title("Trouver le meilleur modèle")
df = etat.exiger_donnees()
s = st.session_state
st.write("L'application essaie toutes les méthodes adaptées à vos données, avec leurs réglages par défaut, "
         "et vous présente la meilleure.")

cible, tache, variables = interface.choisir_cible_et_variables(df, "meilleur")
if len(df) > 5000:
    st.info("Jeu de données volumineux : la recherche peut demander une à deux minutes.", icon=":material/schedule:")
if st.button("Trouver le meilleur modèle", type="primary", icon=":material/trophy:", disabled=not variables):
    interface.lancer_recherche(df, tache, variables, cible)
interface.afficher_recherche()

st.divider()
st.subheader("Comparer vos modèles entraînés")
if not s.resultats:
    st.info("Aucun modèle entraîné pour l'instant. Gardez le meilleur modèle ci-dessus ou entraînez-en un dans la page Modèle.")
else:
    tableau = evaluation.tableau_comparatif(s.resultats)
    taches_presentes = [t for t in (CLASSIFICATION, REGRESSION, CLUSTERING) if t in tableau["Tâche"].values]
    tache_vue = st.segmented_control("Tâche", taches_presentes, default=taches_presentes[0], label_visibility="collapsed") or taches_presentes[0]
    vue = tableau[tableau["Tâche"] == tache_vue].dropna(axis=1, how="all")
    groupes = vue.groupby(["Jeu de données", "Cible"]).ngroups
    if groupes > 1:
        st.warning("Ces modèles n'ont pas tous le même jeu de données ou la même cible : leurs scores ne sont pas directement comparables.")

    metriques = [c for c in vue.columns if c in ("R²", "MAE", "RMSE", "MSE", "Exactitude", "F1", "Précision", "Rappel", "AUC",
                                                 "Silhouette", "Inertie", "Davies-Bouldin", "Calinski-Harabasz") or c.endswith("(CV)")]
    principale = evaluation.METRIQUE_PRINCIPALE[tache_vue][0]
    metrique = st.selectbox("Métrique de classement", metriques, index=metriques.index(principale) if principale in metriques else 0)
    plus_grand = metrique.replace(" (CV)", "") not in interface.SENS_INVERSE
    vue = vue.sort_values(metrique, ascending=not plus_grand)

    meilleur = vue.iloc[0]
    st.success(f"Meilleur modèle selon {metrique} : **{meilleur['Modèle']}** ({meilleur[metrique]:.4g})", icon=":material/trophy:")
    st.plotly_chart(graphiques.comparaison(vue, metrique, plus_grand), width="stretch")
    st.dataframe(vue.drop(columns=["Tâche"]).round(4), hide_index=True, width="stretch")

    st.subheader("Détail d'un modèle")
    choisi = st.selectbox("Modèle", vue["Modèle"].tolist())
    interface.afficher_resultat(choisi, s.resultats[choisi], prefixe="cmp")

    st.divider()
    g, d = st.columns([3, 1])
    a_retirer = g.multiselect("Retirer des modèles", list(s.resultats), label_visibility="collapsed", placeholder="Modèles à retirer")
    if d.button("Retirer", disabled=not a_retirer, width="stretch"):
        s.resultats = {k: v for k, v in s.resultats.items() if k not in a_retirer}
        st.rerun()

interface.etape_suivante("vues/export.py", "5. Export")
