"""Page Meilleur modèle : essayer toutes les méthodes adaptées, garder la meilleure, comparer les modèles entraînés."""

import streamlit as st

from mlapp import etat, evaluation, interface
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
interface.afficher_recherche(tache, cible)

st.divider()
st.subheader("Comparer vos modèles entraînés")
if not s.resultats:
    st.info("Aucun modèle entraîné pour l'instant. Gardez le meilleur modèle ci-dessus ou entraînez-en un dans la page Modèle.")
else:
    taches_presentes = [t for t in (CLASSIFICATION, REGRESSION, CLUSTERING) if any(r["tache"] == t for r in s.resultats.values())]
    tache_vue = st.segmented_control("Tâche", taches_presentes, default=taches_presentes[0], label_visibility="collapsed") or taches_presentes[0]
    du_type = {nom: r for nom, r in s.resultats.items() if r["tache"] == tache_vue}
    if len({(r["dataset"], r["cible"], r["n_train"] + r["n_test"]) for r in du_type.values()}) > 1:
        st.warning("Ces modèles n'ont pas tous le même jeu de données, la même cible ou le même nombre de lignes (une "
                   "préparation a pu en retirer) : leurs scores ne sont pas directement comparables.")
    interface.afficher_classement(du_type)

    st.subheader("Détail d'un modèle")
    choisi = st.selectbox("Modèle", evaluation.tableau_resume(du_type)["Modèle"].tolist())
    interface.afficher_resultat(choisi, s.resultats[choisi], prefixe="cmp")

    st.divider()
    g, d = st.columns([3, 1])
    a_retirer = g.multiselect("Retirer des modèles", list(s.resultats), label_visibility="collapsed", placeholder="Modèles à retirer")
    if d.button("Retirer", disabled=not a_retirer, width="stretch"):
        s.resultats = {k: v for k, v in s.resultats.items() if k not in a_retirer}
        st.rerun()

interface.etape_suivante("vues/export.py", "5. Export")
