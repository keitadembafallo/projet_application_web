"""Page Comparer les modèles : les modèles entraînés côte à côte, du meilleur au moins bon."""

import streamlit as st

from mlapp import etat, evaluation, interface, theme
from mlapp.modeles import CLASSIFICATION, CLUSTERING, REGRESSION

theme.entete("Comparer les modèles", "Vos modèles côte à côte, du meilleur au moins bon.", "comparer", "Bilan")
etat.exiger_donnees()
s = st.session_state
st.write("Les modèles que vous avez entraînés (page Modèle) ou gardés (page Trouver le meilleur modèle), "
         "classés du meilleur au moins bon.")

if not s.resultats:
    st.info("Aucun modèle entraîné pour l'instant. Entraînez-en un dans la page Modèle, ou gardez le meilleur "
            "dans la page Trouver le meilleur modèle.")
    gauche, droite = st.columns(2)
    gauche.page_link("vues/modele.py", label="Aller à la page Modèle", icon=":material/model_training:")
    droite.page_link("vues/comparaison.py", label="Trouver le meilleur modèle", icon=":material/leaderboard:")
else:
    taches_presentes = [t for t in (CLASSIFICATION, REGRESSION, CLUSTERING) if any(r["tache"] == t for r in s.resultats.values())]
    tache_vue = st.segmented_control("Tâche", taches_presentes, default=taches_presentes[0], label_visibility="collapsed") or taches_presentes[0]
    du_type = {nom: r for nom, r in s.resultats.items() if r["tache"] == tache_vue}
    if len({(r["cible"], r["n_train"] + r["n_test"]) for r in du_type.values()}) > 1:
        st.warning("Ces modèles n'ont pas tous la même variable à prédire ou le même nombre de lignes (une préparation "
                   "a pu en retirer) : leurs scores ne sont pas directement comparables.")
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
