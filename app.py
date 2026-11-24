"""Atelier ML — application d'analyse de données et d'apprentissage automatique.

Lancement :  streamlit run app.py
"""

import streamlit as st

from mlapp import etat

st.set_page_config(page_title="Atelier ML — IDIA", page_icon=":material/analytics:", layout="wide")
etat.initialiser()

navigation = st.navigation({
    "": [st.Page("vues/accueil.py", title="Accueil", icon=":material/home:", default=True)],
    "Données": [
        st.Page("vues/donnees.py", title="Données", icon=":material/database:"),
        st.Page("vues/exploration.py", title="Exploration", icon=":material/bar_chart:"),
        st.Page("vues/pretraitement.py", title="Prétraitement", icon=":material/cleaning_services:"),
    ],
    "Modèles": [
        st.Page("vues/modelisation.py", title="Modélisation", icon=":material/model_training:"),
        st.Page("vues/comparaison.py", title="Comparaison", icon=":material/leaderboard:"),
        st.Page("vues/export.py", title="Export", icon=":material/download:"),
    ],
    "Aide": [st.Page("vues/tutoriels.py", title="Tutoriels", icon=":material/school:")],
})

with st.sidebar:
    s = st.session_state
    st.caption("JEU DE DONNÉES COURANT")
    if s.df is None:
        st.write("Aucun")
    else:
        st.write(f"**{s.nom_dataset}**")
        st.caption(f"{len(s.df):,} lignes × {s.df.shape[1]} colonnes · {int(s.df.isna().sum().sum())} valeur(s) manquante(s)".replace(",", " "))
        st.caption(f"{len(s.historique)} transformation(s) · {len(s.resultats)} modèle(s) entraîné(s)")

etat.afficher_annonce()
navigation.run()
