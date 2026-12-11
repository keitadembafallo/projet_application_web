"""Atelier ML — application d'analyse de données et d'apprentissage automatique.

Lancement :  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from mlapp import etat, theme

st.set_page_config(page_title="Atelier ML — IDIA", page_icon=":material/analytics:", layout="wide")
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")
theme.appliquer()
etat.initialiser()

navigation = st.navigation({
    "": [st.Page("vues/accueil.py", title="Accueil", icon=":material/home:", default=True)],
    "Étapes": [
        st.Page("vues/donnees.py", title="1. Données", icon=":material/database:"),
        st.Page("vues/exploration.py", title="2. Exploration", icon=":material/bar_chart:"),
        st.Page("vues/preparation.py", title="3. Préparation", icon=":material/cleaning_services:"),
        st.Page("vues/modele.py", title="4. Modèle", icon=":material/model_training:"),
        st.Page("vues/comparaison.py", title="Trouver le meilleur modèle", icon=":material/trophy:"),
        st.Page("vues/comparer.py", title="Comparer les modèles", icon=":material/leaderboard:"),
        st.Page("vues/export.py", title="5. Export", icon=":material/download:"),
    ],
    "Aide": [st.Page("vues/tutoriels.py", title="Tutoriels", icon=":material/school:")],
})


def barre_laterale() -> None:
    s = st.session_state
    with st.sidebar:
        theme.choix_theme()
        with st.container(border=True):
            st.caption("JEU DE DONNÉES COURANT")
            if s.df is None:
                st.write("Aucun")
            else:
                st.write(f"**{s.nom_dataset}**")
                st.caption(f"{len(s.df):,} lignes × {s.df.shape[1]} colonnes · "
                           f"{int(s.df.isna().sum().sum())} valeur(s) manquante(s)".replace(",", " "))
        with st.container(border=True):
            etapes = etat.progression()
            faites = sum(faite for _, faite in etapes)
            st.caption(f"PROGRESSION · {faites}/{len(etapes)}")
            st.progress(faites / len(etapes) if etapes else 0.0)
            for etape, faite in etapes:
                st.markdown(f":green[:material/check_circle:] {etape}" if faite
                            else f":gray[:material/radio_button_unchecked: {etape}]")


etat.afficher_annonce()
try:
    navigation.run()
finally:  # après la page, pour refléter ses changements, même si elle s'arrête tôt (st.stop)
    barre_laterale()
