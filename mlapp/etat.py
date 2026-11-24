"""Gestion de l'état de la session Streamlit (jeu de données courant, historique, modèles)."""

from __future__ import annotations

import streamlit as st

PROFONDEUR_ANNULATION = 10


def initialiser() -> None:
    valeurs = {"df": None, "df_origine": None, "nom_dataset": "", "historique": [], "pile": [],
               "resultats": {}, "cible_suggeree": None, "tache_suggeree": None, "version": 0, "dernier_modele": None}
    for cle, valeur in valeurs.items():
        st.session_state.setdefault(cle, valeur)


def definir_dataset(df, nom: str, cible: str | None = None, tache: str | None = None) -> None:
    """Remplace le jeu de données courant et repart d'un historique vide."""
    s = st.session_state
    s.df, s.df_origine, s.nom_dataset = df, df.copy(), nom
    s.historique, s.pile = [], []
    s.cible_suggeree, s.tache_suggeree = cible, tache
    s.version += 1  # invalide les widgets liés à l'ancien jeu de données


def appliquer(nouveau_df, message: str) -> None:
    """Enregistre une transformation (avec possibilité d'annulation)."""
    s = st.session_state
    s.pile = (s.pile + [s.df])[-PROFONDEUR_ANNULATION:]
    s.df = nouveau_df
    s.historique = s.historique + [message]
    s.version += 1


def annuler() -> bool:
    s = st.session_state
    if not s.pile:
        return False
    s.df = s.pile[-1]
    s.pile, s.historique = s.pile[:-1], s.historique[:-1]
    s.version += 1
    return True


def reinitialiser() -> None:
    s = st.session_state
    s.df, s.historique, s.pile = s.df_origine.copy(), [], []
    s.version += 1


def exiger_donnees():
    """Arrête la page avec un message clair si aucun jeu de données n'est chargé."""
    if st.session_state.get("df") is None:
        st.info("Aucun jeu de données chargé. Commencez par la page **Données**.")
        st.page_link("vues/donnees.py", label="Aller à la page Données", icon=":material/database:")
        st.stop()
    return st.session_state.df


def cle(nom: str) -> str:
    """Clé de widget liée à la version du jeu de données."""
    return f"{nom}_{st.session_state.version}"


def annoncer(message: str) -> None:
    """Message affiché en notification au prochain rafraîchissement de la page."""
    st.session_state["_annonce"] = message


def afficher_annonce() -> None:
    message = st.session_state.pop("_annonce", None)
    if message:
        st.toast(message, icon=":material/check_circle:")
