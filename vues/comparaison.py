"""Page Meilleur modèle : essayer toutes les méthodes adaptées et garder la meilleure."""

import streamlit as st

from mlapp import etat, interface, theme

theme.entete("Trouver le meilleur modèle", "Toutes les méthodes adaptées sont essayées : la meilleure vous est présentée.", "meilleur", "Étape 4 · automatique")
df = etat.exiger_donnees()
st.write("L'application essaie toutes les méthodes adaptées à vos données, avec leurs réglages par défaut, "
         "et vous présente la meilleure.")

cible, tache, variables, selection_auto = interface.choisir_cible_et_variables(df, "meilleur")
if len(df) > 5000:
    st.info("Jeu de données volumineux : la recherche peut demander une à deux minutes.", icon=":material/schedule:")
if st.button("Trouver le meilleur modèle", type="primary", icon=":material/trophy:", disabled=not variables):
    interface.lancer_recherche(df, tache, variables, cible, selection_auto)
interface.afficher_recherche(tache, cible)

interface.etape_suivante("vues/comparer.py", "Comparer les modèles")
