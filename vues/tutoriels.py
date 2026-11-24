"""Page Tutoriels : guide d'utilisation et explication de chaque algorithme."""

import streamlit as st

from mlapp import tutoriels

st.title("Tutoriels")
onglet_guide, onglet_algorithmes = st.tabs([":material/menu_book: Guide d'utilisation", ":material/psychology: Les algorithmes"])
with onglet_guide:
    st.markdown(tutoriels.GUIDE)
with onglet_algorithmes:
    nom = st.selectbox("Algorithme", list(tutoriels.ALGORITHMES))
    st.subheader(nom)
    st.markdown(tutoriels.ALGORITHMES[nom])
