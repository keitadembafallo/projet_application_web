"""Page d'accueil : présentation et accès rapide."""

import streamlit as st

from mlapp import donnees, etat
from mlapp.modeles import CATALOGUE

st.title("Atelier ML")
st.write("Analysez un jeu de données de bout en bout, sans connaissance technique : suivez les 5 étapes. "
         "Chaque page propose des réglages par défaut ; les choix plus fins sont dans « Options avancées ».")

etapes = [
    ("vues/donnees.py", ":material/database:", "1. Données", "chargez un jeu de données et vérifiez le type de chaque variable."),
    ("vues/exploration.py", ":material/bar_chart:", "2. Exploration", "choisissez une ou deux variables : le bon graphique s'affiche, avec une phrase pour le lire."),
    ("vues/preparation.py", ":material/cleaning_services:", "3. Préparation", "l'application repère les problèmes des données et propose les corrections ; vous validez."),
    ("vues/modele.py", ":material/model_training:", "4. Modèle", "prédisez une variable ou trouvez des groupes ; « Trouver le meilleur modèle » essaie toutes les méthodes."),
    ("vues/comparer.py", ":material/leaderboard:", "Comparer les modèles", "vos modèles entraînés côte à côte, du meilleur au moins bon."),
    ("vues/export.py",":material/download:", "5. Export", "téléchargez les données préparées, les résultats, les graphiques et les modèles."),
]
with st.container(border=True):
    for page, icone, titre, texte in etapes:
        st.page_link(page, label=f"**{titre}** : {texte}", icon=icone)

st.subheader("Démarrage rapide")
gauche, droite = st.columns([2, 1])
exemple = gauche.selectbox("Jeu d'exemple", list(donnees.EXEMPLES), label_visibility="collapsed")
if droite.button("Charger ce jeu d'exemple", type="primary", width="stretch"):
    infos, efface = donnees.EXEMPLES[exemple], etat.nombre_modeles()
    etat.definir_dataset(donnees.charger_exemple(exemple), exemple, infos["cible"], infos["tache"])
    etat.annoncer(f"« {exemple} » chargé." + (f" Les résultats de l'ancien jeu ont été effacés ({efface} modèle(s))."
                                               if efface else ""))
    st.switch_page("vues/donnees.py")  # étape 1 : vérifier le type de chaque variable
gauche.caption(donnees.EXEMPLES[exemple]["description"])
if etat.nombre_modeles():
    gauche.caption(f":orange[Charger un jeu effacera les {etat.nombre_modeles()} modèle(s) déjà entraîné(s).]")

st.subheader("Algorithmes disponibles")
st.dataframe(
    [{"Algorithme": a.nom, "Tâches": ", ".join(a.taches), "En bref": a.resume}
     for a in CATALOGUE.values()],
    hide_index=True, width="stretch",
)
st.caption("Tous les algorithmes viennent de scikit-learn, la bibliothèque de référence du Machine Learning en Python.")
