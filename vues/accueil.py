"""Page d'accueil : présentation et accès rapide."""

import streamlit as st

from mlapp import donnees, etat
from mlapp.modeles import CATALOGUE

st.title("Atelier ML")
st.write("Analysez un jeu de données de bout en bout : chargement, exploration, nettoyage, "
         "entraînement de modèles de Machine Learning, évaluation et export des résultats.")

etapes = [
    ("vues/donnees.py", ":material/database:", "1. Données", "Créer, importer ou extraire un jeu de données."),
    ("vues/exploration.py", ":material/bar_chart:", "2. Exploration", "Statistiques et graphiques interactifs."),
    ("vues/preparation.py", ":material/cleaning_services:", "3. Préparation", "Corriger les données en un clic."),
    ("vues/modele.py", ":material/model_training:", "4. Modèle", "Prédire une variable ou trouver des groupes."),
    ("vues/comparaison.py", ":material/leaderboard:", "5. Meilleur modèle", "Essayer toutes les méthodes et garder la meilleure."),
    ("vues/export.py", ":material/download:", "6. Export", "Télécharger résultats, figures et modèles."),
]
colonnes = st.columns(3)
for i, (page, icone, titre, texte) in enumerate(etapes):
    with colonnes[i % 3].container(border=True):
        st.page_link(page, label=f"**{titre}**", icon=icone)
        st.caption(texte)

st.subheader("Démarrage rapide")
gauche, droite = st.columns([2, 1])
exemple = gauche.selectbox("Jeu d'exemple", list(donnees.EXEMPLES), label_visibility="collapsed")
if droite.button("Charger ce jeu d'exemple", type="primary", width="stretch"):
    infos = donnees.EXEMPLES[exemple]
    etat.definir_dataset(donnees.charger_exemple(exemple), exemple, infos["cible"], infos["tache"])
    etat.annoncer(f"« {exemple} » chargé.")
    st.switch_page("vues/exploration.py")
gauche.caption(donnees.EXEMPLES[exemple]["description"])

st.subheader("Algorithmes disponibles")
st.dataframe(
    [{"Algorithme": a.nom, "Tâches": ", ".join(a.taches), "Implémentation": " + ".join(a.implementations), "En bref": a.resume}
     for a in CATALOGUE.values()],
    hide_index=True, width="stretch",
)
st.caption("« Manuelle (NumPy) » : algorithme codé par l'équipe, sans bibliothèque de Machine Learning. "
           "Son équivalent scikit-learn reste disponible pour vérifier que les résultats concordent.")
