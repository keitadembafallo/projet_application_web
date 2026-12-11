"""Page d'accueil : présentation et accès rapide."""

import streamlit as st

from mlapp import donnees, etat, theme
from mlapp.modeles import CATALOGUE

etapes = [
    ("vues/donnees.py", "donnees", "1. Données", "Chargez un jeu de données et vérifiez le type de chaque variable."),
    ("vues/exploration.py", "exploration", "2. Exploration", "Choisissez une ou deux variables : le bon graphique s'affiche, avec une phrase pour le lire."),
    ("vues/preparation.py", "preparation", "3. Préparation", "L'application repère les problèmes des données et propose les corrections ; vous validez."),
    ("vues/modele.py", "modele", "4. Modèle", "Prédisez une variable ou trouvez des groupes ; « Trouver le meilleur modèle » essaie toutes les méthodes."),
    ("vues/comparer.py", "comparer", "Comparer les modèles", "Vos modèles entraînés côte à côte, du meilleur au moins bon."),
    ("vues/export.py", "export", "5. Export", "Téléchargez les données préparées, les résultats, les graphiques et les modèles."),
]

# Bandeau d'accueil ; ses pastilles sont de vrais liens vers les étapes (navigation sans perte des données).
ICONES_PAGES = {"donnees": ":material/database:", "exploration": ":material/bar_chart:",
                "preparation": ":material/tune:", "modele": ":material/model_training:",
                "export": ":material/download:"}
with st.container(key="hero"):
    st.html('<div class="ml-hero-titre">Atelier ML</div>'
            "<p>Analysez un jeu de données de bout en bout, sans connaissance technique : suivez les 5 étapes. "
            "Chaque page propose des réglages par défaut ; les choix plus fins sont dans « Options avancées ».</p>")
    with st.container(horizontal=True, gap="small", key="hero_liens"):
        for page, cle, titre, _ in etapes:
            if cle in ICONES_PAGES:
                st.page_link(page, label=titre.split(". ")[-1], icon=ICONES_PAGES[cle], width="content")

# Cartes d'étape : toute la carte est cliquable (le lien est étiré sur la carte, invisible),
# avec un liseré en haut à la couleur de l'étape.
st.html("<style>" + "".join(f"div.st-key-carte_{cle} {{ border-top: 4px solid {theme.COULEURS[cle]} !important; }}"
                            for _, cle, *_ in etapes) + "</style>")
for ligne in (etapes[:3], etapes[3:]):
    for zone, (page, cle, titre, texte) in zip(st.columns(3), ligne):
        with zone.container(border=True, key=f"carte_{cle}"):
            st.html(f'<div class="ml-carte-titre" style="--c:{theme.COULEURS[cle]}"><span class="ml-num">'
                    f'{theme.icone(cle, 20, theme.COULEURS[cle])}</span>{titre}</div><p class="ml-carte-texte">{texte}</p>')
            st.page_link(page, label=f"Ouvrir {titre}")

theme.section("Démarrage rapide")
with st.container(border=True):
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

theme.section("Algorithmes disponibles")
st.dataframe(
    [{"Algorithme": a.nom, "Tâches": ", ".join(a.taches), "En bref": a.resume}
     for a in CATALOGUE.values()],
    hide_index=True, width="stretch",
)
st.caption("Tous les algorithmes viennent de scikit-learn, la bibliothèque de référence du Machine Learning en Python.")
