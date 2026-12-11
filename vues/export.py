"""Page Export : données, résultats, figures et modèles entraînés."""

import json

import streamlit as st

from mlapp import etat, evaluation, export, graphiques, theme

theme.entete("Export", "Téléchargez les données préparées, les résultats, les graphiques et les modèles.", "export", "Étape 5")
df = etat.exiger_donnees()
s = st.session_state
base = export.nom_fichier(s.nom_dataset)

st.subheader("Données préparées")
st.write(f"{len(df)} lignes × {df.shape[1]} colonnes, après {len(s.historique)} transformation(s).")
a, b = st.columns(2)
a.download_button("Données en CSV", export.en_csv(df), f"{base}_prepare.csv", "text/csv", icon=":material/download:", width="stretch")
b.download_button("Données en Excel", export.en_excel({"donnees": df}), f"{base}_prepare.xlsx", icon=":material/download:", width="stretch")

if not s.resultats:
    st.info("Entraînez au moins un modèle pour exporter des résultats, des figures et des modèles.")
    st.stop()

st.subheader("Résultats de tous les modèles")
tableau = evaluation.tableau_comparatif(s.resultats)
st.dataframe(tableau.round(4), hide_index=True, width="stretch")
a, b, c = st.columns(3)
a.download_button("Comparatif en CSV", export.en_csv(tableau), "comparaison_modeles.csv", "text/csv", icon=":material/download:", width="stretch")
b.download_button("Comparatif en Excel", export.en_excel({"comparaison": tableau}), "comparaison_modeles.xlsx", icon=":material/download:", width="stretch")
c.download_button("Rapport de session (Markdown)", export.rapport_markdown(s.resultats, s.nom_dataset, s.historique),
                  "rapport.md", "text/markdown", icon=":material/description:", width="stretch")

st.subheader("Un modèle en particulier")
nom = st.selectbox("Modèle", list(s.resultats))
r = s.resultats[nom]
fichier = export.nom_fichier(nom)
a, b, c = st.columns(3)
a.download_button("Modèle entraîné (.joblib)", export.modele_en_joblib(nom, r), f"{fichier}.joblib", icon=":material/save:", width="stretch")
b.download_button("Prédictions (CSV)", export.en_csv(export.predictions(r)), f"{fichier}_predictions.csv", "text/csv",
                  icon=":material/download:", width="stretch")
c.download_button("Fiche du modèle (JSON)", json.dumps(export.fiche(nom, r), ensure_ascii=False, indent=2), f"{fichier}.json",
                  "application/json", icon=":material/download:", width="stretch")
with st.expander("Réutiliser un modèle sauvegardé dans un script Python"):
    st.code(f'''import joblib
import pandas as pd

paquet = joblib.load("{fichier}.joblib")          # à lancer depuis le dossier du projet
nouvelles = pd.read_csv("nouvelles_donnees.csv")
predictions = paquet["modele"].predict(nouvelles[paquet["variables"]])
if paquet["encodeur"] is not None:               # classification : retrouver le nom des classes
    predictions = paquet["encodeur"].inverse_transform(predictions)
print(predictions)''', language="python")
    st.caption("Un fichier .joblib exécute du code Python à l'ouverture : n'ouvrez que des modèles dont vous connaissez l'origine.")

figures = graphiques.figures_resultat(r)
with st.spinner("Préparation de l'export en image…"):
    en_image = export.images_disponibles()
if en_image:
    st.write("**Figures** — images PNG sur fond blanc, en haute résolution, prêtes à insérer dans un rapport.")
else:
    st.write("**Figures** — fichiers HTML interactifs, lisibles dans tout navigateur, même sans Internet.")
    st.caption("L'export en image demande le paquet kaleido (pip install kaleido) et Google Chrome. En attendant, "
               "survolez un graphique et cliquez sur l'icône d'appareil photo pour l'enregistrer en PNG.")
colonnes = st.columns(4)
for i, (titre, fig) in enumerate(figures.items()):
    nom_figure = f"{fichier}_{export.nom_fichier(titre)}"
    if en_image:   # l'image n'est fabriquée qu'au clic
        contenu, nom_figure, type_mime = (lambda fig=fig: export.figure_en_png(fig)), f"{nom_figure}.png", "image/png"
    else:
        contenu, nom_figure, type_mime = export.figure_en_html(fig), f"{nom_figure}.html", "text/html"
    colonnes[i % 4].download_button(titre, contenu, nom_figure, type_mime, icon=":material/image:", width="stretch", key=f"fig_{titre}")

st.subheader("Tout exporter")
st.write("Une archive ZIP avec les données préparées, le comparatif, le rapport de session et, pour chaque modèle : "
         "le modèle entraîné, sa fiche, ses prédictions et ses figures.")
# L'archive ne vaut que pour ces données et ces modèles : elle est à refaire dès que l'un change.
cle_archive = (s.version, tuple((n, id(res)) for n, res in s.resultats.items()))
if st.button("Préparer l'archive complète", icon=":material/folder_zip:"):
    with st.spinner("Préparation de l'archive…"):
        toutes = {n: graphiques.figures_resultat(res) for n, res in s.resultats.items()}
        s["archive"] = {"cle": cle_archive,
                        "contenu": export.archive_complete(s.resultats, df, s.nom_dataset, s.historique, toutes)}
if s.get("archive") and s["archive"]["cle"] == cle_archive:
    st.download_button("Télécharger l'archive ZIP", s["archive"]["contenu"], f"{base}_export_complet.zip", "application/zip",
                       type="primary", icon=":material/download:")
