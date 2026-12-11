"""Page Données : créer, importer ou extraire un jeu de données."""

import pandas as pd
import streamlit as st

from mlapp import donnees, etat, export, interface, theme
from mlapp import types_variables as tv

theme.entete("Données", "Chargez le jeu de données à analyser. Il remplacera le jeu courant.", "donnees", "Étape 1")
if etat.nombre_modeles():
    st.warning(f"Charger un nouveau jeu effacera les {etat.nombre_modeles()} modèle(s) entraîné(s) et leurs résultats, "
               "pour ne pas les confondre avec ceux du nouveau jeu. Exportez-les d'abord si vous voulez les garder.",
               icon=":material/warning:")
    st.page_link("vues/export.py", label="Aller à la page Export", icon=":material/download:")


def adopter(df, nom, cible=None, tache=None):
    efface = etat.nombre_modeles()
    etat.definir_dataset(df, nom, cible, tache)
    etat.annoncer(f"« {nom} » chargé : {len(df)} lignes, {df.shape[1]} colonnes."
                  + (f" Les résultats de l'ancien jeu ont été effacés ({efface} modèle(s))." if efface else ""))
    st.rerun()


onglet_exemples, onglet_import, onglet_plateformes, onglet_creation = st.tabs(
    [":material/dataset: Exemples", ":material/upload_file: Importer un fichier",
     ":material/cloud_download: Extraire d'une plateforme", ":material/edit: Créer"])

with onglet_exemples:
    nom = st.radio("Jeu d'exemple", list(donnees.EXEMPLES), captions=[e["description"] for e in donnees.EXEMPLES.values()])
    if st.button("Charger", type="primary", key="charger_exemple"):
        try:
            infos = donnees.EXEMPLES[nom]
            adopter(donnees.charger_exemple(nom), nom, infos["cible"], infos["tache"])
        except donnees.ErreurDonnees as erreur:
            st.error(str(erreur))

with onglet_import:
    fichier = st.file_uploader("Fichier de données", type=donnees.EXTENSIONS,
                               help="CSV, TSV ou TXT (séparateur détecté automatiquement), Excel (.xlsx, .xlsm, .xls), JSON.")
    est_excel = fichier is not None and fichier.name.rsplit(".", 1)[-1].lower() in donnees.EXCEL
    feuille, sep = 0, None
    if est_excel:
        feuilles = donnees.feuilles_excel(fichier.name, fichier.getvalue())
        if len(feuilles) > 1:
            feuille = st.selectbox("Feuille du classeur", feuilles, help="Le classeur contient plusieurs feuilles : "
                                   "choisissez celle qui contient le tableau de données.")
    else:
        separateur = st.selectbox("Séparateur (CSV / TXT)", ["Détection automatique", ",", ";", "Tabulation", "|"])
        sep = {"Détection automatique": None, "Tabulation": "\t"}.get(separateur, separateur)
    if fichier is not None:
        try:
            apercu = donnees.lire_fichier(fichier.name, fichier.getvalue(), sep, feuille)
            st.success(f"Fichier lu : {len(apercu)} lignes, {apercu.shape[1]} colonnes.")
            st.dataframe(apercu.head(8), width="stretch")
            if st.button("Utiliser ce fichier", type="primary"):
                adopter(apercu, fichier.name if not feuille else f"{fichier.name} — {feuille}")
        except donnees.ErreurDonnees as erreur:
            st.error(str(erreur))

with onglet_plateformes:
    source = st.radio("Plateforme", ["scikit-learn", "OpenML", "Adresse web (GitHub, UCI, data.gouv…)"], horizontal=True)
    try:
        if source == "scikit-learn":
            jeu = st.selectbox("Jeu de données", list(donnees.JEUX_SKLEARN))
            if st.button("Extraire", type="primary", key="extraire_sklearn"):
                adopter(donnees.charger_sklearn(jeu), f"{jeu} (scikit-learn)", "target")
        elif source == "OpenML":
            identifiant = st.text_input("Nom ou identifiant OpenML", placeholder="ex. credit-g, adult, 31",
                                        help="Catalogue : https://www.openml.org/search?type=data")
            if st.button("Extraire", type="primary", key="extraire_openml"):
                with st.spinner("Téléchargement depuis OpenML…"):
                    adopter(donnees.charger_openml(identifiant), f"{identifiant} (OpenML)")
        else:
            url = st.text_input("Adresse du fichier", placeholder="https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
            st.caption("Lien direct vers un fichier CSV, Excel ou JSON public. Les liens GitHub « blob » sont convertis automatiquement.")
            if st.button("Extraire", type="primary", key="extraire_url"):
                with st.spinner("Téléchargement…"):
                    adopter(donnees.charger_url(url), url.rstrip("/").rsplit("/", 1)[-1] or "Données web")
    except donnees.ErreurDonnees as erreur:
        st.error(str(erreur))

with onglet_creation:
    mode = st.radio("Mode de création", ["Générer des données synthétiques", "Saisir un tableau à la main"], horizontal=True)
    if mode == "Générer des données synthétiques":
        c1, c2, c3 = st.columns(3)
        forme = c1.selectbox("Type de problème", ["Classification", "Régression", "Groupes (clustering)", "Deux lunes (non linéaire)"])
        n_lignes = c2.number_input("Nombre de lignes", 20, 20000, 300, step=50)
        graine = c3.number_input("Graine aléatoire", 0, 9999, 42)
        lunes = forme == "Deux lunes (non linéaire)"
        n_variables = c1.number_input("Nombre de variables", 2, 30, 2 if lunes else 4, disabled=lunes)
        n_groupes = c2.number_input("Nombre de classes / groupes", 2, 8, 3, disabled=forme in ("Régression", "Deux lunes (non linéaire)"))
        bruit = c3.slider("Bruit", 0.0, 1.0, 0.1, 0.05)
        if st.button("Générer", type="primary"):
            try:
                df = donnees.generer_synthetique(forme, int(n_lignes), int(n_variables), int(n_groupes), bruit, int(graine))
                tache = {"Régression": "Régression", "Groupes (clustering)": "Clustering"}.get(forme, "Classification")
                adopter(df, f"Synthétique — {forme}", "cible", tache)
            except Exception as erreur:
                st.error(f"Génération impossible : {donnees.texte_erreur(erreur, 'vérifiez les réglages choisis.')}")
    else:
        noms = st.text_input("Noms des colonnes, séparés par des virgules", "surface, pieces, prix")
        colonnes = [c.strip() for c in noms.split(",") if c.strip()]
        if len(set(colonnes)) != len(colonnes) or not colonnes:
            st.error("Indiquez des noms de colonnes non vides et tous différents.")
        else:
            st.caption("Saisissez vos lignes ci-dessous ; ajoutez-en avec le « + » en bas du tableau, ou collez depuis un tableur.")
            saisie = st.data_editor(pd.DataFrame({c: pd.Series(dtype="object") for c in colonnes}),
                                    num_rows="dynamic", width="stretch", key="saisie_" + "_".join(colonnes))
            if st.button("Utiliser ce tableau", type="primary"):
                try:  # valider() change en nombres les colonnes qui n'en contiennent que (« 1,5 » compris)
                    adopter(donnees.valider(saisie.dropna(how="all").reset_index(drop=True)), "Saisie manuelle")
                except donnees.ErreurDonnees as erreur:
                    st.error(str(erreur))

df = st.session_state.df
if df is not None:
    st.divider()
    st.subheader(f"Jeu courant : {st.session_state.nom_dataset}")
    a, b, c, d = st.columns(4)
    a.metric("Lignes", f"{len(df):,}".replace(",", " "))
    b.metric("Colonnes", df.shape[1])
    c.metric("Valeurs manquantes", int(df.isna().sum().sum()))
    d.metric("Lignes en double", int(df.duplicated().sum()))

    st.subheader("Vos variables")
    st.caption("Vérifiez le type de chaque variable : il décide de ce que l'application vous proposera ensuite. " + tv.AIDE)
    alerte = st.session_state.pop("_alerte_types", None)
    if alerte:
        st.warning(alerte, icon=":material/warning:")
    types = st.session_state.types
    tableau = pd.DataFrame({
        "Nom": df.columns,
        "Type": [tv.LIBELLES[types.get(c) or tv.detecter_type(df[c])] for c in df.columns],
        "Valeurs manquantes": df.isna().sum().values,
        "Exemple de valeurs": [", ".join(str(v) for v in df[c].dropna().unique()[:4]) for c in df.columns],
    })
    edite = st.data_editor(
        tableau, hide_index=True, width="stretch", key=etat.cle("types"),
        disabled=["Nom", "Valeurs manquantes", "Exemple de valeurs"],
        column_config={"Type": st.column_config.SelectboxColumn("Type", options=list(tv.LIBELLES.values()), required=True,
                                                                help="Cliquez pour changer le type de la variable.")})
    par_libelle = {libelle: code for code, libelle in tv.LIBELLES.items()}
    choisis = {nom: par_libelle[libelle] for nom, libelle in zip(edite["Nom"], edite["Type"])}
    a_convertir = [c for c, t in choisis.items() if t == tv.NOMBRE and types.get(c) != tv.NOMBRE and not tv.est_numerique(df[c])]
    st.session_state.types = {**types, **choisis}
    if a_convertir:
        converti, perdues = df.copy(), 0
        for c in a_convertir:
            avant = int(converti[c].isna().sum())
            converti[c] = converti[c].astype(int) if converti[c].dtype == bool else donnees.en_nombres(converti[c])
            perdues += int(converti[c].isna().sum()) - avant
        etat.appliquer(converti, f"Conversion en nombre : {', '.join(a_convertir)}")
        if perdues:
            st.session_state["_alerte_types"] = (f"{perdues} valeur(s) de {', '.join(a_convertir)} ne sont pas des nombres : "
                                                 "elles sont devenues manquantes.")
        else:
            etat.annoncer(f"{', '.join(a_convertir)} converti(e) en nombre.")
        st.rerun()

    st.subheader("Aperçu")
    st.dataframe(df.head(100), width="stretch", height=280)
    st.caption("Aperçu des 100 premières lignes.")
    with st.expander("Description des colonnes"):
        st.dataframe(donnees.resume_colonnes(df), hide_index=True, width="stretch")
    st.download_button("Télécharger en CSV", export.en_csv(df), f"{export.nom_fichier(st.session_state.nom_dataset)}.csv", "text/csv",
                       icon=":material/download:")
    interface.etape_suivante("vues/exploration.py", "2. Exploration")
