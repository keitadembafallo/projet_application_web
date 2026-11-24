"""Page Exploration : statistiques descriptives et représentation graphique."""

import streamlit as st

from mlapp import donnees, etat, graphiques

st.title("Exploration")
df = etat.exiger_donnees()
numeriques, categorielles = donnees.colonnes_numeriques(df), donnees.colonnes_categorielles(df)
# Colonnes utilisables pour colorer : catégories et nombres à peu de valeurs distinctes.
teintes = [c for c in df.columns if df[c].nunique() <= 12]
cible = st.session_state.cible_suggeree
indice_teinte = teintes.index(cible) + 1 if cible in teintes else 0

onglet_resume, onglet_graphiques, onglet_correlation, onglet_manquantes = st.tabs(
    [":material/table: Aperçu et statistiques", ":material/bar_chart: Graphiques",
     ":material/grid_on: Corrélations", ":material/help: Valeurs manquantes"])

with onglet_resume:
    a, b, c, d = st.columns(4)
    a.metric("Lignes", f"{len(df):,}".replace(",", " "))
    b.metric("Variables numériques", len(numeriques))
    c.metric("Variables catégorielles", len(categorielles))
    d.metric("Valeurs manquantes", int(df.isna().sum().sum()))
    st.dataframe(df.head(200), width="stretch", height=260)
    st.subheader("Colonnes")
    st.dataframe(donnees.resume_colonnes(df), hide_index=True, width="stretch")
    if numeriques:
        st.subheader("Statistiques des variables numériques")
        stats = df[numeriques].describe().T.rename(columns={"count": "Effectif", "mean": "Moyenne", "std": "Écart-type",
                                                             "min": "Min", "50%": "Médiane", "max": "Max"})
        stats["Asymétrie"] = df[numeriques].skew()
        st.dataframe(stats.round(3), width="stretch")
    if categorielles:
        st.subheader("Statistiques des variables catégorielles")
        st.dataframe(df[categorielles].astype(str).describe().T.rename(
            columns={"count": "Effectif", "unique": "Modalités", "top": "Plus fréquente", "freq": "Fréquence"}), width="stretch")

with onglet_graphiques:
    types = ["Histogramme", "Boîte à moustaches", "Nuage de points", "Diagramme en barres", "Diagramme circulaire",
             "Matrice de nuages", "Projection ACP"]
    gauche, droite = st.columns([1, 3])
    with gauche:
        genre = st.selectbox("Type de graphique", types)
        fig = None
        if genre in ("Histogramme", "Boîte à moustaches", "Nuage de points", "Matrice de nuages", "Projection ACP") and not numeriques:
            st.warning("Ce graphique demande au moins une variable numérique.")
        elif genre == "Histogramme":
            x = st.selectbox("Variable", numeriques)
            couleur = st.selectbox("Colorer selon", [None] + teintes, index=indice_teinte, format_func=lambda v: v or "Aucune")
            classes = st.slider("Nombre de classes", 5, 100, 30)
            fig = graphiques.histogramme(df, x, couleur, classes)
        elif genre == "Boîte à moustaches":
            groupe = st.selectbox("Grouper selon", [None] + teintes, index=indice_teinte, format_func=lambda v: v or "Aucun")
            if groupe:
                fig = graphiques.boite(df, [st.selectbox("Variable", numeriques)], groupe)
            else:
                choisies = st.multiselect("Variables", numeriques, default=numeriques[:6])
                fig = graphiques.boite(df, choisies) if choisies else None
        elif genre == "Nuage de points":
            x = st.selectbox("Axe horizontal", numeriques)
            y = st.selectbox("Axe vertical", numeriques, index=min(1, len(numeriques) - 1))
            couleur = st.selectbox("Colorer selon", [None] + list(df.columns), index=(list(df.columns).index(cible) + 1) if cible in df.columns else 0,
                                   format_func=lambda v: v or "Aucune")
            fig = graphiques.nuage(df, x, y, couleur, st.checkbox("Droite de tendance"))
        elif genre in ("Diagramme en barres", "Diagramme circulaire"):
            candidates = teintes + [c for c in categorielles if c not in teintes]
            if not candidates:
                st.warning("Aucune variable catégorielle ou à peu de valeurs distinctes.")
            else:
                x = st.selectbox("Variable", candidates, index=candidates.index(cible) if cible in candidates else 0)
                if genre == "Diagramme en barres":
                    groupe = st.selectbox("Découper selon", [None] + [t for t in teintes if t != x], format_func=lambda v: v or "Aucun")
                    fig = graphiques.barres(df, x, groupe)
                else:
                    fig = graphiques.camembert(df, x)
        elif genre == "Matrice de nuages":
            choisies = st.multiselect("Variables (2 à 6)", numeriques, default=numeriques[:4], max_selections=6)
            couleur = st.selectbox("Colorer selon", [None] + teintes, index=indice_teinte, format_func=lambda v: v or "Aucune")
            fig = graphiques.matrice_nuages(df, choisies, couleur) if len(choisies) >= 2 else None
        elif genre == "Projection ACP":
            choisies = st.multiselect("Variables", numeriques, default=[c for c in numeriques if c != cible])
            couleur = st.selectbox("Colorer selon", [None] + teintes, index=indice_teinte, format_func=lambda v: v or "Aucune")
            st.caption("L'ACP résume les variables en 2 axes qui conservent le plus de variance possible.")
            fig = graphiques.projection_acp(df, choisies, couleur) if len(choisies) >= 2 else None
    with droite:
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
            st.caption("Survolez pour lire les valeurs ; l'appareil photo en haut à droite enregistre le graphique en PNG.")
        else:
            st.info("Sélectionnez les variables à représenter.")

with onglet_correlation:
    if len(numeriques) < 2:
        st.info("Il faut au moins deux variables numériques.")
    else:
        methode = st.radio("Coefficient", ["pearson", "spearman"], horizontal=True,
                           captions=["relation linéaire", "relation monotone (rangs)"])
        st.plotly_chart(graphiques.correlation(df, methode), width="stretch")
        if cible in numeriques:
            st.subheader(f"Corrélation avec la cible « {cible} »")
            st.dataframe(df[numeriques].corr(method=methode)[cible].drop(cible).sort_values(key=abs, ascending=False)
                         .rename("Corrélation").round(3), width="stretch")

with onglet_manquantes:
    total = int(df.isna().sum().sum())
    if total == 0:
        st.success("Aucune valeur manquante dans ce jeu de données.")
    else:
        st.write(f"**{total}** valeur(s) manquante(s), réparties sur **{int(df.isna().any(axis=1).sum())}** ligne(s).")
        st.plotly_chart(graphiques.manquantes(df), width="stretch")
        st.page_link("vues/pretraitement.py", label="Traiter les valeurs manquantes", icon=":material/cleaning_services:")
