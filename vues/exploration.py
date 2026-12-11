"""Page Exploration : le graphique est choisi d'après le type des variables, avec une phrase de lecture."""

import streamlit as st

from mlapp import donnees, etat, evaluation, graphiques, interface, interpretation, theme
from mlapp import types_variables as tv

theme.entete("Exploration", "Choisissez une ou deux variables : le bon graphique s'affiche, avec une phrase pour le lire.", "exploration", "Étape 2")
df = etat.exiger_donnees()
s = st.session_state
types = s.types

choix = [c for c in df.columns if types.get(c) != tv.IDENTIFIANT]
cible = s.cible if s.cible in choix else None  # un identifiant n'est pas une variable à prédire (page Modèle)
colonnes = st.multiselect("Choisissez une ou deux variables", choix, default=[cible] if cible in choix else choix[:1],
                          max_selections=2, key=etat.cle("exploration_variables"),
                          help="Le graphique est choisi selon le type des variables (voir la page Données). "
                               "Les identifiants ne sont pas proposés.")
if colonnes:
    genre = graphiques.genre_exploration(df, colonnes, types)
    st.plotly_chart(graphiques.exploration(df, colonnes, types), width="stretch")
    st.info(interpretation.lire_exploration(df, colonnes, types), icon=":material/lightbulb:")
    st.caption(f"**Comment lire ce graphique.** {interpretation.LECTURE[genre]}")
else:
    st.info("Choisissez une variable pour voir sa distribution, ou deux pour voir leur lien.")

numeriques = donnees.colonnes_numeriques(df)
categories = [c for c in df.columns if types.get(c) in (tv.CATEGORIE, tv.CATEGORIE_ORDONNEE)]
# Colonnes utilisables pour colorer : peu de valeurs distinctes.
teintes = [c for c in df.columns if df[c].nunique() <= 12]
indice_teinte = teintes.index(cible) + 1 if cible in teintes else 0

with st.expander("Autres vues"):
    stats, liens, acp, manquantes, circulaire = st.tabs(
        ["Statistiques", "Liens entre variables", "Projection ACP", "Valeurs manquantes", "Diagramme circulaire"])

    with stats:
        st.dataframe(df.head(200), width="stretch", height=260)
        st.dataframe(donnees.resume_colonnes(df), hide_index=True, width="stretch")
        if numeriques:
            st.write("**Variables numériques**")
            tableau = df[numeriques].describe().T.rename(columns={"count": "Effectif", "mean": "Moyenne", "std": "Écart-type",
                                                                   "min": "Min", "50%": "Médiane", "max": "Max"})
            tableau["Asymétrie"] = df[numeriques].skew()
            st.dataframe(tableau.round(3), width="stretch")
            st.caption("L'écart-type mesure la dispersion autour de la moyenne. L'asymétrie est proche de 0 quand les "
                       "valeurs se répartissent de façon équilibrée autour de la moyenne.")

    with liens:
        if cible is not None:
            st.write(f"**Variables les plus liées à « {cible} »**")
            st.dataframe(evaluation.force_des_liens(df, types, cible), hide_index=True, width="stretch",
                         column_config={"Force du lien": st.column_config.NumberColumn(format="%.2f")})
            st.caption("La force du lien va de 0 (aucun lien) à 1 (lien parfait). Elle se calcule différemment selon "
                       "le type des variables, mais se lit toujours de la même façon.")
        else:
            st.info("Choisissez une variable à prédire (page Préparation ou Modèle) pour voir quelles variables y sont "
                    "le plus liées.")
        colonnes_matrice, exclues = evaluation.donnees_correlation(df, types, cible)
        st.write("**Matrice de corrélation**")
        if colonnes_matrice.shape[1] < 2:
            st.info("Il faut au moins deux variables numériques (ou à deux valeurs) pour la matrice de corrélation.")
        else:
            st.plotly_chart(graphiques.correlation(colonnes_matrice), width="stretch")
            st.caption("Chaque case va de −1 (l'une monte quand l'autre descend) à 1 (elles montent ensemble) ; "
                       "0 signifie aucun lien. Une catégorie à deux valeurs compte comme 0 ou 1 ; son nom indique la valeur "
                       "qui compte pour 1, par exemple « sex (male = 1) ». Une catégorie ordonnée compte comme 0, 1, 2… "
                       "dans l'ordre.")
        if exclues:
            st.caption(interpretation.hors_matrice(exclues, cible is not None))

    with acp:
        if len(numeriques) < 2:
            st.info("Il faut au moins deux variables numériques.")
        else:
            choisies = st.multiselect("Variables", numeriques, key="variables_acp",
                                      default=[c for c in numeriques if c != cible and types.get(c) != tv.IDENTIFIANT])
            couleur = st.selectbox("Colorer selon", [None] + teintes, index=indice_teinte, format_func=lambda v: v or "Aucune",
                                   key="couleur_acp")
            st.caption("L'ACP (analyse en composantes principales) résume toutes les variables en 2 axes qui gardent "
                       "le plus d'information possible : des points proches sont des lignes qui se ressemblent.")
            if len(choisies) >= 2:
                figure = graphiques.projection_acp(df, choisies, couleur)
                if figure is None:
                    st.info("Pas assez de lignes complètes pour ces variables : retirez celles qui ont beaucoup de "
                            "valeurs manquantes.")
                else:
                    st.plotly_chart(figure, width="stretch")

    with manquantes:
        total = int(df.isna().sum().sum())
        if total == 0:
            st.success("Aucune valeur manquante dans ce jeu de données.")
        else:
            st.write(f"**{total}** valeur(s) manquante(s), réparties sur **{int(df.isna().any(axis=1).sum())}** ligne(s).")
            st.plotly_chart(graphiques.manquantes(df), width="stretch")
            st.page_link("vues/preparation.py", label="Les traiter dans la page Préparation", icon=":material/cleaning_services:")

    with circulaire:
        if not categories:
            st.info("Aucune variable de type catégorie.")
        else:
            x = st.selectbox("Variable", categories, index=categories.index(cible) if cible in categories else 0,
                             key="variable_circulaire")
            st.plotly_chart(graphiques.camembert(df, x), width="stretch")
            st.caption("Chaque part montre la proportion d'une catégorie.")

st.caption("Pour enregistrer un graphique en image, survolez-le et cliquez sur l'icône d'appareil photo (PNG).")
interface.etape_suivante("vues/preparation.py", "3. Préparation")
