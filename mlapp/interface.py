"""Composants d'interface partagés entre plusieurs pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from . import etat, evaluation, graphiques, interpretation
from . import types_variables as tv
from .modeles import CLASSIFICATION, CLUSTERING, REGRESSION, Algorithme, modele_final, predire, tache_pour_type, trouver_meilleur

SENS_INVERSE = {"MAE", "MSE", "RMSE", "Inertie", "Davies-Bouldin"}  # plus petit = meilleur


def saisir_parametres(algo: Algorithme, implementation: str, prefixe: str) -> dict:
    """Affiche un champ par hyperparamètre et renvoie les valeurs choisies."""
    parametres = [p for p in algo.parametres if p.si_implementation in (None, implementation)]
    valeurs = {}
    colonnes = st.columns(3)
    for i, p in enumerate(parametres):
        zone, cle = colonnes[i % 3], f"{prefixe}_{algo.cle}_{implementation}_{p.cle}"
        # Taux et itérations ne servent qu'à la descente de gradient.
        inutile = p.cle in ("taux_apprentissage", "iterations") and valeurs.get("methode") == "equation_normale"
        if p.type == "entier":
            valeurs[p.cle] = zone.number_input(p.libelle, int(p.mini), int(p.maxi), int(p.defaut), 1, key=cle, help=p.aide or None, disabled=inutile)
        elif p.type == "reel":
            valeurs[p.cle] = zone.number_input(p.libelle, float(p.mini), float(p.maxi), float(p.defaut), format="%g", key=cle, help=p.aide or None, disabled=inutile)
        elif p.type == "choix":
            valeurs[p.cle] = zone.selectbox(p.libelle, p.choix, index=p.choix.index(p.defaut), key=cle, help=p.aide or None)
        else:
            valeurs[p.cle] = zone.text_input(p.libelle, str(p.defaut), key=cle, help=p.aide or None)
    return valeurs


def afficher_metriques(r: dict) -> None:
    """Métriques de test, avec l'écart au score d'entraînement pour repérer le sur-apprentissage."""
    metriques, train = r["metriques"], r.get("metriques_train", {})
    colonnes = st.columns(len(metriques))
    for zone, (nom, valeur) in zip(colonnes, metriques.items()):
        ecart = None
        if nom in train and nom not in ("MSE",):
            ecart = f"{valeur - train[nom]:+.3f} vs entraînement"
        zone.metric(nom, f"{valeur:.4g}" if abs(valeur) >= 1000 else f"{valeur:.3f}" if isinstance(valeur, float) else valeur,
                    ecart, delta_color="inverse" if nom in SENS_INVERSE else "normal")


def afficher_interpretation(r: dict) -> None:
    """Encadré coloré selon la qualité du modèle, avec les phrases d'explication, puis les alertes."""
    avis = interpretation.interpreter(r)
    encadre, icone = {"bon": (st.success, ":material/check_circle:"), "moyen": (st.warning, ":material/info:"),
                      "faible": (st.error, ":material/error:")}[avis["niveau"]]
    encadre("\n\n".join(avis["phrases"]), icon=icone)
    for alerte in avis["alertes"]:
        st.warning(alerte, icon=":material/warning:")


def afficher_resultat(nom: str, r: dict, prefixe: str = "res") -> None:
    """Fiche d'un modèle : explication, graphiques commentés, prédiction, puis détails techniques repliés."""
    st.caption(f"{r['algorithme']} · {r['implementation']} · {r['dataset']} · "
               f"{r['n_train']} lignes d'entraînement" + (f", {r['n_test']} de test" if r["n_test"] else "")
               + f" · entraîné en {r['duree']:.2f} s")
    afficher_interpretation(r)
    figures = graphiques.figures_resultat(r)
    figure_cv = figures.pop("Validation croisée", None)
    titres = list(figures) + (["Prédire"] if r["tache"] != CLUSTERING else [])
    onglets = st.tabs(titres)
    for onglet, (titre, fig) in zip(onglets, figures.items()):
        with onglet:
            st.plotly_chart(fig, width="stretch", key=f"{prefixe}_{nom}_{titre}")
            st.caption(f"**Comment lire ce graphique** : {interpretation.LECTURE.get(titre, '')}")
            if titre == "Groupes":
                tailles = pd.Series(r["etiquettes"]).value_counts().sort_index().rename("Effectif").rename_axis("Groupe")
                st.dataframe(tailles, width="content")

    if r["tache"] != CLUSTERING:
        with onglets[-1]:
            st.write("Modifiez les valeurs de la ligne ci-dessous (initialisée aux médianes), puis lancez la prédiction.")
            depart = r["X_train"].median().to_frame().T.reset_index(drop=True)
            saisie = st.data_editor(depart, hide_index=True, width="stretch", key=f"{prefixe}_{nom}_saisie")
            if st.button("Prédire", key=f"{prefixe}_{nom}_predire", type="primary"):
                if saisie.isna().any().any():
                    st.error("Renseignez toutes les variables.")
                else:
                    prediction = predire(r, saisie)[0]
                    if r["tache"] == REGRESSION:
                        st.success(f"**{r['cible']}** prédit : **{prediction:.4g}**")
                    else:
                        st.success(f"Classe prédite pour **{r['cible']}** : **{prediction}**")
                        if hasattr(r["modele"], "predict_proba"):
                            proba = r["modele"].predict_proba(saisie[r["variables"]].astype(float))[0]
                            st.dataframe(pd.DataFrame({"Classe": r["classes"], "Probabilité": proba.round(4)}), hide_index=True)

    with st.expander("Détails techniques"):
        st.write("**Scores sur le jeu de test** (entre parenthèses : l'écart avec le jeu d'entraînement)")
        afficher_metriques(r)
        if figure_cv is not None:
            cv = r["cv"]
            st.write("**Validation croisée** : " + " · ".join(f"{k} : {cv['moyennes'][k]:.3f} ± {cv['ecarts'][k]:.3f}"
                                                                for k in cv["moyennes"]))
            st.plotly_chart(figure_cv, width="stretch", key=f"{prefixe}_{nom}_cv")
            st.caption(f"**Comment lire ce graphique** : {interpretation.LECTURE['Validation croisée']}")
            st.dataframe(cv["details"].round(4), width="stretch")
        if r["tache"] == CLASSIFICATION:
            st.write("**Scores par classe**")
            st.dataframe(evaluation.rapport_classification(r).round(3), width="stretch")
        gauche, droite = st.columns(2)
        gauche.write("**Réglages (hyperparamètres)**")
        gauche.dataframe(pd.DataFrame({"Valeur": {k: str(v) for k, v in r["params"].items()}}), width="stretch")
        gauche.write(f"Standardisation des variables : **{'oui' if r['standardiser'] else 'non'}**")
        droite.write(f"**Variables utilisées ({len(r['variables'])})**")
        droite.write(", ".join(r["variables"]))
        if r["cible"]:
            droite.write(f"**Variable à prédire** : {r['cible']}" + (f" — classes : {', '.join(r['classes'])}" if r.get("classes") else ""))
        modele = modele_final(r)
        if r["algo_cle"] == "arbre_decision":
            from sklearn.tree import export_text
            st.write(f"**Règles de l'arbre** (profondeur {modele.get_depth()}, {modele.get_n_leaves()} feuilles ; 4 premiers niveaux)")
            st.code(export_text(modele, feature_names=r["variables"], max_depth=3), language=None)
        if hasattr(modele, "intercept_") and hasattr(modele, "noms_termes"):
            st.write(f"**Équation** : ordonnée à l'origine = {modele.intercept_:.4g}")
            st.dataframe(pd.DataFrame({"Terme": modele.noms_termes(r["variables"]), "Coefficient": modele.coef_}), hide_index=True)


def lancer_recherche(df, tache: str, variables: list, cible: str) -> None:
    """Entraîne tous les algorithmes adaptés et garde le classement dans la session (page « Trouver le meilleur modèle »)."""
    s = st.session_state
    barre = st.progress(0.0)
    try:
        classement, erreurs = trouver_meilleur(df, tache, variables, cible, s.nom_dataset,
                                               lambda i, n, nom: barre.progress(i / n, f"{nom}…"))
    except ValueError as erreur:
        barre.empty()
        st.error(f"Recherche impossible : {erreur}")
        return
    barre.empty()
    s.recherche = {"classement": classement, "erreurs": erreurs, "tache": tache, "cible": cible, "garde": None}


def afficher_recherche() -> None:
    """Gagnant de la dernière recherche, expliqué, avec « Garder ce modèle » ; classement complet dans « Détails »."""
    s = st.session_state
    recherche = s.get("recherche")
    if not recherche:
        return
    classement, tache = recherche["classement"], recherche["tache"]
    for erreur in recherche["erreurs"]:
        st.error(erreur)
    if not classement:
        st.error("Aucune méthode n'a pu être entraînée sur ces données.")
        return
    gagnant = classement[0]
    st.subheader(f"Meilleure méthode : {gagnant['algorithme']}")
    st.caption(f"{len(classement)} méthodes essayées avec leurs réglages par défaut pour prédire « {recherche['cible']} ».")
    if gagnant.get("cv"):
        st.write(f"Le classement repose sur la moyenne de {gagnant['cv']['plis']} essais : chaque méthode est entraînée puis "
                 "vérifiée plusieurs fois, sur des parts différentes des données (validation croisée).")
    else:
        st.write("Le classement repose sur le score obtenu sur le jeu de test : les 20 % de lignes mises de côté "
                 "pendant l'entraînement.")
    afficher_interpretation(gagnant)
    if recherche["garde"]:
        st.success(f"Modèle gardé sous le nom « {recherche['garde']} ». Il est affiché dans la page Modèle et ci-dessous.",
                   icon=":material/check:")
    elif st.button("Garder ce modèle", type="primary", icon=":material/bookmark_add:"):
        nom = nom_unique(f"{gagnant['algorithme']} · meilleur", s.resultats)
        s.resultats = {**s.resultats, nom: gagnant}
        s.dernier_modele = nom
        recherche["garde"] = nom
        st.rerun()
    with st.expander("Détails"):
        tableau = evaluation.tableau_comparatif({f"{i}. {r['algorithme']}": r for i, r in enumerate(classement, 1)})
        metrique = evaluation.METRIQUE_PRINCIPALE[tache][0]
        metrique = f"{metrique} (CV)" if f"{metrique} (CV)" in tableau else metrique
        st.plotly_chart(graphiques.comparaison(tableau, metrique), width="stretch", key="recherche_comparaison")
        st.dataframe(tableau.drop(columns=["Tâche", "Jeu de données", "Cible"]).round(4), hide_index=True, width="stretch")


def nom_unique(base: str, existants) -> str:
    if base not in existants:
        return base
    n = 2
    while f"{base} ({n})" in existants:
        n += 1
    return f"{base} ({n})"


def _type(df, colonne) -> str:
    return st.session_state.types.get(colonne) or tv.detecter_type(df[colonne])


def colonnes_utilisables(df) -> list[str]:
    """Colonnes numériques (ou oui/non) qui peuvent entrer dans un modèle ; les identifiants sont exclus."""
    return [c for c in df.columns if (tv.est_numerique(df[c]) or df[c].dtype == bool) and _type(df, c) != tv.IDENTIFIANT]


def signaler_texte(df, utilisables, exclure=None) -> None:
    """Message et lien vers Préparation s'il reste des colonnes texte, inutilisables telles quelles."""
    texte = [c for c in df.columns if c not in utilisables and c != exclure and _type(df, c) != tv.IDENTIFIANT]
    if texte:
        st.info(f"Ces colonnes contiennent du texte et ne peuvent pas être utilisées telles quelles : {', '.join(texte)}. "
                "La page Préparation peut les transformer en nombres.", icon=":material/info:")
        st.page_link("vues/preparation.py", label="Aller à la page Préparation", icon=":material/cleaning_services:")


def choisir_cible_et_variables(df, prefixe: str):
    """Variable à prédire (partagée entre les pages), tâche déduite de son type, variables utilisées.

    Arrête la page avec un message clair si la variable à prédire ne convient pas.
    """
    s = st.session_state
    candidates = [c for c in df.columns if _type(df, c) != tv.IDENTIFIANT]
    if not candidates:
        st.error("Aucune colonne ne peut être prédite : toutes sont des identifiants.")
        st.stop()
    cible = st.selectbox("Variable à prédire", candidates, index=candidates.index(s.cible) if s.cible in candidates else len(candidates) - 1,
                         key=etat.cle(f"{prefixe}_cible"))
    s.cible = cible
    tache = tache_pour_type(_type(df, cible))
    if tache == CLASSIFICATION:
        st.write("Vous prédisez une catégorie : c'est une **classification**.")
        n = df[cible].nunique()
        if n > 20:
            st.error(f"« {cible} » a {n} valeurs différentes : c'est trop pour une catégorie. S'il s'agit d'une quantité, "
                     "changez son type en « Nombre » dans la page Données.")
            st.page_link("vues/donnees.py", label="Aller à la page Données", icon=":material/database:")
            st.stop()
    else:
        st.write("Vous prédisez un nombre : c'est une **régression**.")
        if not tv.est_numerique(df[cible]):
            st.error(f"« {cible} » contient du texte : changez son type dans la page Données.")
            st.page_link("vues/donnees.py", label="Aller à la page Données", icon=":material/database:")
            st.stop()
    utilisables = [c for c in colonnes_utilisables(df) if c != cible]
    variables = st.multiselect("Variables utilisées pour prédire", utilisables, default=utilisables,
                               key=etat.cle(f"{prefixe}_variables_{cible}"))
    signaler_texte(df, utilisables, cible)
    return cible, tache, variables


def etape_suivante(page: str, titre: str) -> None:
    """Lien vers l'étape suivante du parcours, en bas d'une page d'étape."""
    st.divider()
    st.page_link(page, label=f"Étape suivante → {titre}", icon=":material/arrow_forward:")
