"""Composants d'interface partagés entre plusieurs pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from . import evaluation, graphiques
from .modeles import CLASSIFICATION, CLUSTERING, REGRESSION, Algorithme, modele_final, predire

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
    if r["tache"] != CLUSTERING:
        principale = evaluation.METRIQUE_PRINCIPALE[r["tache"]][0]
        if train.get(principale, 0) - metriques[principale] > 0.15:
            st.warning(f"Sur-apprentissage probable : {principale} de {train[principale]:.3f} en entraînement contre "
                       f"{metriques[principale]:.3f} en test. Simplifiez le modèle ou régularisez-le.", icon=":material/warning:")


def afficher_resultat(nom: str, r: dict, prefixe: str = "res") -> None:
    """Fiche complète d'un modèle entraîné : métriques, graphiques, détails, prédiction."""
    st.caption(f"{r['algorithme']} · {r['implementation']} · {r['dataset']} · "
               f"{r['n_train']} lignes d'entraînement" + (f", {r['n_test']} de test" if r["n_test"] else "")
               + f" · entraîné en {r['duree']:.2f} s")
    afficher_metriques(r)
    figures = graphiques.figures_resultat(r)
    titres = list(figures) + ["Détails"] + (["Prédire"] if r["tache"] != CLUSTERING else [])
    onglets = st.tabs(titres)
    for onglet, (titre, fig) in zip(onglets, figures.items()):
        with onglet:
            st.plotly_chart(fig, width="stretch", key=f"{prefixe}_{nom}_{titre}")
            if titre == "Validation croisée":
                cv = r["cv"]
                st.write(" · ".join(f"**{k}** : {cv['moyennes'][k]:.3f} ± {cv['ecarts'][k]:.3f}" for k in cv["moyennes"]))
                st.dataframe(cv["details"].round(4), width="stretch")
            if titre == "Matrice de confusion":
                st.dataframe(evaluation.rapport_classification(r).round(3), width="stretch")
            if titre == "Groupes":
                tailles = pd.Series(r["etiquettes"]).value_counts().sort_index().rename("Effectif").rename_axis("Groupe")
                st.dataframe(tailles, width="content")

    with onglets[len(figures)]:
        gauche, droite = st.columns(2)
        gauche.write("**Hyperparamètres**")
        gauche.dataframe(pd.DataFrame({"Valeur": {k: str(v) for k, v in r["params"].items()}}), width="stretch")
        gauche.write(f"Standardisation des variables : **{'oui' if r['standardiser'] else 'non'}**")
        droite.write(f"**Variables explicatives ({len(r['variables'])})**")
        droite.write(", ".join(r["variables"]))
        if r["cible"]:
            droite.write(f"**Cible** : {r['cible']}" + (f" — classes : {', '.join(r['classes'])}" if r.get("classes") else ""))
        modele = modele_final(r)
        if r["algo_cle"] == "arbre_decision":
            from sklearn.tree import export_text
            st.write(f"**Règles de l'arbre** (profondeur {modele.get_depth()}, {modele.get_n_leaves()} feuilles ; 4 premiers niveaux)")
            st.code(export_text(modele, feature_names=r["variables"], max_depth=3), language=None)
        if hasattr(modele, "intercept_") and hasattr(modele, "noms_termes"):
            st.write(f"**Équation** : ordonnée à l'origine = {modele.intercept_:.4g}")
            st.dataframe(pd.DataFrame({"Terme": modele.noms_termes(r["variables"]), "Coefficient": modele.coef_}), hide_index=True)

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


def nom_unique(base: str, existants) -> str:
    if base not in existants:
        return base
    n = 2
    while f"{base} ({n})" in existants:
        n += 1
    return f"{base} ({n})"
