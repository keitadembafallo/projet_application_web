"""Page Comparaison : classement des modèles et comparaison automatique."""

import streamlit as st

from mlapp import donnees, etat, evaluation, graphiques, interface, modeles
from mlapp.modeles import CLASSIFICATION, CLUSTERING, REGRESSION

st.title("Comparaison des modèles")
df = etat.exiger_donnees()
s = st.session_state

with st.expander("Comparaison automatique : entraîner tous les algorithmes d'une tâche", expanded=not s.resultats or bool(s.get("_bilan_auto"))):
    numeriques = [c for c in df.columns if c in donnees.colonnes_numeriques(df) or df[c].dtype == bool]
    c1, c2, c3 = st.columns(3)
    taches = [CLASSIFICATION, REGRESSION]
    tache = c1.selectbox("Tâche", taches, index=taches.index(s.tache_suggeree) if s.tache_suggeree in taches else 0, key=etat.cle("auto_tache"))
    candidates = list(df.columns) if tache == CLASSIFICATION else donnees.colonnes_numeriques(df)
    cible = c2.selectbox("Variable cible", candidates, index=candidates.index(s.cible_suggeree) if s.cible_suggeree in candidates else len(candidates) - 1,
                         key=etat.cle(f"auto_cible_{tache}")) if candidates else None
    plis = c3.selectbox("Validation croisée", [0, 3, 5], index=0, format_func=lambda k: "Aucune (plus rapide)" if k == 0 else f"{k} plis")
    variables = st.multiselect("Variables explicatives", [c for c in numeriques if c != cible],
                               default=[c for c in numeriques if c != cible], key=etat.cle(f"auto_vars_{tache}_{cible}"))
    st.caption("Chaque algorithme est entraîné avec ses hyperparamètres par défaut, le même découpage entraînement/test (80/20, graine 42) "
               "et la standardisation recommandée. Les algorithmes codés à la main utilisent leur implémentation manuelle.")
    if len(df) > 5000:
        st.info("Jeu de données volumineux : SVM et KNN peuvent demander une à deux minutes.", icon=":material/schedule:")
    if st.button("Lancer la comparaison", type="primary", icon=":material/play_arrow:", disabled=cible is None):
        algos = [a for a in modeles.algorithmes_pour(tache) if not (a.cle == "reg_lin_simple" and len(variables) != 1)]
        barre, erreurs, nouveaux = st.progress(0.0), [], {}
        for i, algo in enumerate(algos):
            barre.progress(i / len(algos), f"{algo.nom}…")
            impl = algo.implementations[0]
            try:
                r = modeles.entrainer(df, tache, algo.cle, impl, modeles.parametres_par_defaut(algo, impl), variables, cible,
                                      0.2, 42, algo.standardiser, plis, s.nom_dataset)
                nouveaux[interface.nom_unique(f"Auto · {algo.nom}", {**s.resultats, **nouveaux})] = r
            except Exception as erreur:
                erreurs.append(f"{algo.nom} : {erreur}")
                if "Variables" in str(erreur) or "cible" in str(erreur) or "Sélectionnez" in str(erreur):
                    break  # problème de données : inutile d'essayer les autres algorithmes
        barre.empty()
        s.resultats = {**s.resultats, **nouveaux}
        s["_bilan_auto"] = (len(nouveaux), erreurs)
        st.rerun()
    if s.get("_bilan_auto"):
        n_nouveaux, erreurs = s.pop("_bilan_auto")
        for erreur in erreurs:
            st.error(erreur)
        if n_nouveaux:
            st.success(f"{n_nouveaux} modèle(s) entraîné(s).")

if not s.resultats:
    st.info("Aucun modèle entraîné. Utilisez la comparaison automatique ci-dessus ou la page Modélisation.")
    st.stop()

tableau = evaluation.tableau_comparatif(s.resultats)
taches_presentes = [t for t in (CLASSIFICATION, REGRESSION, CLUSTERING) if t in tableau["Tâche"].values]
tache_vue = st.segmented_control("Tâche", taches_presentes, default=taches_presentes[0], label_visibility="collapsed") or taches_presentes[0]
vue = tableau[tableau["Tâche"] == tache_vue].dropna(axis=1, how="all")
groupes = vue.groupby(["Jeu de données", "Cible"]).ngroups
if groupes > 1:
    st.warning("Ces modèles n'ont pas tous le même jeu de données ou la même cible : leurs scores ne sont pas directement comparables.")

metriques = [c for c in vue.columns if c in ("R²", "MAE", "RMSE", "MSE", "Exactitude", "F1", "Précision", "Rappel", "AUC",
                                             "Silhouette", "Inertie", "Davies-Bouldin", "Calinski-Harabasz") or c.endswith("(CV)")]
principale = evaluation.METRIQUE_PRINCIPALE[tache_vue][0]
metrique = st.selectbox("Métrique de classement", metriques, index=metriques.index(principale) if principale in metriques else 0)
plus_grand = metrique.replace(" (CV)", "") not in interface.SENS_INVERSE
vue = vue.sort_values(metrique, ascending=not plus_grand)

meilleur = vue.iloc[0]
st.success(f"Meilleur modèle selon {metrique} : **{meilleur['Modèle']}** ({meilleur[metrique]:.4g})", icon=":material/trophy:")
st.plotly_chart(graphiques.comparaison(vue, metrique, plus_grand), width="stretch")
st.dataframe(vue.drop(columns=["Tâche"]).round(4), hide_index=True, width="stretch")

st.subheader("Détail d'un modèle")
choisi = st.selectbox("Modèle", vue["Modèle"].tolist())
interface.afficher_resultat(choisi, s.resultats[choisi], prefixe="cmp")

st.divider()
g, d = st.columns([3, 1])
a_retirer = g.multiselect("Retirer des modèles", list(s.resultats), label_visibility="collapsed", placeholder="Modèles à retirer")
if d.button("Retirer", disabled=not a_retirer, width="stretch"):
    s.resultats = {k: v for k, v in s.resultats.items() if k not in a_retirer}
    st.rerun()
