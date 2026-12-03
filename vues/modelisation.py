"""Page Modélisation : configuration, entraînement et évaluation d'un modèle."""

import streamlit as st

from mlapp import donnees, etat, evaluation, graphiques, interface, modeles
from mlapp.modeles import CLASSIFICATION, CLUSTERING, REGRESSION

st.title("Modélisation")
df = etat.exiger_donnees()
s = st.session_state
numeriques = [c for c in df.columns if c in donnees.colonnes_numeriques(df) or df[c].dtype == bool]

# ----------------------------------------------------------------- 1. problème
st.subheader("1. Problème")
taches = [CLASSIFICATION, REGRESSION, CLUSTERING]
tache = st.segmented_control("Tâche", taches, default=s.tache_suggeree if s.tache_suggeree in taches else CLASSIFICATION,
                             key=etat.cle("tache"), label_visibility="collapsed") or CLASSIFICATION
st.caption({CLASSIFICATION: "Prédire une catégorie.", REGRESSION: "Prédire une valeur numérique.",
            CLUSTERING: "Trouver des groupes, sans variable cible."}[tache])

cible = None
if tache != CLUSTERING:
    candidates = list(df.columns) if tache == CLASSIFICATION else donnees.colonnes_numeriques(df)
    if not candidates:
        st.error("Aucune colonne numérique ne peut servir de cible pour une régression.")
        st.stop()
    cible = st.selectbox("Variable cible (à prédire)", candidates,
                         index=candidates.index(s.cible) if s.cible in candidates else len(candidates) - 1,
                         key=etat.cle(f"cible_{tache}"))
    if tache == CLASSIFICATION and df[cible].nunique() > 20:
        st.warning(f"« {cible} » contient {df[cible].nunique()} valeurs distinctes : s'agit-il plutôt d'une régression ?")
    s.cible = cible
disponibles = [c for c in numeriques if c != cible]
ignorees = [c for c in df.columns if c not in numeriques and c != cible]
defaut = [c for c in disponibles if not (tache == CLUSTERING and c == s.cible_suggeree)]
variables = st.multiselect("Variables explicatives", disponibles, default=defaut, key=etat.cle(f"variables_{tache}_{cible}"))
if ignorees:
    st.caption(f"Colonnes non numériques non proposées : {', '.join(ignorees)}. Transformez-les dans la page Préparation pour les utiliser.")

# -------------------------------------------------------------- 2. algorithme
st.subheader("2. Algorithme")
catalogue = modeles.algorithmes_pour(tache)
gauche, droite = st.columns([2, 1])
algo = gauche.selectbox("Algorithme", catalogue, format_func=lambda a: a.nom, key=f"algo_{tache}")
implementation = droite.radio("Implémentation", algo.implementations, horizontal=True, key=f"impl_{algo.cle}",
                              help="Manuelle : algorithme codé avec NumPy par l'équipe. scikit-learn : bibliothèque de référence.")
gauche.caption(algo.resume)
with st.expander("Hyperparamètres", expanded=True):
    params = interface.saisir_parametres(algo, implementation, "hp")

# -------------------------------------------------------------- 3. validation
st.subheader("3. Validation")
c1, c2, c3, c4 = st.columns(4)
standardiser = c1.checkbox("Standardiser les variables", value=algo.standardiser, key=f"std_{algo.cle}",
                           help="Centre et réduit les variables. Ajusté sur le jeu d'entraînement uniquement. "
                                "Recommandé pour KNN, SVM, K-means, régression logistique et réseaux de neurones.")
graine = c4.number_input("Graine aléatoire", 0, 9999, 42, help="Fixe le hasard pour obtenir des résultats reproductibles.")
taille_test, plis = 0.2, 0
if tache != CLUSTERING:
    taille_test = c2.slider("Part du jeu de test", 0.1, 0.5, 0.2, 0.05, format="%.2f")
    plis = c3.selectbox("Validation croisée", [0, 3, 5, 10], index=2, format_func=lambda k: "Aucune" if k == 0 else f"{k} plis")
elif implementation and c2.button("Méthode du coude", help="Calcule l'inertie et la silhouette pour k = 2 à 10."):
    try:
        X = modeles.preparer_X(df, variables)
        if standardiser:
            from sklearn.preprocessing import StandardScaler
            X = StandardScaler().fit_transform(X)
        with st.spinner("Calcul pour k = 2 à 10…"):
            fabrique = lambda k: modeles.creer_estimateur("kmeans", CLUSTERING, implementation, {**params, "k": k}, int(graine))
            s["coude"] = evaluation.methode_coude(fabrique, X.to_numpy() if hasattr(X, "to_numpy") else X)
    except Exception as erreur:
        st.error(str(erreur))
if tache == CLUSTERING and s.get("coude") is not None:
    st.plotly_chart(graphiques.coude(s["coude"]), width="stretch")
    st.caption("Retenez le k où l'inertie cesse de baisser nettement (le « coude ») et où la silhouette est élevée.")

court = "manuel" if implementation == modeles.MANUELLE else "sklearn"
nom_propose = f"{algo.nom} · {court}"
nom = st.text_input("Nom du modèle", nom_propose, key=f"nom_{algo.cle}_{implementation}")

if st.button("Entraîner le modèle", type="primary", icon=":material/play_arrow:"):
    try:
        with st.spinner(f"Entraînement de {algo.nom}…"):
            resultat = modeles.entrainer(df, tache, algo.cle, implementation, params, variables, cible, taille_test,
                                         int(graine), standardiser, plis, s.nom_dataset)
        nom = interface.nom_unique(nom.strip() or nom_propose, s.resultats)
        s.resultats = {**s.resultats, nom: resultat}
        s.dernier_modele = nom
        etat.annoncer(f"Modèle « {nom} » entraîné.")
        st.rerun()
    except Exception as erreur:  # message lisible plutôt qu'une trace Python
        st.error(f"Entraînement impossible : {erreur}")

# ---------------------------------------------------------------- 4. résultats
if s.resultats:
    st.divider()
    st.subheader("4. Résultats")
    noms = list(s.resultats)
    choisi = st.selectbox("Modèle affiché", noms, index=noms.index(s.dernier_modele) if s.dernier_modele in noms else len(noms) - 1)
    interface.afficher_resultat(choisi, s.resultats[choisi])
