"""Page Modèle : prédire une variable ou trouver des groupes, avec des réglages par défaut."""

import streamlit as st

from mlapp import etat, evaluation, graphiques, interface, modeles
from mlapp.modeles import CLUSTERING, MANUELLE

st.title("Modèle")
df = etat.exiger_donnees()
s = st.session_state

PREDIRE, GROUPES = "Prédire une variable", "Trouver des groupes"
objectif = st.segmented_control("Que voulez-vous faire ?", [PREDIRE, GROUPES],
                                default=GROUPES if s.tache_suggeree == CLUSTERING else PREDIRE, key=etat.cle("objectif")) or PREDIRE
st.caption({PREDIRE: "Apprendre à deviner une colonne à partir des autres, par exemple la survie d'un passager.",
            GROUPES: "Regrouper les lignes qui se ressemblent, sans variable à prédire (on parle de clustering)."}[objectif])

AIDE_STANDARDISER = ("Met toutes les variables à la même échelle (moyenne 0, écart-type 1) pour qu'aucune ne pèse plus "
                     "qu'une autre à cause de son unité. Calculé sur le seul jeu d'entraînement.")
AIDE_IMPLEMENTATION = "Manuelle : algorithme codé avec NumPy par l'équipe. scikit-learn : bibliothèque de référence."


def lancer(tache, algo, implementation, params, variables, cible, taille_test, graine, standardiser, plis, nom):
    try:
        with st.spinner(f"Entraînement de {algo.nom}…"):
            resultat = modeles.entrainer(df, tache, algo.cle, implementation, params, variables, cible, taille_test,
                                         int(graine), standardiser, plis, s.nom_dataset)
    except Exception as erreur:  # message lisible plutôt qu'une trace Python
        st.error(f"Entraînement impossible : {erreur}")
        return
    nom = interface.nom_unique(nom.strip() or algo.nom, s.resultats)
    s.resultats = {**s.resultats, nom: resultat}
    s.dernier_modele = nom
    etat.annoncer(f"Modèle « {nom} » entraîné.")
    st.rerun()


if objectif == PREDIRE:
    cible, tache, variables = interface.choisir_cible_et_variables(df, "modele")
    algos = modeles.algorithmes_adaptes(tache, len(variables), len(df))
    algo = st.radio("Méthode", algos, format_func=lambda a: a.nom, captions=[a.quand_utiliser for a in algos],
                    key=etat.cle("algo_" + "_".join(a.cle for a in algos)))
    if len(df) > modeles.SVM_LIGNES_MAX and tache in modeles.CATALOGUE["svm"].taches:
        st.caption("Le SVM n'est pas proposé : il est trop lent au-delà de 10 000 lignes.")

    with st.expander("Options avancées"):
        implementation = st.radio("Implémentation", algo.implementations, horizontal=True, key=f"impl_{algo.cle}",
                                  help=AIDE_IMPLEMENTATION)
        st.write("**Réglages de la méthode**")
        params = interface.saisir_parametres(algo, implementation, "hp")
        c1, c2, c3, c4 = st.columns(4)
        standardiser = c1.checkbox("Standardiser les variables", value=algo.standardiser, key=f"std_{algo.cle}", help=AIDE_STANDARDISER)
        taille_test = c2.slider("Part du jeu de test", 0.1, 0.5, 0.2, 0.05, format="%.2f",
                                help="Part des lignes mises de côté pour vérifier le modèle sur des données qu'il n'a jamais vues.")
        plis = c3.selectbox("Validation croisée", [0, 3, 5, 10], index=2, format_func=lambda k: "Aucune" if k == 0 else f"{k} plis",
                            help="Entraîne et teste le modèle plusieurs fois sur des parts différentes pour vérifier que "
                                 "le résultat est stable.")
        graine = c4.number_input("Graine aléatoire", 0, 9999, 42, help="Fixe le hasard pour obtenir les mêmes résultats à chaque essai.")
        court = "manuel" if implementation == MANUELLE else "sklearn"
        nom = st.text_input("Nom du modèle", f"{algo.nom} · {court}", key=f"nom_{algo.cle}_{implementation}")

    g, d = st.columns(2)
    if g.button("Entraîner", type="primary", icon=":material/play_arrow:", disabled=not variables, width="stretch"):
        lancer(tache, algo, implementation, params, variables, cible, taille_test, graine, standardiser, plis, nom)
    if d.button("Je ne sais pas quelle méthode choisir", icon=":material/help:", disabled=not variables, width="stretch",
                help="Essaie toutes les méthodes adaptées et garde la meilleure."):
        interface.lancer_recherche(df, tache, variables, cible)
        if s.recherche:
            st.switch_page("vues/comparaison.py")

else:
    utilisables = interface.colonnes_utilisables(df)
    variables = st.multiselect("Variables utilisées", utilisables, default=[c for c in utilisables if c != s.cible],
                               key=etat.cle("groupes_variables"))
    interface.signaler_texte(df, utilisables)
    k = st.number_input("Nombre de groupes", 2, 20, 3, key=etat.cle("groupes_k"))
    algo = modeles.CATALOGUE["kmeans"]

    with st.expander("Options avancées"):
        implementation = st.radio("Implémentation", algo.implementations, horizontal=True, key="impl_groupes", help=AIDE_IMPLEMENTATION)
        iterations = st.number_input("Itérations maximum", 10, 2000, 300,
                                     help="Nombre maximum de fois où les groupes sont recalculés avant de s'arrêter.")
        standardiser = st.checkbox("Standardiser les variables", value=True, key="std_groupes", help=AIDE_STANDARDISER)
        params = {"k": int(k), "iterations_max": int(iterations), "n_initialisations": 10}
        if st.button("Méthode du coude", disabled=not variables,
                     help="Calcule la qualité des groupes pour 2 à 10 groupes, pour vous aider à choisir leur nombre."):
            try:
                X = modeles.preparer_X(df, variables)
                if standardiser:
                    from sklearn.preprocessing import StandardScaler
                    X = StandardScaler().fit_transform(X)
                with st.spinner("Calcul pour 2 à 10 groupes…"):
                    fabrique = lambda n: modeles.creer_estimateur("kmeans", CLUSTERING, implementation, {**params, "k": n}, 42)
                    s["coude"] = evaluation.methode_coude(fabrique, X.to_numpy() if hasattr(X, "to_numpy") else X)
            except Exception as erreur:
                st.error(str(erreur))
        if s.get("coude") is not None:
            st.plotly_chart(graphiques.coude(s["coude"]), width="stretch")
            st.caption("Retenez le nombre de groupes où l'inertie (la dispersion à l'intérieur des groupes) cesse de baisser "
                       "nettement, le « coude », et où la silhouette (la netteté des groupes) est élevée.")

    if st.button("Trouver les groupes", type="primary", icon=":material/play_arrow:", disabled=not variables):
        court = "manuel" if implementation == MANUELLE else "sklearn"
        lancer(CLUSTERING, algo, implementation, params, variables, None, 0.2, 42, standardiser, 0, f"Groupes (k = {k}) · {court}")

if s.resultats:
    st.divider()
    st.subheader("Résultats")
    noms = list(s.resultats)
    choisi = st.selectbox("Modèle affiché", noms, index=noms.index(s.dernier_modele) if s.dernier_modele in noms else len(noms) - 1)
    interface.afficher_resultat(choisi, s.resultats[choisi])
interface.etape_suivante("vues/export.py", "5. Export")
