"""Page Prétraitement : nettoyage et transformation des données."""

import streamlit as st

from mlapp import donnees, etat, export
from mlapp import pretraitement as pt

st.title("Prétraitement")
df = etat.exiger_donnees()
numeriques, categorielles = donnees.colonnes_numeriques(df), donnees.colonnes_categorielles(df)
avec_manquantes = [c for c in df.columns if df[c].isna().any()]


def executer(fonction, *arguments, **options):
    """Applique une transformation, l'inscrit dans l'historique et rafraîchit la page."""
    try:
        nouveau, message = fonction(df, *arguments, **options)
    except Exception as erreur:
        st.error(f"Opération impossible : {erreur}")
        return
    if nouveau.empty:
        st.error("Cette opération supprimerait toutes les lignes : elle n'a pas été appliquée.")
        return
    etat.appliquer(nouveau, message)
    etat.annoncer(message)
    st.rerun()


a, b, c, d, e = st.columns(5)
a.metric("Lignes", f"{len(df):,}".replace(",", " "))
b.metric("Colonnes", df.shape[1])
c.metric("Valeurs manquantes", int(df.isna().sum().sum()))
d.metric("Lignes en double", int(df.duplicated().sum()))
e.metric("Colonnes non numériques", len(categorielles))

onglets = st.tabs([":material/help: Valeurs manquantes", ":material/content_copy: Doublons", ":material/warning: Valeurs aberrantes",
                   ":material/tag: Encodage", ":material/straighten: Normalisation", ":material/view_column: Colonnes",
                   ":material/history: Historique"])

with onglets[0]:
    if not avec_manquantes:
        st.success("Aucune valeur manquante.")
    else:
        st.dataframe(donnees.resume_colonnes(df[avec_manquantes])[["Colonne", "Type", "Manquantes", "% manquantes"]],
                     hide_index=True, width="stretch")
        colonnes = st.multiselect("Colonnes à traiter", avec_manquantes, default=avec_manquantes, key=etat.cle("mq_colonnes"))
        strategies = {"mediane": "Remplacer par la médiane", "moyenne": "Remplacer par la moyenne",
                      "mode": "Remplacer par la valeur la plus fréquente", "constante": "Remplacer par une constante",
                      "supprimer_lignes": "Supprimer les lignes concernées"}
        strategie = st.radio("Stratégie", list(strategies), format_func=strategies.get, key=etat.cle("mq_strategie"))
        constante = st.text_input("Valeur de remplacement", "0") if strategie == "constante" else None
        st.caption("Médiane et moyenne s'appliquent aux colonnes numériques ; les colonnes de texte reçoivent alors la valeur la plus fréquente. "
                   "La médiane résiste mieux aux valeurs aberrantes que la moyenne.")
        if st.button("Appliquer", type="primary", key="mq_appliquer", disabled=not colonnes):
            executer(pt.traiter_manquantes, colonnes, strategie, constante)

with onglets[1]:
    n_doublons = int(df.duplicated().sum())
    if n_doublons == 0:
        st.success("Aucune ligne en double.")
    else:
        st.write(f"**{n_doublons}** ligne(s) strictement identique(s) à une ligne précédente.")
        st.dataframe(df[df.duplicated(keep=False)].sort_values(list(df.columns)).head(50), width="stretch")
        if st.button("Supprimer les doublons", type="primary"):
            executer(pt.supprimer_doublons)

with onglets[2]:
    if not numeriques:
        st.info("Aucune variable numérique.")
    else:
        g, dr = st.columns(2)
        methodes = {"iqr": "Écart interquartile (IQR)", "zscore": "Score Z (écart à la moyenne)"}
        methode = g.radio("Méthode de détection", list(methodes), format_func=methodes.get, key=etat.cle("ab_methode"))
        seuil = dr.number_input("Seuil", 0.5, 10.0, 1.5 if methode == "iqr" else 3.0, 0.5,
                                help="IQR : multiple de l'écart interquartile (1,5 = règle usuelle). Score Z : nombre d'écarts-types (3 = règle usuelle).")
        tableau = pt.compter_aberrantes(df, methode, seuil)
        st.dataframe(tableau.round(3), hide_index=True, width="stretch")
        concernees = tableau.loc[tableau["Valeurs aberrantes"] > 0, "Colonne"].tolist()
        colonnes = st.multiselect("Colonnes à traiter", numeriques, default=[c for c in concernees if c != st.session_state.cible_suggeree],
                                  key=etat.cle(f"ab_colonnes_{methode}_{seuil}"))
        actions = {"plafonner": "Plafonner aux bornes (aucune ligne perdue)", "supprimer": "Supprimer les lignes"}
        action = st.radio("Action", list(actions), format_func=actions.get, key=etat.cle("ab_action"))
        st.caption("Une valeur « aberrante » au sens statistique n'est pas toujours une erreur : vérifiez avant de supprimer.")
        if st.button("Appliquer", type="primary", key="ab_appliquer", disabled=not colonnes):
            executer(pt.traiter_aberrantes, colonnes, methode, seuil, action)

with onglets[3]:
    if not categorielles:
        st.success("Toutes les colonnes sont déjà numériques.")
    else:
        st.dataframe(donnees.resume_colonnes(df[categorielles])[["Colonne", "Type", "Valeurs distinctes", "Exemple"]],
                     hide_index=True, width="stretch")
        colonnes = st.multiselect("Colonnes à encoder", categorielles,
                                  default=[c for c in categorielles if c != st.session_state.cible_suggeree], key=etat.cle("enc_colonnes"))
        methodes = {"onehot": "One-hot : une colonne 0/1 par modalité", "etiquettes": "Étiquettes : un entier par modalité"}
        methode = st.radio("Méthode", list(methodes), format_func=methodes.get, key=etat.cle("enc_methode"),
                           captions=["À privilégier pour des catégories sans ordre.", "Compact ; introduit un ordre artificiel entre modalités."])
        nouvelles = sum(df[c].nunique() for c in colonnes) - len(colonnes) if methode == "onehot" else 0
        if nouvelles > 50:
            st.warning(f"L'encodage one-hot ajouterait {nouvelles} colonnes. Supprimez d'abord les colonnes à très nombreuses modalités.")
        st.caption("La variable cible d'une classification n'a pas besoin d'être encodée : l'application s'en charge.")
        if st.button("Encoder", type="primary", disabled=not colonnes):
            executer(pt.encoder, colonnes, methode)

with onglets[4]:
    if not numeriques:
        st.info("Aucune variable numérique.")
    else:
        colonnes = st.multiselect("Colonnes à normaliser", numeriques,
                                  default=[c for c in numeriques if c != st.session_state.cible_suggeree], key=etat.cle("norm_colonnes"))
        methodes = {"standard": "Standardisation : moyenne 0, écart-type 1", "minmax": "Min-max : valeurs entre 0 et 1",
                    "robuste": "Robuste : médiane et écart interquartile"}
        methode = st.radio("Méthode", list(methodes), format_func=methodes.get, key=etat.cle("norm_methode"))
        st.info("Pour entraîner un modèle, préférez l'option « Standardiser » de la page Modélisation : elle est ajustée sur le seul "
                "jeu d'entraînement. La normalisation ci-dessus transforme tout le tableau, ce qui est utile pour l'exploration ou l'export.",
                icon=":material/info:")
        if st.button("Normaliser", type="primary", disabled=not colonnes):
            executer(pt.normaliser, colonnes, methode)

with onglets[5]:
    st.subheader("Supprimer des colonnes")
    a_supprimer = st.multiselect("Colonnes à supprimer", list(df.columns), key=etat.cle("col_suppr"),
                                 help="Identifiants, colonnes redondantes ou trop incomplètes.")
    if st.button("Supprimer", type="primary", disabled=not a_supprimer or len(a_supprimer) == df.shape[1]):
        executer(pt.supprimer_colonnes, a_supprimer)
    st.subheader("Convertir le type d'une colonne")
    g, dr = st.columns(2)
    colonne = g.selectbox("Colonne", list(df.columns), key=etat.cle("col_conv"))
    types = {"nombre": "Nombre (les valeurs non convertibles deviennent manquantes)", "texte": "Texte (catégorie)"}
    type_cible = dr.selectbox("Nouveau type", list(types), format_func=types.get)
    if st.button("Convertir"):
        executer(pt.convertir_type, colonne, type_cible)

with onglets[6]:
    historique = st.session_state.historique
    if not historique:
        st.info("Aucune transformation appliquée pour l'instant.")
    else:
        for i, etape in enumerate(historique, 1):
            st.write(f"{i}. {etape}")
    g, m, dr = st.columns(3)
    if g.button("Annuler la dernière opération", icon=":material/undo:", disabled=not st.session_state.pile, width="stretch"):
        etat.annuler()
        etat.annoncer("Dernière opération annulée.")
        st.rerun()
    if m.button("Revenir aux données d'origine", icon=":material/restart_alt:", disabled=not historique, width="stretch"):
        etat.reinitialiser()
        etat.annoncer("Données d'origine restaurées.")
        st.rerun()
    dr.download_button("Télécharger les données préparées", export.en_csv(df),
                       f"{export.nom_fichier(st.session_state.nom_dataset)}_prepare.csv", "text/csv",
                       icon=":material/download:", width="stretch")

st.divider()
st.subheader("Aperçu des données actuelles")
st.dataframe(df.head(50), width="stretch", height=250)
