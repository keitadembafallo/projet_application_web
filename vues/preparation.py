"""Page Préparation : diagnostic automatique et préparation en un bouton ; choix détaillés dans les options avancées."""

import dataclasses

import streamlit as st

from mlapp import donnees, etat, export, interface, theme
from mlapp import pretraitement as pt
from mlapp import types_variables as tv

theme.entete("Préparation", "Les problèmes des données sont repérés automatiquement ; vous validez les corrections.", "preparation", "Étape 3")
df = etat.exiger_donnees()
s = st.session_state
st.write("L'application repère les problèmes de vos données et les corrige pour vous en un clic.")

options = [None] + [c for c in df.columns if s.types.get(c) != tv.IDENTIFIANT]  # comme dans la page Modèle
s.cible = st.selectbox("Variable à prédire (facultatif)", options, index=options.index(s.cible) if s.cible in options else 0,
                       format_func=lambda c: "Aucune" if c is None else c, key=etat.cle("cible_preparation"),
                       help="La colonne que vous voulez prédire. Elle n'est jamais retirée ni transformée ; elle sert à "
                            "repérer les colonnes qui la recopient.")

a, b, c, d = st.columns(4)
a.metric("Lignes", f"{len(df):,}".replace(",", " "))
b.metric("Colonnes", df.shape[1])
c.metric("Valeurs manquantes", int(df.isna().sum().sum()))
d.metric("Lignes en double", int(df.duplicated().sum()))

try:
    recommandations = pt.diagnostiquer(df, s.types, s.cible)
except Exception:  # filet de sécurité : pas de trace Python ; l'historique reste utilisable plus bas
    recommandations = None
    st.error("Le diagnostic automatique n'a pas pu analyser ces données. Vérifiez le type de chaque variable dans la "
             "page Données, ou annulez la dernière opération ci-dessous.")


def appliquer(choisies, notes):
    """Applique les corrections choisies et garde de quoi afficher le compte rendu après le rechargement."""
    try:
        nouveau, messages = pt.appliquer_recommandations(df, s.types, choisies)
    except Exception as erreur:
        generique = "une correction n'a pas pu être appliquée à ces données."
        st.error(f"Corrections impossibles : {donnees.texte_erreur(erreur, generique)}")
        return
    if messages:
        etat.appliquer(nouveau, f"Préparation ({len(messages)} correction(s)) : " + " ; ".join(messages))
        s["compte_rendu"] = {"version": s.version, "messages": messages, "notes": notes}
        etat.annoncer(f"{len(messages)} correction(s) appliquée(s).")
    st.rerun()


# Compte rendu de la dernière préparation, tant que les données n'ont pas changé depuis.
compte_rendu = s.get("compte_rendu")
if compte_rendu and compte_rendu["version"] == s.version:
    with st.container(border=True):
        st.success("**Vos données ont été préparées :**\n\n" + "\n".join(f"- {m}" for m in compte_rendu["messages"]),
                   icon=":material/check_circle:")
        for note in compte_rendu["notes"]:
            st.info(note, icon=":material/info:")
        if st.button("Annuler la dernière opération", icon=":material/undo:", key="annuler_preparation"):
            etat.annuler()
            etat.annoncer("Dernière opération annulée.")
            st.rerun()
else:
    compte_rendu = None

# Vue simple : un résumé et un seul bouton, qui applique les corrections recommandées.
if recommandations is None:
    recommandations = []
elif not recommandations:
    st.success("Vos données sont prêtes : passez à l'étape suivante, en bas de la page.", icon=":material/check_circle:")
else:
    if not pt.indispensables(recommandations):
        st.success("Vos données sont prêtes. Quelques améliorations sont encore conseillées.", icon=":material/check_circle:")
    resume = pt.resume(df, recommandations)
    if resume:
        st.write(f"**Ce que l'application va faire** : {resume}")
    for note in pt.non_appliquees(recommandations):
        st.caption(note)
    par_defaut = [r for r in recommandations if r.cochee_par_defaut]
    if par_defaut and st.button("Préparer mes données", type="primary", icon=":material/auto_fix_high:"):
        appliquer(par_defaut, pt.non_appliquees(recommandations, apres=True))

# Options avancées : choisir les corrections une à une, changer de méthode, retirer d'autres colonnes.
with st.expander("Options avancées"):
    cochees, methodes = {}, {}
    if recommandations:
        st.write("Cochez les corrections à appliquer.")
    for groupe in pt.GROUPES:
        du_groupe = [(i, r) for i, r in enumerate(recommandations) if r.groupe == groupe]
        if du_groupe:
            st.write(f"**{groupe}**")
        for i, r in du_groupe:
            cochees[i] = st.checkbox(r.message, value=r.cochee_par_defaut, key=etat.cle(f"reco_{r.code}_{r.colonne}"))
    for i, r in enumerate(recommandations):
        if r.code == "manquantes":
            valides = pt.methodes_manquantes(s.types.get(r.colonne), tv.est_numerique(df[r.colonne]))
            conseillee = r.parametres["strategie"]
            methodes[i] = {"strategie": st.selectbox(f"Valeurs manquantes de « {r.colonne} »", valides,
                                                     index=valides.index(conseillee) if conseillee in valides else 0,
                                                     format_func=pt.METHODES_MANQUANTES.get,
                                                     key=etat.cle(f"methode_{r.code}_{r.colonne}"))}
        elif r.code == "extremes":
            methodes[i] = {"action": st.selectbox(f"Valeurs extrêmes de « {r.colonne} »", list(pt.METHODES_EXTREMES),
                                                  format_func=pt.METHODES_EXTREMES.get, key=etat.cle(f"methode_{r.code}_{r.colonne}"),
                                                  help="Une valeur est dite extrême quand elle est à plus de 3 écarts-types "
                                                       "de la moyenne (l'écart-type mesure la dispersion habituelle des valeurs).")}
    if any(r.code == "encodage" for r in recommandations):
        st.caption("Transformation des catégories : automatique. Une catégorie devient des colonnes 0/1 ; "
                   "une catégorie ordonnée devient des codes 0, 1, 2… dans l'ordre.")
    deja_retirees = {r.colonne for r in recommandations if r.action == "supprimer_colonnes"}
    autres = st.multiselect("Supprimer d'autres colonnes", [c for c in df.columns if c != s.cible and c not in deja_retirees],
                            key=etat.cle("autres_colonnes"))

    choisies = [pt.Recommandation("manuelle", c, "", "supprimer_colonnes", {"colonnes": [c]}) for c in autres]
    choisies += [dataclasses.replace(r, parametres={**r.parametres, **methodes.get(i, {})})
                 for i, r in enumerate(recommandations) if cochees.get(i)]
    if st.button("Appliquer ma sélection", icon=":material/playlist_add_check:", disabled=not choisies):
        laissees = [r for i, r in enumerate(recommandations) if not cochees.get(i)]
        appliquer(choisies, pt.non_appliquees(laissees, apres=True))

st.divider()
st.subheader("Historique")
historique = s.historique
if not historique:
    st.caption("Aucune transformation appliquée pour l'instant.")
for i, etape in enumerate(historique, 1):
    st.write(f"{i}. {etape}")
g, m, dr = st.columns(3)
# Juste après une préparation, le bouton d'annulation est déjà affiché dans le compte rendu, en haut.
if not compte_rendu and g.button("Annuler la dernière opération", icon=":material/undo:", disabled=not s.pile, width="stretch"):
    etat.annuler()
    etat.annoncer("Dernière opération annulée.")
    st.rerun()
if m.button("Revenir aux données d'origine", icon=":material/restart_alt:", disabled=not historique, width="stretch"):
    etat.reinitialiser()
    etat.annoncer("Données d'origine restaurées.")
    st.rerun()
dr.download_button("Télécharger les données préparées", export.en_csv(df),
                   f"{export.nom_fichier(s.nom_dataset)}_prepare.csv", "text/csv",
                   icon=":material/download:", width="stretch")

st.subheader("Aperçu des données actuelles")
st.dataframe(df.head(50), width="stretch", height=250)
interface.etape_suivante("vues/modele.py", "4. Modèle")
