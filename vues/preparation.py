"""Page Préparation : diagnostic automatique des données et corrections validées par l'utilisateur."""

import dataclasses

import streamlit as st

from mlapp import etat, export, interface
from mlapp import pretraitement as pt
from mlapp import types_variables as tv

st.title("Préparation")
df = etat.exiger_donnees()
s = st.session_state
st.write("L'application repère les problèmes de vos données et propose une correction pour chacun. "
         "Décochez ce que vous ne voulez pas, puis appliquez.")

options = [None] + list(df.columns)
s.cible = st.selectbox("Variable à prédire (facultatif)", options, index=options.index(s.cible) if s.cible in options else 0,
                       format_func=lambda c: "Aucune" if c is None else c, key=etat.cle("cible_preparation"),
                       help="La colonne que vous voulez prédire. Elle n'est jamais retirée ni transformée ; elle sert à "
                            "repérer les colonnes qui la recopient.")

a, b, c, d = st.columns(4)
a.metric("Lignes", f"{len(df):,}".replace(",", " "))
b.metric("Colonnes", df.shape[1])
c.metric("Valeurs manquantes", int(df.isna().sum().sum()))
d.metric("Lignes en double", int(df.duplicated().sum()))

recommandations = pt.diagnostiquer(df, s.types, s.cible)
cochees = {}
if not recommandations:
    st.success("Vos données sont prêtes : passez à l'étape suivante, en bas de la page.", icon=":material/check_circle:")
else:
    if not pt.indispensables(recommandations):
        st.success("Vos données sont prêtes. Quelques améliorations sont encore conseillées :", icon=":material/check_circle:")
    st.subheader("Corrections recommandées")
    for groupe in pt.GROUPES:
        du_groupe = [(i, r) for i, r in enumerate(recommandations) if r.groupe == groupe]
        if du_groupe:
            st.write(f"**{groupe}**")
        for i, r in du_groupe:
            cochees[i] = st.checkbox(r.message, value=r.cochee_par_defaut, key=etat.cle(f"reco_{r.code}_{r.colonne}"))

# Options avancées : changer la méthode recommandée (choix filtrés selon le type) ou retirer d'autres colonnes.
methodes = {}
with st.expander("Options avancées"):
    for i, r in enumerate(recommandations):
        if r.code == "manquantes":
            valides = pt.methodes_manquantes(s.types.get(r.colonne), tv.est_numerique(df[r.colonne]))
            methodes[i] = {"strategie": st.selectbox(f"Valeurs manquantes de « {r.colonne} »", valides,
                                                     format_func=pt.METHODES_MANQUANTES.get, key=etat.cle(f"methode_{r.code}_{r.colonne}"))}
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

if recommandations or autres:
    if st.button("Appliquer les corrections", type="primary", icon=":material/auto_fix_high:", disabled=not choisies):
        try:
            nouveau, messages = pt.appliquer_recommandations(df, s.types, choisies)
        except Exception as erreur:
            st.error(f"Corrections impossibles : {erreur}")
        else:
            if messages:
                etat.appliquer(nouveau, f"Préparation ({len(messages)} correction(s)) : " + " ; ".join(messages))
                etat.annoncer(f"{len(messages)} correction(s) appliquée(s).")
            st.rerun()

st.divider()
st.subheader("Historique")
historique = s.historique
if not historique:
    st.caption("Aucune transformation appliquée pour l'instant.")
for i, etape in enumerate(historique, 1):
    st.write(f"{i}. {etape}")
g, m, dr = st.columns(3)
if g.button("Annuler la dernière opération", icon=":material/undo:", disabled=not s.pile, width="stretch"):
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
