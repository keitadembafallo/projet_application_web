"""Nettoyage et transformation des données.

Chaque fonction reçoit un DataFrame et renvoie ``(nouveau_df, message)`` : le
message décrit l'opération et alimente l'historique affiché dans l'interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import types_variables as tv
from .donnees import ErreurDonnees


def supprimer_colonnes(df, colonnes):
    return df.drop(columns=colonnes), f"Suppression de {len(colonnes)} colonne(s) : {', '.join(colonnes)}"


def supprimer_doublons(df):
    resultat = df.drop_duplicates().reset_index(drop=True)
    return resultat, f"Suppression de {len(df) - len(resultat)} ligne(s) en double"


INCONNU = "Inconnu"


def _en_texte(serie: pd.Series) -> pd.Series:
    """Valeurs en texte, cases vides gardées ; un code numérique 1.0 devient « 1 »."""
    if not tv.est_numerique(serie):
        return serie.astype(object)
    return serie.map(lambda v: v if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v)).astype(object)


def traiter_manquantes(df, colonnes, strategie, constante=None):
    """Stratégies : supprimer_lignes, moyenne, mediane, mode, constante, inconnu.

    « inconnu » remplace les cases vides par une nouvelle catégorie « Inconnu » ; une colonne numérique
    (par exemple des codes 0/1) devient alors du texte.
    """
    df = df.copy()
    n_avant = int(df[colonnes].isna().sum().sum())
    if strategie == "supprimer_lignes":
        resultat = df.dropna(subset=colonnes).reset_index(drop=True)
        return resultat, f"Valeurs manquantes : {len(df) - len(resultat)} ligne(s) supprimée(s)"
    for colonne in colonnes:
        if not df[colonne].isna().any():
            continue
        numerique = pd.api.types.is_numeric_dtype(df[colonne]) and not pd.api.types.is_bool_dtype(df[colonne])
        if strategie == "inconnu":
            df[colonne] = _en_texte(df[colonne]).fillna(INCONNU)
            continue
        if strategie in ("moyenne", "mediane") and not numerique:
            valeur = df[colonne].mode(dropna=True).iloc[0]  # repli logique pour du texte
        elif strategie == "moyenne":
            valeur = df[colonne].mean()
        elif strategie == "mediane":
            valeur = df[colonne].median()
        elif strategie == "mode":
            valeur = df[colonne].mode(dropna=True).iloc[0]
        elif strategie == "constante":
            valeur = pd.to_numeric(constante, errors="coerce") if numerique else str(constante)
            if numerique and pd.isna(valeur):
                raise ErreurDonnees(f"« {constante} » n'est pas un nombre (colonne {colonne}).")
        else:
            raise ValueError(f"Stratégie inconnue : {strategie}")
        df[colonne] = df[colonne].fillna(valeur)
    return df, f"Valeurs manquantes : {n_avant} valeur(s) remplacée(s) par « {strategie} » dans {len(colonnes)} colonne(s)"


def masque_aberrantes(serie: pd.Series, methode="iqr", seuil=1.5):
    """Renvoie (masque booléen, borne basse, borne haute)."""
    if methode == "iqr":
        q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
        bas, haut = q1 - seuil * (q3 - q1), q3 + seuil * (q3 - q1)
    elif methode == "zscore":
        bas, haut = serie.mean() - seuil * serie.std(), serie.mean() + seuil * serie.std()
    else:
        raise ValueError(f"Méthode inconnue : {methode}")
    return (serie < bas) | (serie > haut), bas, haut


def compter_aberrantes(df, methode="iqr", seuil=1.5) -> pd.DataFrame:
    lignes = []
    for colonne in df.select_dtypes(include="number").columns:
        masque, bas, haut = masque_aberrantes(df[colonne].dropna(), methode, seuil)
        lignes.append({"Colonne": colonne, "Valeurs aberrantes": int(masque.sum()), "Borne basse": bas, "Borne haute": haut})
    return pd.DataFrame(lignes)


def traiter_aberrantes(df, colonnes, methode="iqr", seuil=1.5, action="plafonner"):
    """Action : « supprimer » les lignes ou « plafonner » les valeurs aux bornes."""
    df = df.copy()
    total = 0
    a_supprimer = pd.Series(False, index=df.index)
    for colonne in colonnes:
        masque, bas, haut = masque_aberrantes(df[colonne], methode, seuil)
        if pd.isna(bas) or pd.isna(haut):  # moins de deux valeurs : aucune limite calculable
            continue
        valeurs = df[colonne].dropna()
        if action == "plafonner" and (valeurs == valeurs.round()).all():
            bas, haut = int(round(float(bas))), int(round(float(haut)))  # des entiers restent des entiers
        masque = masque.fillna(False)
        total += int(masque.sum())
        if action == "plafonner":
            df[colonne] = df[colonne].clip(lower=bas, upper=haut)
        else:
            a_supprimer |= masque
    if action == "supprimer":
        df = df[~a_supprimer].reset_index(drop=True)
    return df, f"Valeurs aberrantes ({methode}, seuil {seuil}) : {total} valeur(s) traitée(s) par « {action} »"


def encoder(df, colonnes, methode="onehot"):
    """Transforme des catégories en nombres (one-hot ou codes entiers)."""
    df = df.copy()
    if methode == "onehot":
        df = pd.get_dummies(df, columns=colonnes, dtype=int)
    elif methode == "etiquettes":
        for colonne in colonnes:
            categories = sorted(df[colonne].dropna().astype(str).unique())
            correspondance = {c: i for i, c in enumerate(categories)}
            df[colonne] = df[colonne].map(lambda v: correspondance.get(str(v), np.nan) if pd.notna(v) else np.nan)
    else:
        raise ValueError(f"Méthode inconnue : {methode}")
    return df, f"Encodage « {methode} » de {len(colonnes)} colonne(s) : {', '.join(colonnes)}"


def normaliser(df, colonnes, methode="standard"):
    """standard : (x-μ)/σ ; minmax : vers [0, 1] ; robuste : (x-médiane)/IQR."""
    df = df.copy()
    for colonne in colonnes:
        x = df[colonne].astype(float)
        if methode == "standard":
            centre, echelle = x.mean(), x.std(ddof=0)
        elif methode == "minmax":
            centre, echelle = x.min(), x.max() - x.min()
        elif methode == "robuste":
            centre, echelle = x.median(), x.quantile(0.75) - x.quantile(0.25)
        else:
            raise ValueError(f"Méthode inconnue : {methode}")
        df[colonne] = (x - centre) / (echelle if echelle else 1.0)
    return df, f"Normalisation « {methode} » de {len(colonnes)} colonne(s)"


# --------------------------------------------------------------------------
# Préparation automatique (inspirée de la préparation automatique de SPSS)
# --------------------------------------------------------------------------

@dataclass
class Recommandation:
    """Correction proposée à l'utilisateur, qui la valide ou non."""
    code: str               # nature du problème (voir GROUPE_PAR_CODE)
    colonne: str | None
    message: str            # explication en langage simple
    action: str             # fonction de ce module à appeler
    parametres: dict = field(default_factory=dict)
    cochee_par_defaut: bool = True

    @property
    def groupe(self) -> str:
        if self.parametres.get("strategie") == "supprimer_lignes":
            return GROUPES[1]
        return GROUPE_PAR_CODE[self.code]


GROUPES = ["Colonnes à retirer", "Lignes à retirer", "Valeurs à compléter", "Variables à transformer"]
GROUPE_PAR_CODE = {
    "identifiant": GROUPES[0], "constante": GROUPES[0], "trop_manquantes": GROUPES[0], "modalites": GROUPES[0],
    "fuite": GROUPES[0], "redondance": GROUPES[0], "manuelle": GROUPES[0],
    "cible_manquante": GROUPES[1], "doublons": GROUPES[1],
    "manquantes": GROUPES[2],
    "extremes": GROUPES[3], "encodage": GROUPES[3],
}
RAISONS = {"identifiant": "identifiant", "constante": "une seule valeur", "trop_manquantes": "trop de valeurs manquantes",
           "modalites": "trop de valeurs différentes", "fuite": "copie de la variable à prédire",
           "redondance": "même information qu'une autre colonne", "manuelle": "à votre demande"}

METHODES_MANQUANTES = {"mediane": "Remplacer par la médiane (valeur du milieu)", "moyenne": "Remplacer par la moyenne",
                       "mode": "Remplacer par la valeur la plus fréquente",
                       "inconnu": f"Remplacer par la catégorie « {INCONNU} »",
                       "supprimer_lignes": "Supprimer les lignes concernées"}
METHODES_EXTREMES = {"plafonner": "Ramener à la limite (aucune ligne perdue)", "supprimer": "Supprimer les lignes concernées",
                     "rien": "Ne rien faire"}
_REMPLACEMENT = {"mediane": "la médiane", "moyenne": "la moyenne", "mode": "la valeur la plus fréquente",
                 "inconnu": f"la catégorie « {INCONNU} »"}
# Corrections conseillées : les données restent utilisables sans elles. Les autres codes sont indispensables.
CODES_CONSEILLES = {"extremes", "doublons", "redondance"}


def indispensables(recommandations: list) -> list:
    return [r for r in recommandations if r.code not in CODES_CONSEILLES]


def _nombre(n: int, singulier: str, pluriel: str | None = None) -> str:
    """« 1 ligne », « 2 lignes »."""
    return f"{n} {singulier if n <= 1 else pluriel or singulier + 's'}"


_MOTS_GROUPES = {GROUPES[0]: ("colonne", "à retirer"), GROUPES[1]: ("ligne", "à retirer"),
                 GROUPES[2]: ("colonne", "à compléter"), GROUPES[3]: ("variable", "à transformer")}


def resume(df, recommandations: list) -> str:
    """Ce que font les corrections cochées par défaut, par groupe : « 4 colonnes à retirer, 2 lignes à retirer… ».

    Les lignes sont comptées une seule fois, même si plusieurs corrections retirent la même ligne.
    """
    choisies = [r for r in recommandations if r.cochee_par_defaut]
    restantes = df
    for r in sorted(choisies, key=lambda r: r.code != "doublons"):
        if r.groupe == GROUPES[1]:
            restantes, _ = _executer(restantes, r)
    nombres = {groupe: sum(r.groupe == groupe for r in choisies) for groupe in GROUPES}
    nombres[GROUPES[1]] = len(df) - len(restantes)
    morceaux = [f"{_nombre(n, _MOTS_GROUPES[g][0])} {_MOTS_GROUPES[g][1]}" for g, n in nombres.items() if n]
    return ", ".join(morceaux) + "." if morceaux else ""


def non_appliquees(recommandations: list, apres: bool = False) -> list[str]:
    """Une phrase par correction que « Préparer mes données » laisse de côté (à choisir dans les options avancées)."""
    phrases = []
    for r in recommandations:
        if r.cochee_par_defaut:
            continue
        if r.code == "doublons":
            n = r.parametres["n"]
            verbe = ("ont été" if apres else "seront") if n > 1 else ("a été" if apres else "sera")
            phrases.append(f"{_nombre(n, 'ligne identique', 'lignes identiques')} {verbe} gardée{'s' if n > 1 else ''} : "
                           "elles correspondent peut-être à des cas réels différents. Vous pouvez les retirer dans les "
                           "options avancées.")
        else:
            phrases.append(f"{r.message} Cette correction n'est pas faite automatiquement : vous pouvez la choisir dans les "
                           "options avancées.")
    return phrases


SEUIL_EXTREMES = 3.0  # écarts-types autour de la moyenne (règle de SPSS)
SEUIL_LIGNES_MANQUANTES = 0.05  # au plus 5 % des lignes sans valeur : on retire ces lignes plutôt que compléter


def methodes_manquantes(type_variable: str, numerique: bool) -> list[str]:
    """Méthodes valides pour compléter une colonne, selon son type. La première est la recommandée
    (sauf si peu de lignes sont concernées : le diagnostic recommande alors de les supprimer)."""
    if type_variable == tv.NOMBRE and numerique:
        return ["mediane", "moyenne", "supprimer_lignes"]
    if type_variable == tv.CATEGORIE:
        return ["inconnu", "mode", "supprimer_lignes"]
    if type_variable == tv.CATEGORIE_ORDONNEE and numerique:
        return ["mediane", "mode", "supprimer_lignes"]
    return ["mode", "supprimer_lignes"]  # catégorie ordonnée en texte : « Inconnu » casserait l'ordre


def reference(serie: pd.Series) -> str:
    """Groupe de référence d'une catégorie à encoder : le premier dans l'ordre, sauf « Inconnu »."""
    groupes = sorted(serie.dropna().astype(str).unique())
    return next((g for g in groupes if g != INCONNU), groupes[0])


def encoder_categories(df, colonnes):
    """Une colonne 0/1 par groupe, sauf le groupe de référence (toutes les colonnes à 0)."""
    references = [f"{c}_{reference(df[c])}" for c in colonnes]
    df = pd.get_dummies(df, columns=colonnes, dtype=int).drop(columns=references)
    return df, f"Encodage de {len(colonnes)} colonne(s) en colonnes 0/1 : {', '.join(colonnes)}"


def _une_a_une(a: pd.Series, b: pd.Series) -> bool:
    """Vrai si chaque valeur de a donne toujours la même valeur de b, et inversement."""
    paires = pd.DataFrame({"a": a, "b": b}).dropna()
    n = paires["a"].nunique()
    return n >= 2 and n == paires["b"].nunique() == len(paires.drop_duplicates())


def meme_information(a: pd.Series, b: pd.Series, type_a: str, type_b: str) -> bool:
    """Vrai si a recopie b : correspondance une à une, ou corrélation d'au moins 0,99 entre deux nombres."""
    if type_a == tv.NOMBRE and type_b == tv.NOMBRE:
        if not (tv.est_numerique(a) and tv.est_numerique(b)):
            return False
        correlation = a.corr(b)
        return pd.notna(correlation) and abs(correlation) >= 0.99
    return _une_a_une(a, b)


def _n_extremes(serie: pd.Series) -> int:
    """Nombre de valeurs que le plafonnement modifie (les limites d'une colonne d'entiers sont arrondies)."""
    plafonnee, _ = traiter_aberrantes(serie.to_frame(), [serie.name], "zscore", SEUIL_EXTREMES, "plafonner")
    return int(((plafonnee[serie.name] != serie) & serie.notna()).sum())


def _executer(df, r: Recommandation):
    """Applique une recommandation ; renvoie (df, message lisible) ou (df, None) si elle ne s'applique plus."""
    p = r.parametres
    colonnes = p.get("colonnes", [])
    if any(c not in df.columns for c in colonnes) or p.get("action") == "rien":
        return df, None
    nom = f"« {colonnes[0]} »" if colonnes else ""
    if r.action == "supprimer_colonnes":
        return df.drop(columns=colonnes), f"Colonne {', '.join(f'« {c} »' for c in colonnes)} retirée ({RAISONS[r.code]})"
    if r.action == "supprimer_doublons":
        nouveau, _ = supprimer_doublons(df)
        return nouveau, f"{len(df) - len(nouveau)} ligne(s) en double retirée(s)"
    if r.action == "traiter_manquantes":
        n = int(df[colonnes].isna().sum().sum())
        nouveau, _ = traiter_manquantes(df, colonnes, p["strategie"])
        if p["strategie"] == "supprimer_lignes":
            return nouveau, f"{len(df) - len(nouveau)} ligne(s) retirée(s) : valeur manquante dans {nom}"
        return nouveau, f"{nom} : {n} valeur(s) manquante(s) remplacée(s) par {_REMPLACEMENT[p['strategie']]}"
    if r.action == "traiter_aberrantes":
        n = _n_extremes(df[colonnes[0]])
        nouveau, _ = traiter_aberrantes(df, colonnes, "zscore", SEUIL_EXTREMES, p["action"])
        if p["action"] == "supprimer":
            return nouveau, f"{len(df) - len(nouveau)} ligne(s) retirée(s) : valeur extrême dans {nom}"
        return nouveau, f"{nom} : {n} valeur(s) extrême(s) ramenée(s) à la limite"
    if r.action == "encoder_categories":
        nouveau, _ = encoder_categories(df, colonnes)
        return nouveau, f"{nom} transformée en {nouveau.shape[1] - df.shape[1] + 1} colonne(s) 0/1"
    if r.action == "encoder":
        nouveau, _ = encoder(df, colonnes, "etiquettes")
        return nouveau, f"{nom} codée 0, 1, 2… dans l'ordre de ses valeurs"
    raise ValueError(f"Action inconnue : {r.action}")


def appliquer_recommandations(df, types, recommandations):
    """Applique les recommandations dans l'ordre ; renvoie (df, liste de messages).

    Les doublons sont retirés en premier, sur les données de départ : c'est là qu'ils ont été comptés.
    """
    depart, messages, modifiees = df, [], set()
    for r in sorted(recommandations, key=lambda r: r.code != "doublons"):
        if len(df) == 0:  # plus aucune ligne : refusé juste après la boucle
            break
        df, message = _executer(df, r)
        if message:
            messages.append(message)
            if r.parametres.get("strategie") not in (None, "supprimer_lignes") or r.parametres.get("action") == "plafonner":
                modifiees.add(r.colonne)
    if df.shape[1] == 0:
        raise ErreurDonnees("Ces corrections retireraient toutes les colonnes : elles n'ont pas été appliquées.")
    if len(df) == 0:
        raise ErreurDonnees("Ces corrections supprimeraient toutes les lignes : elles n'ont pas été appliquées.")
    # Colonnes dont des valeurs ont été complétées ou ramenées à une limite : si l'une devient plus tard la
    # variable à prédire, le modèle apprendrait en partie des valeurs inventées (voir la page Modèle).
    modifiees |= set(depart.attrs.get("valeurs_modifiees", []))
    df.attrs["valeurs_modifiees"] = sorted(c for c in modifiees if c in df.columns)
    # Mémorise les colonnes déjà traitées pour les valeurs extrêmes : après plafonnement, l'écart-type
    # diminue et de « nouvelles » valeurs extrêmes apparaîtraient à chaque diagnostic.
    traitees = set(depart.attrs.get("extremes_traites", [])) | {r.colonne for r in recommandations if r.code == "extremes"}
    df.attrs["extremes_traites"] = sorted(c for c in traitees if c in df.columns)
    # La question des doublons a été posée : on ne la repose pas (le plafonnement peut en créer de nouveaux).
    df.attrs["doublons_verifies"] = True
    return df, messages


def _redondances(df, colonnes, types, nouvelles=None):
    """Paires (gardée, retirée) de colonnes en correspondance une à une.

    On garde la première, ou celle qui est numérique. Avec ``nouvelles``, seules les paires
    comprenant au moins une de ces colonnes sont examinées.
    """
    retirees, paires = set(), []
    for i, a in enumerate(colonnes):
        for b in colonnes[i + 1:]:
            if a in retirees:
                break
            if b in retirees or (types[a] == tv.NOMBRE and types[b] == tv.NOMBRE):
                continue
            if nouvelles is not None and a not in nouvelles and b not in nouvelles:
                continue
            if _une_a_une(df[a], df[b]):
                garde, retiree = (b, a) if tv.est_numerique(df[b]) and not tv.est_numerique(df[a]) else (a, b)
                retirees.add(retiree)
                paires.append((garde, retiree))
    return paires


def diagnostiquer(df, types, cible=None) -> list[Recommandation]:
    """Repère les problèmes et propose une correction pour chacun, avec des règles fixes.

    Les règles s'appliquent dans l'ordre ; chacune tient compte des corrections
    proposées par les précédentes et cochées par défaut (on les simule sur une copie).
    """
    types = {c: types.get(c) or tv.detecter_type(df[c]) for c in df.columns}
    cible = cible if cible in df.columns else None
    recommandations, sim = [], df

    def ajouter(r: Recommandation, simuler=True):
        nonlocal sim
        recommandations.append(r)
        if simuler and r.cochee_par_defaut:
            sim, _ = _executer(sim, r)

    # 8 (préparée ici) : doublons comptés sur les données de départ uniquement, et retirés en premier.
    # Après une préparation, ils restent proposés mais ne sont plus cochés : le plafonnement des valeurs
    # extrêmes peut en créer, et « Préparer mes données » ne doit pas revenir pour eux.
    doublons = None
    n = int(df.duplicated().sum())
    if n:
        peu = n <= 0.05 * len(df) and not df.attrs.get("doublons_verifies")
        message = (f"{n} ligne(s) en double : les garder donnerait trop de poids à ces lignes." if peu else
                   f"{_nombre(n, 'ligne identique', 'lignes identiques')} : ce sont peut-être des cas réels différents "
                   "(par exemple deux passagers au même profil). Cochez pour les retirer.")
        doublons = Recommandation("doublons", None, message, "supprimer_doublons", {"n": n}, cochee_par_defaut=peu)
        if peu:
            sim, _ = supprimer_doublons(sim)

    def retirer(code, colonne, message):
        ajouter(Recommandation(code, colonne, message, "supprimer_colonnes", {"colonnes": [colonne]}))

    def explicatives():
        return [c for c in sim.columns if c != cible]

    def retirer_constantes():
        for c in explicatives():
            if sim[c].nunique() <= 1:
                retirer("constante", c, f"« {c} » est vide : elle n'apporte aucune information." if sim[c].isna().all()
                        else f"« {c} » n'a qu'une seule valeur : elle n'apporte aucune information.")

    # 1 à 4 : colonnes inutilisables
    for c in explicatives():
        if types[c] == tv.IDENTIFIANT:
            retirer("identifiant", c, f"« {c} » est un identifiant : il n'aide pas à prédire.")
    retirer_constantes()
    for c in explicatives():
        part = sim[c].isna().mean()
        if part > 0.5:
            retirer("trop_manquantes", c, f"« {c} » a {round(part * 100)} % de valeurs manquantes : elle est trop incomplète pour être utile.")
    for c in explicatives():
        n = sim[c].nunique()
        if types[c] == tv.CATEGORIE and len(sim) > 20 and (n > 20 or n > 0.5 * len(sim)):
            retirer("modalites", c, f"« {c} » compte {n} valeurs différentes : trop pour former des groupes utiles.")

    # 5 : fuite de données
    def retirer_fuites(colonnes):
        for c in colonnes:
            if cible is not None and meme_information(sim[c], sim[cible], types[c], types[cible]):
                retirer("fuite", c, f"« {c} » reproduit exactement la variable à prédire : la garder fausserait les résultats.")

    retirer_fuites(explicatives())

    # 6 : colonnes redondantes (on garde la première, ou celle qui est numérique)
    for garde, retiree in _redondances(sim, explicatives(), types):
        retirer("redondance", retiree, f"« {retiree} » donne la même information que « {garde} » : une seule suffit.")

    # 7 et 8 : lignes
    if cible is not None and sim[cible].isna().any():
        n = int(sim[cible].isna().sum())
        vide = n == len(sim)  # retirer ces lignes viderait le tableau : le reste du diagnostic se fait sans
        message = (f"« {cible} » n'a aucune valeur : elle ne peut pas être prédite. Choisissez une autre variable à "
                   "prédire." if vide else f"{n} ligne(s) sans valeur pour « {cible} » : on ne peut pas apprendre sur ces lignes.")
        ajouter(Recommandation("cible_manquante", cible, message, "traiter_manquantes",
                               {"colonnes": [cible], "strategie": "supprimer_lignes"}), simuler=not vide)
    if doublons:
        ajouter(doublons, simuler=False)  # déjà simulé au départ

    # 9 : valeurs manquantes restantes, de la colonne la moins incomplète à la plus incomplète. Au plus 5 % des
    # lignes concernées : on retire ces lignes, tant que le total des lignes retirées pour valeurs manquantes
    # reste sous 5 %. Dès que ce total serait dépassé, cette colonne et les suivantes sont complétées selon le
    # type (médiane, catégorie « Inconnu » ou valeur la plus fréquente).
    plafond, retirees, retrait_possible = SEUIL_LIGNES_MANQUANTES * len(df), 0, True
    for c in sorted(explicatives(), key=lambda c: sim[c].isna().sum()):
        n = int(sim[c].isna().sum())
        if not n:
            continue
        peu = n <= plafond
        retrait_possible = retrait_possible and peu and retirees + n <= plafond
        if retrait_possible:
            retirees += n
            ajouter(Recommandation("manquantes", c, f"« {c} » : {_nombre(n, 'ligne')} sans valeur (au plus 5 % des données), "
                                   "à retirer.", "traiter_manquantes", {"colonnes": [c], "strategie": "supprimer_lignes"}))
            continue
        methode = methodes_manquantes(types[c], tv.est_numerique(sim[c]))[0]
        manquantes = _nombre(n, 'valeur manquante', 'valeurs manquantes')
        if methode == "inconnu":
            message = (f"« {c} » : {manquantes}, à remplacer par une nouvelle catégorie « {INCONNU} » : les modèles "
                       f"n'acceptent pas les cases vides, et « {INCONNU} » garde l'information que la valeur manquait.")
        else:
            message = f"« {c} » : {manquantes}, à remplacer par {_REMPLACEMENT[methode]}."
        if peu:  # peu de lignes, mais les retirer ferait dépasser le total permis
            message += " Retirer ces lignes ferait dépasser 5 % de lignes retirées au total."
        ajouter(Recommandation("manquantes", c, message, "traiter_manquantes", {"colonnes": [c], "strategie": methode}))
    if sim.empty:  # toutes les lignes seraient retirées : la préparation le refusera avec un message clair
        return recommandations
    # Une colonne peut n'avoir plus qu'une valeur une fois des lignes retirées.
    retirer_constantes()

    # 10 : valeurs extrêmes (nombres uniquement), plafonnées à 3 écarts-types de la moyenne
    for c in explicatives():
        if types[c] != tv.NOMBRE or not tv.est_numerique(sim[c]) or c in df.attrs.get("extremes_traites", []):
            continue
        n = _n_extremes(sim[c])
        if n:
            ajouter(Recommandation("extremes", c, f"« {c} » : {n} valeur(s) extrême(s), très loin des autres, à ramener à "
                                   "une limite raisonnable.", "traiter_aberrantes", {"colonnes": [c], "action": "plafonner"}))

    # 11 : encodage des catégories pour que les algorithmes puissent les utiliser
    for c in explicatives():
        valeurs = sim[c].dropna()
        if types[c] == tv.CATEGORIE and (not tv.est_numerique(sim[c]) or valeurs.nunique() > 2):
            ajouter(Recommandation("encodage", c, f"« {c} » ({valeurs.nunique()} groupes) : à transformer en colonnes 0/1, une "
                                   f"par groupe ; « {reference(valeurs)} » sert de référence (toutes les colonnes à 0).",
                                   "encoder_categories", {"colonnes": [c]}))
        elif types[c] == tv.CATEGORIE_ORDONNEE and not tv.est_numerique(sim[c]):
            ordre = sorted(valeurs.astype(str).unique())
            apercu = " < ".join(ordre[:5]) + (" < …" if len(ordre) > 5 else "")
            ajouter(Recommandation("encodage", c, f"« {c} » : à coder 0, 1, 2… dans l'ordre {apercu}.",
                                   "encoder", {"colonnes": [c], "methode": "etiquettes"}))

    # 5 et 6 bis : une nouvelle colonne 0/1 peut recopier la variable à prédire, ou une autre colonne
    # (Titanic : adult_male_True et who_man).
    nouvelles = [c for c in explicatives() if c not in df.columns]
    if nouvelles:
        types.update({c: tv.detecter_type(sim[c]) for c in nouvelles})
        retirer_fuites(nouvelles)
        for garde, retiree in _redondances(sim, explicatives(), types, set(nouvelles)):
            retirer("redondance", retiree, f"Une fois transformée, « {retiree} » donne la même information que « {garde} » : "
                                           "une seule suffit.")
    return recommandations
