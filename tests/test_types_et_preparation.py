"""Types de variables et préparation automatique (diagnostic + corrections)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlapp import modeles
from mlapp import pretraitement as pt
from mlapp import types_variables as tv

DATASETS = Path(__file__).resolve().parents[1] / "datasets"


@pytest.mark.parametrize("serie, attendu", [
    (pd.Series(range(1, 31)), tv.IDENTIFIANT),
    (pd.Series([f"P{i}" for i in range(30)]), tv.IDENTIFIANT),
    (pd.Series([True, False] * 15), tv.CATEGORIE),
    (pd.Series([0, 1, 2, 3] * 10), tv.CATEGORIE),
    (pd.Series([0.5, 1.2, 3.7, 2.2, 8.1] * 6), tv.NOMBRE),
    (pd.Series(["rouge", "vert", "bleu"] * 10), tv.CATEGORIE),
    (pd.Series([np.nan] * 30), tv.CATEGORIE),
    (pd.Series([0, 1, 2, 3, 4] * 6), tv.CATEGORIE),  # 5 valeurs entières : encore une catégorie
    (pd.Series([0, 1, 2, 3, 4, 5] * 6), tv.NOMBRE),  # 6 valeurs entières : un nombre
    (pd.Series(range(1, 11)), tv.NOMBRE),  # 10 lignes seulement : pas assez pour un identifiant
    (pd.Series(range(100)).astype(float) * 1.5, tv.NOMBRE),  # réels tous différents : pas un identifiant
])
def test_detecter_type(serie, attendu):
    assert tv.detecter_type(serie) == attendu


def _colonnes_retirees(recommandations):
    return {r.colonne: r.code for r in recommandations if r.action == "supprimer_colonnes"}


def test_preparation_titanic():
    df = pd.read_csv(DATASETS / "raw/titanic.csv")
    types = tv.detecter_types(df)
    assert types["sibsp"] == types["parch"] == tv.NOMBRE
    recommandations = pt.diagnostiquer(df, types, "survived")
    retirees = _colonnes_retirees(recommandations)
    assert retirees["alive"] == "fuite"
    assert retirees["deck"] == "trop_manquantes"
    assert retirees.get("class") == "redondance" and "pclass" not in retirees  # on garde la colonne numérique
    assert retirees.get("embark_town") == "redondance" and "embarked" not in retirees
    assert "survived" not in retirees
    assert retirees.get("adult_male_True") == "redondance"  # repérée après encodage : identique à who_man
    # 107 doublons sur 891 lignes (plus de 5 %) : proposés mais décochés par défaut
    doublons = [r for r in recommandations if r.code == "doublons"]
    assert len(doublons) == 1 and not doublons[0].cochee_par_defaut
    assert doublons[0].message.startswith("107 lignes identiques")

    cochees = [r for r in recommandations if r.cochee_par_defaut]
    prepare, messages = pt.appliquer_recommandations(df, types, cochees)
    assert len(messages) == len(cochees)
    # Au second passage, seuls les doublons restent proposés, décochés (« Vous pouvez les retirer dans les options
    # avancées ») : « Préparer mes données » ne revient pas.
    second = pt.diagnostiquer(prepare, types, "survived")
    assert [(r.code, r.cochee_par_defaut) for r in second] == [("doublons", False)]
    assert prepare.isna().sum().sum() == 0
    assert [c for c in prepare.columns if c != "survived" and not pd.api.types.is_numeric_dtype(prepare[c])] == []
    variables = [c for c in prepare.columns if c != "survived"]
    r = modeles.entrainer(prepare, modeles.CLASSIFICATION, "reg_logistique", {}, variables, "survived")
    assert 0.7 < r["metriques"]["Exactitude"] < 1.0  # sans fuite, l'exactitude n'est pas parfaite


def test_preparation_iris_perturbe():
    df = pd.read_csv(DATASETS / "raw/iris_dirty.csv")
    assert df.duplicated().any() and df.isna().any().any()
    types = tv.detecter_types(df)
    prepare, _ = pt.appliquer_recommandations(df, types, pt.diagnostiquer(df, types, "target"))
    assert not prepare.duplicated().any()
    assert prepare.isna().sum().sum() == 0
    assert list(prepare.columns) == list(df.columns)
    # Les valeurs extrêmes plafonnées ne sont pas proposées une seconde fois.
    assert pt.diagnostiquer(prepare, types, "target") == []


def test_methodes_manquantes_selon_le_type():
    for numerique in (True, False):
        assert pt.methodes_manquantes(tv.CATEGORIE, numerique) == ["inconnu", "mode", "supprimer_lignes"]
    assert pt.methodes_manquantes(tv.NOMBRE, True) == ["mediane", "moyenne", "supprimer_lignes"]
    assert pt.methodes_manquantes(tv.CATEGORIE_ORDONNEE, True) == ["mediane", "mode", "supprimer_lignes"]
    assert pt.methodes_manquantes(tv.CATEGORIE_ORDONNEE, False) == ["mode", "supprimer_lignes"]  # « Inconnu » casserait l'ordre


def test_titanic_peu_de_manquantes_lignes_retirees_sinon_mediane():
    df = pd.read_csv(DATASETS / "raw/titanic.csv")
    types = tv.detecter_types(df)
    manquantes = {r.colonne: r for r in pt.diagnostiquer(df, types, "survived") if r.code == "manquantes"}
    assert set(manquantes) == {"embarked", "age"}
    assert manquantes["embarked"].parametres["strategie"] == "supprimer_lignes"
    assert manquantes["embarked"].message == "« embarked » : 2 lignes sans valeur (au plus 5 % des données), à retirer."
    assert manquantes["embarked"].groupe == "Lignes à retirer"
    assert manquantes["age"].parametres["strategie"] == "mediane"  # 20 % de valeurs manquantes
    prepare, _ = pt.appliquer_recommandations(df, types, list(manquantes.values()))
    assert len(prepare) == len(df) - 2
    assert prepare["age"].isna().sum() == 0 and (prepare["age"] == df["age"].median()).sum() >= 177


def test_categorie_completee_par_inconnu_puis_encodee():
    df = pd.DataFrame({"couleur": ["a", "b", None, "c"] * 10, "code": [None, 1, 0, 1, 0, None, 1, 0] * 5, "x": np.arange(40.0)})
    types = {"couleur": tv.CATEGORIE, "code": tv.CATEGORIE, "x": tv.NOMBRE}
    recommandations = pt.diagnostiquer(df, types)
    manquantes = [r for r in recommandations if r.code == "manquantes"]  # 25 % de valeurs manquantes
    assert {r.colonne for r in manquantes} == {"couleur", "code"}
    assert all(r.parametres["strategie"] == "inconnu" for r in manquantes)
    prepare, _ = pt.appliquer_recommandations(df, types, recommandations)
    # Codes 0/1 devenus du texte (« 0 », « 1 », « Inconnu ») puis encodés comme les autres catégories.
    assert {"couleur_Inconnu", "code_Inconnu", "code_1"} <= set(prepare.columns)
    assert "code_0" not in prepare.columns and "couleur_a" not in prepare.columns  # groupes de référence
    assert prepare["couleur_Inconnu"].sum() == prepare["code_Inconnu"].sum() == 10


@pytest.mark.parametrize("nom", ["raw/titanic.csv", "raw/iris_dirty.csv"])
def test_plus_rien_d_indispensable_apres_les_corrections_par_defaut(nom):
    df = pd.read_csv(DATASETS / nom)
    types = tv.detecter_types(df)
    cible = "survived" if "survived" in df.columns else "target"
    recommandations = pt.diagnostiquer(df, types, cible)
    prepare, _ = pt.appliquer_recommandations(df, types, [r for r in recommandations if r.cochee_par_defaut])
    assert pt.indispensables(pt.diagnostiquer(prepare, types, cible)) == []
    assert prepare.isna().sum().sum() == 0


def test_resume_de_la_preparation():
    df = pd.read_csv(DATASETS / "raw/titanic.csv")
    recommandations = pt.diagnostiquer(df, tv.detecter_types(df), "survived")
    assert "2 lignes à retirer, 1 colonne à compléter" in pt.resume(df, recommandations)
    assert pt.non_appliquees(recommandations, apres=True) == [
        "107 lignes identiques ont été gardées : elles correspondent peut-être à des cas réels différents. "
        "Vous pouvez les retirer dans les options avancées."]


def test_doublons_comptes_sur_les_donnees_de_depart():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0] * 10 + [1.0], "y": [0, 1] * 20 + [0]})
    doublons = [r for r in pt.diagnostiquer(df, {"x": tv.NOMBRE, "y": tv.CATEGORIE}, "y") if r.code == "doublons"]
    assert len(doublons) == 1 and doublons[0].message.startswith("37 lignes identiques")
    un_seul = pd.DataFrame({"x": np.arange(40.0), "y": [0, 1] * 20})
    un_seul = pd.concat([un_seul, un_seul.iloc[[0]]], ignore_index=True)
    doublons = [r for r in pt.diagnostiquer(un_seul, {"x": tv.NOMBRE, "y": tv.CATEGORIE}, "y") if r.code == "doublons"]
    assert len(doublons) == 1 and doublons[0].cochee_par_defaut  # 1 sur 41 lignes : moins de 5 %


def test_trop_de_modalites_seulement_au_dela_de_20_lignes():
    petit = pd.DataFrame({"ville": ["a", "b", "c", "d", "a"], "x": [1.0, 2.5, 3.1, 4.7, 5.2]})
    assert "ville" not in _colonnes_retirees(pt.diagnostiquer(petit, {"ville": tv.CATEGORIE, "x": tv.NOMBRE}))
    grand = pd.DataFrame({"ville": [f"v{i % 15}" for i in range(25)], "x": np.arange(25.0)})
    assert _colonnes_retirees(pt.diagnostiquer(grand, {"ville": tv.CATEGORIE, "x": tv.NOMBRE})) == {"ville": "modalites"}


def test_categorie_ordonnee_codee_dans_l_ordre():
    df = pd.DataFrame({"taille": ["moyen", "grand", "petit", "moyen"] * 10, "y": [0, 1] * 20})
    types = {"taille": tv.CATEGORIE_ORDONNEE, "y": tv.CATEGORIE}
    prepare, _ = pt.appliquer_recommandations(df, types, pt.diagnostiquer(df, types, "y"))
    assert prepare["taille"].tolist()[:3] == [1, 0, 2]  # ordre alphabétique : grand < moyen < petit


def test_plafonnement_garde_les_entiers():
    df = pd.read_csv(DATASETS / "raw/titanic.csv")
    prepare, _ = pt.traiter_aberrantes(df, ["sibsp", "parch", "fare"], "zscore", 3.0, "plafonner")
    for colonne in ("sibsp", "parch"):
        assert prepare[colonne].max() < df[colonne].max()
        assert (prepare[colonne] == prepare[colonne].round()).all()
    assert not (prepare["fare"] == prepare["fare"].round()).all()  # des réels restent plafonnés à la limite exacte


def test_numero_de_ligne_identifiant_mais_pas_une_population():
    numero = pd.Series(range(1, 892)).sample(frac=1, random_state=0)  # numéros de passager, dans le désordre
    assert tv.detecter_type(numero) == tv.IDENTIFIANT
    assert tv.detecter_type(numero - 1) == tv.IDENTIFIANT  # 0, 1, 2…
    population = pd.Series(np.random.default_rng(0).choice(np.arange(500, 50_000), 200, replace=False))
    assert tv.detecter_type(population) == tv.NOMBRE  # entiers tout différents mais espacés
    assert tv.detecter_type(pd.Series([f"Passager {i}" for i in range(30)])) == tv.IDENTIFIANT  # texte tout différent


def test_au_plus_5_pourcent_de_lignes_retirees_au_total():
    # 100 lignes, plafond 5 : « c » (2 lignes) et « a » (3) sont retirées, « b » (4) ferait dépasser 5 au total.
    nan = np.nan
    df = pd.DataFrame({"a": [nan] * 3 + list(np.arange(97.0) * 1.5), "b": [1.1, 1.2, 1.3] + [nan] * 4 + list(np.arange(93.0) * 0.7),
                       "c": [2.5] * 7 + [nan] * 2 + list(np.arange(91.0) * 0.3), "y": [0, 1] * 50})
    types = {"a": tv.NOMBRE, "b": tv.NOMBRE, "c": tv.NOMBRE, "y": tv.CATEGORIE}
    manquantes = [r for r in pt.diagnostiquer(df, types, "y") if r.code == "manquantes"]
    assert [(r.colonne, r.parametres["strategie"]) for r in manquantes] == [
        ("c", "supprimer_lignes"), ("a", "supprimer_lignes"), ("b", "mediane")]
    assert manquantes[2].message == ("« b » : 4 valeurs manquantes, à remplacer par la médiane. "
                                     "Retirer ces lignes ferait dépasser 5 % de lignes retirées au total.")
    prepare, _ = pt.appliquer_recommandations(df, types, manquantes)
    assert len(prepare) == 95 and prepare.isna().sum().sum() == 0
