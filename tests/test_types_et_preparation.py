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
    assert pt.diagnostiquer(prepare, types, "survived") == []  # rien de nouveau au second passage
    assert prepare.isna().sum().sum() == 0
    assert [c for c in prepare.columns if c != "survived" and not pd.api.types.is_numeric_dtype(prepare[c])] == []
    variables = [c for c in prepare.columns if c != "survived"]
    r = modeles.entrainer(prepare, modeles.CLASSIFICATION, "reg_logistique", modeles.SKLEARN, {}, variables, "survived")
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


def test_categorie_jamais_moyenne_ni_mediane():
    for numerique in (True, False):
        assert set(pt.methodes_manquantes(tv.CATEGORIE, numerique)) == {"mode", "supprimer_lignes"}
    df = pd.DataFrame({"couleur": ["a", "b", None, "c"] * 10, "code": [1, 1, 2, None] * 10, "x": np.arange(40.0)})
    types = {"couleur": tv.CATEGORIE, "code": tv.CATEGORIE, "x": tv.NOMBRE}
    manquantes = [r for r in pt.diagnostiquer(df, types) if r.code == "manquantes"]
    assert {r.colonne for r in manquantes} == {"couleur", "code"}
    assert all(r.parametres["strategie"] == "mode" for r in manquantes)
    assert pt.methodes_manquantes(tv.NOMBRE, True)[0] == "mediane"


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
