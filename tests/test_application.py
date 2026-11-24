"""Données, prétraitement, entraînement de tous les algorithmes et export."""

import io
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest

from mlapp import donnees, evaluation, export, graphiques, modeles
from mlapp import pretraitement as pt
from mlapp.modeles import CATALOGUE, CLASSIFICATION, CLUSTERING, REGRESSION

JEUX = {CLASSIFICATION: ("Iris (classification, propre)", "target"), REGRESSION: ("Diabetes (régression, propre)", "target"),
        CLUSTERING: ("Wine (classification / clustering, propre)", None)}
CAS = [(a.cle, tache, impl) for a in CATALOGUE.values() for tache in a.taches for impl in a.implementations]


def entrainer(cle, tache, impl, **options):
    nom, cible = JEUX[tache]
    df = donnees.charger_exemple(nom)
    variables = ["bmi"] if cle == "reg_lin_simple" else [c for c in df.columns if c != "target"]
    algo = CATALOGUE[cle]
    return modeles.entrainer(df, tache, cle, impl, modeles.parametres_par_defaut(algo, impl), variables, cible,
                             standardiser=algo.standardiser, nom_dataset=nom, **options)


# ------------------------------------------------------------------- données
@pytest.mark.parametrize("nom", list(donnees.EXEMPLES))
def test_exemples_chargeables(nom):
    df = donnees.charger_exemple(nom)
    assert len(df) > 100 and donnees.EXEMPLES[nom]["cible"] in df.columns


@pytest.mark.parametrize("contenu,sep", [(b"a,b\n1,2\n3,4\n", None), (b"a;b\n1;2\n3;4\n", None), (b"a\tb\n1\t2\n3\t4\n", None),
                                         ("é;b\n1;2\n3;4\n".encode("latin-1"), ";")])
def test_lecture_csv_separateurs_et_encodages(contenu, sep):
    df = donnees.lire_fichier("f.csv", contenu, sep)
    assert df.shape == (2, 2) and df["b"].tolist() == [2, 4]


def test_lecture_excel_et_json():
    origine = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    assert donnees.lire_fichier("f.xlsx", export.en_excel({"f": origine})).equals(origine)
    assert donnees.lire_fichier("f.json", origine.to_json().encode()).shape == (3, 2)


@pytest.mark.parametrize("nom,contenu", [("f.pdf", b"x"), ("f.csv", b""), ("f.xlsx", b"pas un classeur")])
def test_fichiers_invalides_refuses(nom, contenu):
    with pytest.raises(donnees.ErreurDonnees):
        donnees.lire_fichier(nom, contenu)


@pytest.mark.parametrize("forme", ["Classification", "Régression", "Groupes (clustering)", "Deux lunes (non linéaire)"])
def test_generation_synthetique(forme):
    df = donnees.generer_synthetique(forme, 120, 4, 3, 0.1, 1)
    assert len(df) == 120 and "cible" in df.columns and not df.isna().any().any()


def test_extraction_sklearn_et_url_invalide():
    assert donnees.charger_sklearn("Breast Cancer Wisconsin").shape == (569, 31)
    with pytest.raises(donnees.ErreurDonnees):
        donnees.charger_url("ftp://exemple.org/f.csv")


# -------------------------------------------------------------- prétraitement
def test_nettoyage_iris_perturbe():
    df = donnees.charger_exemple("Iris perturbé (à nettoyer)")
    assert df.isna().sum().sum() == 8 and df.duplicated().sum() >= 5
    df, _ = pt.supprimer_doublons(df)
    assert df.duplicated().sum() == 0
    assert pt.compter_aberrantes(df)["Valeurs aberrantes"].sum() >= 3
    df, _ = pt.traiter_manquantes(df, list(df.columns), "mediane")
    assert df.isna().sum().sum() == 0
    df, _ = pt.traiter_aberrantes(df, [c for c in df.columns if c != "target"], "iqr", 1.5, "plafonner")
    assert df["sepal length (cm)"].max() < 10 and df["sepal width (cm)"].min() > 0 and len(df) == 149  # Iris contient déjà 1 doublon d'origine


def test_preparation_titanic_puis_modele():
    df = donnees.charger_exemple("Titanic (à nettoyer)")
    df, _ = pt.supprimer_colonnes(df, ["deck", "alive", "who", "embark_town", "class", "adult_male"])
    df, _ = pt.traiter_manquantes(df, ["age"], "mediane")
    df, _ = pt.traiter_manquantes(df, ["embarked"], "mode")
    df, _ = pt.encoder(df, ["sex", "embarked"], "onehot")
    assert not df.isna().any().any() and "sex_male" in df.columns
    variables = [c for c in df.columns if c != "survived"]
    r = modeles.entrainer(df, CLASSIFICATION, "foret_aleatoire", modeles.SKLEARN, {}, variables, "survived")
    assert r["metriques"]["Exactitude"] > 0.75


@pytest.mark.parametrize("strategie", ["moyenne", "mediane", "mode", "constante", "supprimer_lignes"])
def test_strategies_valeurs_manquantes(strategie):
    df = pd.DataFrame({"n": [1.0, np.nan, 3.0, 5.0], "t": ["a", None, "a", "b"]})
    resultat, _ = pt.traiter_manquantes(df, ["n", "t"], strategie, constante="0")
    assert not resultat.isna().any().any()
    assert len(resultat) == (3 if strategie == "supprimer_lignes" else 4)


@pytest.mark.parametrize("methode,attendu", [("standard", (0, 1)), ("minmax", (0.5, None)), ("robuste", (None, None))])
def test_normalisation(methode, attendu):
    df, _ = pt.normaliser(pd.DataFrame({"x": [0.0, 5.0, 10.0]}), ["x"], methode)
    if methode == "standard":
        assert df["x"].mean() == pytest.approx(0) and df["x"].std(ddof=0) == pytest.approx(1)
    if methode == "minmax":
        assert (df["x"].min(), df["x"].max()) == (0, 1)
    assert df["x"].median() == pytest.approx(0.5 if methode == "minmax" else 0)


def test_encodage_et_colonne_constante():
    df = pd.DataFrame({"c": ["rouge", "vert", "rouge"], "k": [7, 7, 7]})
    assert list(pt.encoder(df, ["c"], "onehot")[0].columns) == ["k", "c_rouge", "c_vert"]
    assert pt.encoder(df, ["c"], "etiquettes")[0]["c"].tolist() == [0, 1, 0]
    assert pt.normaliser(df, ["k"], "standard")[0]["k"].tolist() == [0, 0, 0]  # pas de division par zéro


# ------------------------------------------------------------------- modèles
def test_catalogue_couvre_l_enonce():
    attendus = {"reg_lin_simple", "reg_lin_multiple", "reg_polynomiale", "reg_logistique", "arbre_decision", "naive_bayes",
                "svm", "foret_aleatoire", "knn", "kmeans", "reseau_neurones"}
    assert set(CATALOGUE) == attendus


@pytest.mark.parametrize("cle,tache,impl", CAS)
def test_chaque_algorithme_s_entraine_et_s_exporte(cle, tache, impl):
    r = entrainer(cle, tache, impl, plis_cv=0 if tache == CLUSTERING else 3)
    principale = evaluation.METRIQUE_PRINCIPALE[tache][0]
    seuil = {CLASSIFICATION: 0.85, REGRESSION: 0.0, CLUSTERING: 0.2}[tache]
    assert r["metriques"][principale] > seuil
    assert graphiques.figures_resultat(r)  # toutes les figures se construisent
    paquet = joblib.load(io.BytesIO(export.modele_en_joblib("m", r)))
    X = r["X"] if tache == CLUSTERING else r["X_test"]
    attendu = r["etiquettes"] if tache == CLUSTERING else r["y_pred"]
    assert np.allclose(paquet["modele"].predict(X), attendu)  # le modèle rechargé prédit à l'identique
    assert len(export.predictions(r)) == len(X)


@pytest.mark.parametrize("cle", ["reg_lin_multiple", "reg_polynomiale", "reg_logistique", "naive_bayes", "knn", "kmeans"])
def test_manuel_et_sklearn_donnent_les_memes_scores(cle):
    tache = CATALOGUE[cle].taches[0]
    principale = evaluation.METRIQUE_PRINCIPALE[tache][0]
    manuel, reference = entrainer(cle, tache, modeles.MANUELLE), entrainer(cle, tache, modeles.SKLEARN)
    assert manuel["metriques"][principale] == pytest.approx(reference["metriques"][principale], abs=0.02)


def test_refus_explicites():
    df = donnees.charger_exemple("Titanic (à nettoyer)")
    with pytest.raises(ValueError, match="non numériques"):
        modeles.entrainer(df, CLASSIFICATION, "knn", modeles.MANUELLE, {}, ["age", "sex"], "survived")
    with pytest.raises(ValueError, match="manquantes"):
        modeles.entrainer(df, CLASSIFICATION, "knn", modeles.MANUELLE, {}, ["age", "fare"], "survived")
    with pytest.raises(ValueError, match="exactement une"):
        modeles.entrainer(df, REGRESSION, "reg_lin_simple", modeles.MANUELLE, {}, ["pclass", "sibsp"], "fare")
    with pytest.raises(ValueError, match="numérique"):
        modeles.entrainer(df, REGRESSION, "reg_lin_multiple", modeles.MANUELLE, {}, ["pclass"], "sex")
    with pytest.raises(ValueError, match="au moins une"):
        modeles.entrainer(df, CLASSIFICATION, "knn", modeles.MANUELLE, {}, [], "survived")
    with pytest.raises(ValueError, match="10 lignes"):
        modeles.entrainer(df.head(6), CLASSIFICATION, "arbre_decision", modeles.SKLEARN, {}, ["pclass"], "survived")
    with pytest.raises(ValueError, match="Couches"):
        modeles.entrainer(df, CLASSIFICATION, "reseau_neurones", modeles.SKLEARN, {"couches": "abc"}, ["pclass"], "survived")


def test_cible_texte_et_prediction():
    df = donnees.charger_exemple("Titanic (à nettoyer)")
    r = modeles.entrainer(df, CLASSIFICATION, "arbre_decision", modeles.SKLEARN, {"max_depth": 3}, ["pclass", "fare", "sibsp"], "alive")
    assert r["classes"] == ["no", "yes"]
    assert set(modeles.predire(r, df.head(20))) <= {"no", "yes"}
    assert list(evaluation.matrice_confusion(r).columns) == ["no", "yes"]
    assert set(export.predictions(r)["alive (prédit)"]) <= {"no", "yes"}


def test_validation_croisee_et_comparatif():
    r = entrainer("knn", CLASSIFICATION, modeles.MANUELLE, plis_cv=5)
    assert r["cv"]["plis"] == 5 and r["cv"]["details"].shape == (5, 2)
    assert 0.9 < r["cv"]["moyennes"]["Exactitude"] <= 1
    tableau = evaluation.tableau_comparatif({"a": r, "b": entrainer("kmeans", CLUSTERING, modeles.MANUELLE)})
    assert len(tableau) == 2 and "Exactitude (CV)" in tableau.columns


def test_methode_du_coude():
    X = donnees.charger_exemple("Iris (classification, propre)").drop(columns="target").to_numpy()
    tableau = evaluation.methode_coude(lambda k: modeles.creer_estimateur("kmeans", CLUSTERING, modeles.MANUELLE, {"k": k}), X, 6)
    assert tableau["k"].tolist() == [2, 3, 4, 5, 6] and tableau["Inertie"].is_monotonic_decreasing


def test_archive_complete():
    resultats = {"KNN": entrainer("knn", CLASSIFICATION, modeles.MANUELLE), "K-means": entrainer("kmeans", CLUSTERING, modeles.SKLEARN)}
    figures = {n: graphiques.figures_resultat(r) for n, r in resultats.items()}
    df = donnees.charger_exemple("Iris (classification, propre)")
    contenu = zipfile.ZipFile(io.BytesIO(export.archive_complete(resultats, df, "Iris", ["étape 1"], figures))).namelist()
    for attendu in ["donnees_preparees.csv", "rapport.md", "comparaison_modeles.csv", "modeles/knn/modele.joblib",
                    "modeles/knn/predictions.csv", "modeles/knn/fiche.json", "modeles/k-means/figures/groupes.html"]:
        assert attendu in contenu
    assert "### KNN" in export.rapport_markdown(resultats, "Iris", ["étape 1"])
