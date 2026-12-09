"""Modélisation guidée (tâche déduite, algorithmes filtrés) et résultats expliqués."""

import numpy as np
import pandas as pd
import pytest

from mlapp import donnees, interpretation, modeles
from mlapp import pretraitement as pt
from mlapp import types_variables as tv
from mlapp.interpretation import BON, FAIBLE, MOYEN
from mlapp.modeles import CLASSIFICATION, CLUSTERING, REGRESSION


# ------------------------------------------------------- tâche et algorithmes
@pytest.mark.parametrize("nom, tache", [("Iris (classification, propre)", CLASSIFICATION),
                                        ("Diabetes (régression, propre)", REGRESSION)])
def test_tache_deduite_du_type_de_la_cible(nom, tache):
    df = donnees.charger_exemple(nom)
    assert modeles.tache_pour_type(tv.detecter_type(df["target"])) == tache


def test_filtrage_des_algorithmes():
    cles = lambda *args: [a.cle for a in modeles.algorithmes_adaptes(*args)]
    assert "reg_lin_simple" not in cles(REGRESSION, 2, 100)
    assert "reg_lin_simple" in cles(REGRESSION, 1, 100)
    assert "reg_polynomiale" not in cles(REGRESSION, 11, 100)
    californie = donnees.charger_exemple("California Housing (régression, propre)")
    assert len(californie) == 20640
    assert "svm" not in cles(REGRESSION, californie.shape[1] - 1, len(californie))
    assert "svm" in cles(CLASSIFICATION, 4, 150)
    assert all(a.quand_utiliser for a in modeles.CATALOGUE.values())


def test_trouver_le_meilleur_modele():
    df = donnees.charger_exemple("Iris (classification, propre)")
    variables = [c for c in df.columns if c != "target"]
    classement, erreurs = modeles.trouver_meilleur(df, CLASSIFICATION, variables, "target")
    assert not erreurs and len(classement) == len(modeles.algorithmes_adaptes(CLASSIFICATION, 4, 150))
    assert all(r["cv"]["plis"] == 5 for r in classement)  # 150 lignes : classement sur la validation croisée
    scores = [r["cv"]["moyennes"]["Exactitude"] for r in classement]
    assert scores == sorted(scores, reverse=True)


# ------------------------------------------------------------ interprétation
def _classification(exactitude, y_train=None, train=None):
    y_train = [0] * 60 + [1] * 40 if y_train is None else y_train
    return {"tache": CLASSIFICATION, "cible": "survie", "classes": ["non", "oui"],
            "y_train": pd.Series(y_train), "y_test": pd.Series([0] * 6 + [1] * 4),  # référence naïve : 60 %
            "metriques": {"Exactitude": exactitude}, "metriques_train": {"Exactitude": train or exactitude}}


@pytest.mark.parametrize("exactitude, niveau", [(0.8, BON), (0.7, MOYEN), (0.62, FAIBLE)])
def test_interpretation_classification(exactitude, niveau):
    avis = interpretation.interpreter(_classification(exactitude))
    assert avis["niveau"] == niveau
    assert avis["phrases"][0] == f"Le modèle prédit correctement {round(exactitude * 100)} % des cas du jeu de test."
    assert "on obtiendrait 60 %" in avis["phrases"][1]
    assert avis["alertes"] == []


@pytest.mark.parametrize("r2, niveau", [(0.8, BON), (0.5, MOYEN), (0.1, FAIBLE)])
def test_interpretation_regression(r2, niveau):
    r = {"tache": REGRESSION, "cible": "prix", "metriques": {"R²": r2, "MAE": 0.35}, "metriques_train": {"R²": r2}}
    avis = interpretation.interpreter(r)
    assert avis["niveau"] == niveau
    assert avis["phrases"] == [f"Le modèle explique {round(r2 * 100)} % des variations de « prix ».",
                               "En moyenne, il se trompe de 0,35 (dans l'unité de « prix »)."]


@pytest.mark.parametrize("silhouette, niveau", [(0.6, BON), (0.3, MOYEN), (0.1, FAIBLE)])
def test_interpretation_groupes(silhouette, niveau):
    r = {"tache": CLUSTERING, "etiquettes": np.array([0] * 30 + [1] * 10), "metriques": {"Silhouette": silhouette}}
    avis = interpretation.interpreter(r)
    assert avis["niveau"] == niveau
    assert "groupe 0 : 30 lignes (75 %)" in avis["phrases"][-1]


def test_alerte_sur_apprentissage():
    rng = np.random.default_rng(0)  # aucune relation : l'arbre ne peut qu'apprendre par cœur
    df = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"]).assign(y=rng.integers(0, 2, 300))
    r = modeles.entrainer(df, CLASSIFICATION, "arbre_decision", {}, ["a", "b", "c"], "y")
    assert any(a.startswith("Le modèle apprend par cœur") for a in interpretation.interpreter(r)["alertes"])


def test_pas_d_alerte_par_cœur_pour_random_forest():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"]).assign(y=rng.integers(0, 2, 300))
    r = modeles.entrainer(df, CLASSIFICATION, "foret_aleatoire", {}, ["a", "b", "c"], "y")
    assert r["metriques_train"]["Exactitude"] - r["metriques"]["Exactitude"] > 0.10
    assert not any(a.startswith("Le modèle apprend par cœur") for a in interpretation.interpreter(r)["alertes"])


def test_pas_d_alerte_fuite_pour_un_score_parfait_mais_honnete():
    df = donnees.charger_exemple("Wine (classification / clustering, propre)")
    variables = [c for c in df.columns if c != "target"]
    r = modeles.entrainer(df, CLASSIFICATION, "foret_aleatoire", {}, variables, "target")
    assert r["metriques"]["Exactitude"] == 1.0
    assert not any("reproduit la variable à prédire" in a for a in interpretation.interpreter(r)["alertes"])


def test_alerte_fuite_titanic_sans_preparation():
    df = donnees.charger_exemple("Titanic (à nettoyer)")
    df, _ = pt.encoder(df, ["alive"], "onehot")  # alive gardé, simplement mis en 0/1 pour l'algorithme
    r = modeles.entrainer(df, CLASSIFICATION, "arbre_decision", {},
                          ["pclass", "sibsp", "parch", "fare", "alive_yes"], "survived")
    alertes = interpretation.interpreter(r)["alertes"]
    assert alertes == ["« alive_yes » reproduit la variable à prédire : le résultat est faussé. "
                       "Retirez-la dans la page Préparation."]


def test_alerte_classes_desequilibrees():
    avis = interpretation.interpreter(_classification(0.8, y_train=[0] * 95 + [1] * 5))
    assert any("« oui » ne représente que" in a for a in avis["alertes"])


def test_niveau_sur_le_gain_relatif_classes_desequilibrees():
    # 95 % / 5 % : la réponse « toujours la plus fréquente » fait 95 % ; un modèle parfait parcourt tout le chemin.
    r = {"tache": CLASSIFICATION, "cible": "fraude", "classes": ["non", "oui"],
         "y_train": pd.Series([0] * 95 + [1] * 5), "y_test": pd.Series([0] * 19 + [1]),
         "metriques": {"Exactitude": 1.0}, "metriques_train": {"Exactitude": 1.0}}
    avis = interpretation.interpreter(r)
    assert avis["niveau"] == BON
    assert avis["phrases"][2] == "Le modèle fait nettement mieux que cette réponse au hasard."


def test_reseau_de_neurones_finit_d_apprendre_par_defaut():
    algo = modeles.CATALOGUE["reseau_neurones"]
    assert modeles.parametres_par_defaut(algo)["max_iter"] == 500
    for nom, tache in [("Diabetes (régression, propre)", REGRESSION), ("Iris (classification, propre)", CLASSIFICATION)]:
        df = donnees.charger_exemple(nom)
        r = modeles.entrainer(df, tache, "reseau_neurones", modeles.parametres_par_defaut(algo),
                              [c for c in df.columns if c != "target"], "target")
        reseau = modeles.modele_final(r)
        reseau = getattr(reseau, "regressor_", reseau)
        # Arrêt anticipé avec assez de lignes (Diabetes : 353 d'entraînement), pas sur un petit jeu (Iris : 120).
        assert reseau.early_stopping == (tache == REGRESSION)
        assert reseau.n_iter_ < 500
        assert not r["non_converge"]
        assert not any("fini d'apprendre" in a for a in interpretation.interpreter(r)["alertes"])
