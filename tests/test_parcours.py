"""Parcours en étapes : exploration guidée, pages de l'application, bout en bout sur Titanic."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from mlapp import donnees, evaluation, export, graphiques, interpretation, modeles
from mlapp import pretraitement as pt
from mlapp import types_variables as tv
from mlapp.interpretation import BON, MOYEN

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["vues/accueil.py", "vues/donnees.py", "vues/exploration.py", "vues/preparation.py", "vues/modele.py",
         "vues/comparaison.py", "vues/comparer.py", "vues/export.py", "vues/tutoriels.py"]


@pytest.fixture(scope="module")
def titanic():
    df = donnees.charger_exemple("Titanic (à nettoyer)")
    return df, tv.detecter_types(df)


# ---------------------------------------------------------------- exploration
@pytest.mark.parametrize("colonnes, genre, debut", [
    (["age"], "Histogramme", "« age » va de 0,42 à 80 ; la moitié des valeurs sont sous 28."),
    (["sex"], "Barres", "65 % des lignes sont dans la catégorie « male »"),
    (["age", "fare"], "Nuage de points", "Pas de lien net entre « age » et « fare »"),
    (["fare", "pclass"], "Moyenne par catégorie",
     "« fare » est le plus élevé quand « pclass » vaut « 1 » (moyenne 84,15) et le plus bas quand il vaut « 3 » (moyenne 13,68)."),
    (["sex", "survived"], "Barres groupées", "La part de « survived » = « 0 » va de 26 %"),
])
def test_graphique_et_phrase_selon_les_types(titanic, colonnes, genre, debut):
    df, types = titanic
    assert graphiques.genre_exploration(df, colonnes, types) == genre
    assert graphiques.exploration(df, colonnes, types).data  # le graphique se construit
    assert interpretation.lire_exploration(df, colonnes, types).startswith(debut)
    assert genre in interpretation.LECTURE


def test_histogramme_sans_boite_et_moyennes_en_barres(titanic):
    df, types = titanic
    assert [trace.type for trace in graphiques.exploration(df, ["age"], types).data] == ["histogram"]
    barres = graphiques.exploration(df, ["fare", "pclass"], types).data
    assert [trace.type for trace in barres] == ["bar"] and list(barres[0].text) == ["84,15", "20,66", "13,68"]


# ------------------------------------------------------- liens entre variables
def test_force_des_liens_titanic(titanic):
    df, types = titanic
    liens = evaluation.force_des_liens(df, types, "survived").set_index("Variable")
    assert list(evaluation.force_des_liens(df, types, "survived").columns) == ["Variable", "Force du lien", "Niveau"]
    assert liens.loc["alive", "Force du lien"] == 1.0  # copie de la cible : lien parfait
    assert liens.loc["who", "Force du lien"] == pytest.approx(0.56, abs=0.01)  # V de Cramér
    assert liens.loc["sex", "Force du lien"] == pytest.approx(0.54, abs=0.01)
    assert liens.loc["pclass", "Force du lien"] == pytest.approx(0.34, abs=0.01)
    assert liens.loc["age", "Force du lien"] == pytest.approx(0.08, abs=0.01)  # rapport de corrélation η
    assert liens.loc["age", "Niveau"] == "très faible" and liens.loc["sex", "Niveau"] == "fort"
    ordre = list(liens.index)
    assert ordre.index("who") < ordre.index("sex") < ordre.index("pclass")
    assert "survived" not in ordre


def test_force_des_liens_entre_nombres_et_sans_cible():
    df = pd.DataFrame({"x": np.arange(40.0), "y": -2 * np.arange(40.0) + 1, "bruit": [0.0, 1.0] * 20})
    types = {"x": tv.NOMBRE, "y": tv.NOMBRE, "bruit": tv.NOMBRE}
    liens = evaluation.force_des_liens(df, types, "y")
    assert liens.iloc[0].tolist() == ["x", 1.0, "fort"]  # |corrélation de Pearson| = 1
    assert liens.iloc[1]["Niveau"] == "très faible"


def test_matrice_de_correlation_avec_les_categories(titanic):
    df, types = titanic
    colonnes, exclues = evaluation.donnees_correlation(df, types)
    assert {"age", "fare", "sex (male = 1)", "adult_male", "alone", "alive (yes = 1)"} <= set(colonnes.columns)
    assert set(colonnes["sex (male = 1)"].dropna()) == {0.0, 1.0}
    assert {"embarked", "who"} <= set(exclues) and "sex" not in exclues
    _, exclues = evaluation.donnees_correlation(df, types, "who")
    assert "who" not in exclues and "embarked" in exclues  # la variable à prédire n'est jamais citée
    iris = donnees.charger_exemple("Iris (classification, propre)")
    assert evaluation.donnees_correlation(iris, tv.detecter_types(iris), "target")[1] == []  # aucune phrase
    assert graphiques.correlation(colonnes).data
    assert interpretation.hors_matrice(["embarked", "who"], True) == (
        "« embarked » et « who » ne figurent pas dans la matrice (catégories à plus de deux valeurs, sans ordre) : "
        "leur lien avec la variable à prédire est mesuré dans le tableau ci-dessus.")
    ordonnee = pd.DataFrame({"taille": ["moyen", "grand", "petit"] * 5})
    colonnes, _ = evaluation.donnees_correlation(ordonnee, {"taille": tv.CATEGORIE_ORDONNEE})
    assert colonnes["taille"].tolist()[:3] == [1.0, 0.0, 2.0]  # codes dans l'ordre : grand < moyen < petit


# ------------------------------------------------------ comparaison des modèles
def test_liste_courte_des_variables():
    assert interpretation.liste_courte(["a", "b"]) == "a, b"
    assert interpretation.liste_courte([f"v{i}" for i in range(11)]) == "v0, v1, v2, v3, v4, v5, v6, v7 et 3 autres"


def test_tableau_resume_des_modeles():
    df = donnees.charger_exemple("Iris (classification, propre)")
    variables = [c for c in df.columns if c != "target"]
    resultats = {nom: modeles.entrainer(df, modeles.CLASSIFICATION, cle, {}, variables, "target", plis_cv=3)
                 for nom, cle in [("Bayes", "naive_bayes"), ("Arbre", "arbre_decision"), ("KNN", "knn")]}
    tableau = evaluation.tableau_resume(resultats)
    # Validation croisée partout : Exactitude et F1 en viennent, l'AUC vient du jeu de test.
    assert list(tableau.columns) == ["Modèle", "Exactitude", "F1", "AUC (test)", "Variables"]
    assert evaluation.phrase_resume(resultats) == "Scores moyens sur 3 essais (validation croisée)."
    scores = [resultats[nom]["cv"]["moyennes"]["Exactitude"] for nom in tableau["Modèle"]]
    assert scores == sorted(scores, reverse=True)  # du meilleur au moins bon
    premier = resultats[tableau["Modèle"].iloc[0]]
    assert tableau["F1"].iloc[0] == f"{round(100 * premier['cv']['moyennes']['F1'])} %"
    assert tableau["AUC (test)"].iloc[0] == f"{round(100 * premier['metriques']['AUC'])} %"
    assert all(v.endswith(" %") and "." not in v for v in tableau["F1"])
    # Sans validation croisée pour l'un des modèles : tout vient du jeu de test, sans phrase.
    sans_cv = {**resultats, "Bayes": modeles.entrainer(df, modeles.CLASSIFICATION, "naive_bayes", {}, variables, "target")}
    assert list(evaluation.tableau_resume(sans_cv).columns) == ["Modèle", "Exactitude", "F1", "AUC", "Variables"]
    assert evaluation.phrase_resume(sans_cv) is None
    assert tableau["Variables"].iloc[0] == ", ".join(variables)
    assert evaluation.tableau_comparatif(resultats)["Variables"].iloc[0] == ", ".join(variables)
    groupes = {"G": modeles.entrainer(df, modeles.CLUSTERING, "kmeans", {"k": 3}, variables)}
    assert list(evaluation.tableau_resume(groupes).columns) == ["Modèle", "Silhouette", "Groupes", "Variables"]


def test_tableau_resume_regression_en_validation_croisee():
    df = donnees.charger_exemple("Diabetes (régression, propre)")
    variables = [c for c in df.columns if c != "target"]
    resultats = {nom: modeles.entrainer(df, modeles.REGRESSION, cle, {}, variables, "target", plis_cv=5)
                 for nom, cle in [("Linéaire", "reg_lin_multiple"), ("Arbre", "arbre_decision")]}
    tableau = evaluation.tableau_resume(resultats)
    assert list(tableau.columns) == ["Modèle", "R²", "MAE", "RMSE", "Variables"]
    assert evaluation.phrase_resume(resultats) == "Scores moyens sur 5 essais (validation croisée)."
    lineaire = tableau.set_index("Modèle").loc["Linéaire"]
    moyennes = resultats["Linéaire"]["cv"]["moyennes"]
    assert lineaire["MAE"] == f"{moyennes['MAE']:.2f}".replace(".", ",")
    assert lineaire["RMSE"] == f"{moyennes['RMSE']:.2f}".replace(".", ",")


def test_figure_html_lisible_sans_internet(titanic):
    df, types = titanic
    html = export.figure_en_html(graphiques.exploration(df, ["age"], types))
    assert b'<script src="http' not in html and len(html) > 1_000_000  # plotly.js est dans le fichier


# ------------------------------------------------------------------ bout en bout
def test_titanic_de_bout_en_bout(titanic):
    df, types = titanic
    prepare, _ = pt.appliquer_recommandations(df, types, [r for r in pt.diagnostiquer(df, types, "survived")
                                                          if r.cochee_par_defaut])
    variables = [c for c in prepare.columns if c != "survived"]
    r = modeles.entrainer(prepare, modeles.CLASSIFICATION, "reg_logistique", {}, variables, "survived")
    avis = interpretation.interpreter(r)
    assert avis["niveau"] in (BON, MOYEN)
    assert not any("reproduit la variable à prédire" in a for a in avis["alertes"])


# --------------------------------------------------------------------- pages
def _pages_sans_exception(at, etiquette):
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, (etiquette, page, [e.value for e in at.exception])


def _bouton(at, libelle):
    return next(b for b in at.button if b.label == libelle)


def _progression(at):
    return [m.value for m in at.sidebar.markdown if m.value.startswith((":green[", ":gray["))]


def test_chaque_page_se_charge_avec_et_sans_donnees():
    at = AppTest.from_file(APP, default_timeout=180).run()
    _pages_sans_exception(at, "sans données")
    assert _progression(at) == [":gray[:material/radio_button_unchecked: Données chargées]", ":gray[:material/radio_button_unchecked: Données prêtes]", ":gray[:material/radio_button_unchecked: Au moins un modèle entraîné]"]

    at.switch_page("vues/accueil.py").run()
    at.selectbox[0].set_value("Titanic (à nettoyer)")
    _bouton(at, "Charger ce jeu d'exemple").click().run()
    assert at.session_state.nom_dataset == "Titanic (à nettoyer)"
    _pages_sans_exception(at, "Titanic brut")
    assert _progression(at)[:2] == [":green[:material/check_circle:] Données chargées", ":gray[:material/radio_button_unchecked: Données prêtes]"]

    at.switch_page("vues/exploration.py").run()
    at.multiselect[0].set_value(["sex", "fare"]).run()
    assert not at.exception and any("« fare » est le plus élevé" in i.value for i in at.info)

    at.switch_page("vues/preparation.py").run()
    _bouton(at, "Préparer mes données").click().run()
    assert any("Vos données ont été préparées" in m.value for m in at.success)
    assert ":green[:material/check_circle:] Données prêtes" in _progression(at)
    at.switch_page("vues/modele.py").run()
    _bouton(at, "Entraîner").click().run()
    assert at.session_state.resultats
    _pages_sans_exception(at, "avec un modèle")
    assert _progression(at) == [":green[:material/check_circle:] Données chargées", ":green[:material/check_circle:] Données prêtes", ":green[:material/check_circle:] Au moins un modèle entraîné"]


@pytest.mark.parametrize("nom", list(donnees.EXEMPLES))
def test_chaque_page_se_charge_sur_chaque_jeu_d_exemple(nom):
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox[0].set_value(nom)
    _bouton(at, "Charger ce jeu d'exemple").click().run()
    _pages_sans_exception(at, nom)
    at.switch_page("vues/exploration.py").run()  # la variable à prédire n'est pas citée sous la matrice
    cible = at.session_state.cible
    assert not any(f"« {cible} » ne figure" in c.value or f"« {cible} » et" in c.value for c in at.caption)
    at.session_state.cible = None  # sans variable à prédire : un message remplace le tableau des liens
    at.switch_page("vues/exploration.py").run()
    assert not at.exception
    assert any(i.value.startswith("Choisissez une variable à prédire") for i in at.info)


# ------------------------------------------- corrections indispensables / conseillées
@pytest.mark.parametrize("nom, pret", [("Iris (classification, propre)", True), ("Wine (classification / clustering, propre)", True),
                                       ("Diabetes (régression, propre)", True), ("California Housing (régression, propre)", True),
                                       ("Titanic (à nettoyer)", False)])
def test_donnees_pretes_des_le_chargement(nom, pret):
    df = donnees.charger_exemple(nom)
    recommandations = pt.diagnostiquer(df, tv.detecter_types(df), donnees.EXEMPLES[nom]["cible"])
    assert (not pt.indispensables(recommandations)) == pret
    if pret and recommandations:  # il peut rester des corrections conseillées (valeurs extrêmes, doublons)
        assert {r.code for r in recommandations} <= pt.CODES_CONSEILLES


# ---------------------------------------------------------------- archive ZIP
def test_archive_avec_une_seule_copie_de_plotly():
    import io
    import zipfile
    from plotly.offline import get_plotlyjs

    df = donnees.charger_exemple("Iris (classification, propre)")
    variables = [c for c in df.columns if c != "target"]
    r = modeles.entrainer(df, modeles.CLASSIFICATION, "knn", {}, variables, "target")
    contenu = export.archive_complete({"KNN": r}, df, "Iris", [], {"KNN": graphiques.figures_resultat(r)}, en_image=False)
    archive = zipfile.ZipFile(io.BytesIO(contenu))
    signature = get_plotlyjs()[:300].encode("utf-8")
    copies = [n for n in archive.namelist() if signature in archive.read(n)]
    assert copies == ["plotly.min.js"]
    figures = [n for n in archive.namelist() if n.startswith("modeles/knn/figures/")]
    assert figures
    for nom in figures:
        html = archive.read(nom)
        assert len(html) < 200_000 and b'src="../../../plotly.min.js"' in html


def test_figures_en_png():
    import io
    import zipfile

    if not export.images_disponibles():
        pytest.skip("export en image indisponible (kaleido ou Google Chrome absent)")
    df = donnees.charger_exemple("Iris (classification, propre)")
    variables = [c for c in df.columns if c != "target"]
    r = modeles.entrainer(df, modeles.CLASSIFICATION, "knn", {}, variables, "target")
    figures = graphiques.figures_resultat(r)
    image = export.figure_en_png(next(iter(figures.values())))
    assert image.startswith(b"\x89PNG")
    archive = zipfile.ZipFile(io.BytesIO(export.archive_complete({"KNN": r}, df, "Iris", [], {"KNN": figures})))
    noms = [n for n in archive.namelist() if n.startswith("modeles/knn/figures/")]
    assert len(noms) == len(figures) and all(n.endswith(".png") for n in noms)
    assert "plotly.min.js" not in archive.namelist()
