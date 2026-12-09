"""Parcours en étapes : exploration guidée, pages de l'application, bout en bout sur Titanic."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mlapp import donnees, export, graphiques, interpretation, modeles
from mlapp import pretraitement as pt
from mlapp import types_variables as tv
from mlapp.interpretation import BON, MOYEN

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["vues/accueil.py", "vues/donnees.py", "vues/exploration.py", "vues/preparation.py", "vues/modele.py",
         "vues/comparaison.py", "vues/export.py", "vues/tutoriels.py"]


@pytest.fixture(scope="module")
def titanic():
    df = donnees.charger_exemple("Titanic (à nettoyer)")
    return df, tv.detecter_types(df)


# ---------------------------------------------------------------- exploration
@pytest.mark.parametrize("colonnes, genre, debut", [
    (["age"], "Histogramme", "« age » va de 0,42 à 80 ; la moitié des valeurs sont sous 28."),
    (["sex"], "Barres", "65 % des lignes sont dans la catégorie « male »"),
    (["age", "fare"], "Nuage de points", "Pas de lien net entre « age » et « fare »"),
    (["fare", "pclass"], "Boîtes par catégorie", "« fare » est le plus élevé quand « pclass » vaut « 1 »"),
    (["sex", "survived"], "Barres groupées", "La part de « survived » = « 0 » va de 26 %"),
])
def test_graphique_et_phrase_selon_les_types(titanic, colonnes, genre, debut):
    df, types = titanic
    assert graphiques.genre_exploration(df, colonnes, types) == genre
    assert graphiques.exploration(df, colonnes, types).data  # le graphique se construit
    assert interpretation.lire_exploration(df, colonnes, types).startswith(debut)
    assert genre in interpretation.LECTURE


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
    return [m.value for m in at.sidebar.markdown if m.value.startswith(("✅", ":gray["))]


def test_chaque_page_se_charge_avec_et_sans_donnees():
    at = AppTest.from_file(APP, default_timeout=180).run()
    _pages_sans_exception(at, "sans données")
    assert _progression(at) == [":gray[○ Données chargées]", ":gray[○ Données prêtes]", ":gray[○ Au moins un modèle entraîné]"]

    at.switch_page("vues/accueil.py").run()
    at.selectbox[0].set_value("Titanic (à nettoyer)")
    _bouton(at, "Charger ce jeu d'exemple").click().run()
    assert at.session_state.nom_dataset == "Titanic (à nettoyer)"
    _pages_sans_exception(at, "Titanic brut")
    assert _progression(at)[:2] == ["✅ Données chargées", ":gray[○ Données prêtes]"]

    at.switch_page("vues/exploration.py").run()
    at.multiselect[0].set_value(["sex", "fare"]).run()
    assert not at.exception and any("« fare » est le plus élevé" in i.value for i in at.info)

    at.switch_page("vues/preparation.py").run()
    _bouton(at, "Préparer mes données").click().run()
    assert any("Vos données ont été préparées" in m.value for m in at.success)
    assert "✅ Données prêtes" in _progression(at)
    at.switch_page("vues/modele.py").run()
    _bouton(at, "Entraîner").click().run()
    assert at.session_state.resultats
    _pages_sans_exception(at, "avec un modèle")
    assert _progression(at) == ["✅ Données chargées", "✅ Données prêtes", "✅ Au moins un modèle entraîné"]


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
    contenu = export.archive_complete({"KNN": r}, df, "Iris", [], {"KNN": graphiques.figures_resultat(r)})
    archive = zipfile.ZipFile(io.BytesIO(contenu))
    signature = get_plotlyjs()[:300].encode("utf-8")
    copies = [n for n in archive.namelist() if signature in archive.read(n)]
    assert copies == ["plotly.min.js"]
    figures = [n for n in archive.namelist() if n.startswith("modeles/knn/figures/")]
    assert figures
    for nom in figures:
        html = archive.read(nom)
        assert len(html) < 200_000 and b'src="../../../plotly.min.js"' in html
