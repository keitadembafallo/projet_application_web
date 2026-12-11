"""Cas limites relevés par l'audit : chaque test échouait avant la correction qu'il accompagne."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from mlapp import donnees, evaluation, export, graphiques, interpretation, modeles
from mlapp import pretraitement as pt
from mlapp import types_variables as tv
from mlapp.donnees import ErreurDonnees
from mlapp.modeles import CLASSIFICATION, CLUSTERING, REGRESSION

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _aleatoire(n, colonnes="abc", graine=0):
    return pd.DataFrame(np.random.default_rng(graine).normal(size=(n, len(colonnes))), columns=list(colonnes))


def _second_diagnostic(df, types, cible):
    """Diagnostic des données après « Préparer mes données »."""
    prepare, _ = pt.appliquer_recommandations(df, types, [r for r in pt.diagnostiquer(df, types, cible) if r.cochee_par_defaut])
    return pt.diagnostiquer(prepare, {c: types.get(c) or tv.detecter_type(prepare[c]) for c in prepare.columns}, cible)


# ------------------------------------------------------------------- import
def test_csv_d_une_seule_colonne_de_texte():
    # Le séparateur était cherché parmi tous les caractères : « alice » était coupé sur une lettre.
    df = donnees.lire_fichier("f.csv", b"nom\nalice\nbob\ncarl\n")
    assert list(df.columns) == ["nom"] and df["nom"].tolist() == ["alice", "bob", "carl"]


def test_csv_avec_une_ligne_trop_longue_refuse_en_francais():
    with pytest.raises(ErreurDonnees, match="même nombre de valeurs"):  # au lieu de données décalées sans prévenir
        donnees.lire_fichier("f.csv", b"a,b\n1,2\n3,4,5,6\n7,8\n")
    with pytest.raises(ErreurDonnees, match="même nombre de valeurs"):  # au lieu de « Expected 2 fields… »
        donnees.lire_fichier("f.csv", b"a;b\n1;2\n3;4;5\n7;8\n")


def test_csv_excel_francais_virgule_decimale_et_euro():
    contenu = "prix;devise\n1,5;€\n2,25;€\n3;€\n".encode("cp1252")
    df = donnees.lire_fichier("f.csv", contenu)
    assert df["prix"].tolist() == [1.5, 2.25, 3.0]
    assert df["devise"].tolist() == ["€"] * 3


def test_colonne_sans_nom_et_valeurs_infinies():
    df = donnees.lire_fichier("f.csv", b",a,b\n0,1,inf\n1,3,4\n")
    assert list(df.columns) == ["colonne_1", "a", "b"]
    assert df["b"].isna().tolist() == [True, False]  # une valeur infinie compte comme manquante


def test_json_imbrique_et_dates():
    lignes = [{"a": i, "b": {"c": i}, "date": f"2020-01-{i + 1:02d}"} for i in range(25)]
    df = donnees.lire_fichier("f.json", json.dumps(lignes).encode())
    types = tv.detecter_types(df)  # plantait : « unhashable type: 'dict' »
    assert types["date"] != tv.NOMBRE and pt.diagnostiquer(df, types, "a") is not None
    assert tv.detecter_type(pd.Series(pd.date_range("2020-01-01", periods=10))) == tv.CATEGORIE


@pytest.mark.parametrize("nom, contenu, attendu", [
    ("f.xls", b"\xd0\xcf\x11\xe0abime", "abîmé"),
    ("f.xlsx", b"pas un classeur", "abîmé"),
])
def test_fichier_illisible_message_en_francais(nom, contenu, attendu):
    with pytest.raises(ErreurDonnees, match=attendu) as erreur:
        donnees.lire_fichier(nom, contenu)
    assert "engine" not in str(erreur.value) and "zip" not in str(erreur.value).lower()


def test_telechargement_impossible_en_francais():
    with pytest.raises(ErreurDonnees, match="vérifiez l'adresse") as erreur:
        donnees.charger_url("http://127.0.0.1:9/donnees.csv")
    assert "refused" not in str(erreur.value).lower() and "errno" not in str(erreur.value).lower()


def test_generation_trop_de_classes_pour_les_variables():
    with pytest.raises(ErreurDonnees, match="au plus 4 classes"):  # au lieu d'un message anglais de scikit-learn
        donnees.generer_synthetique("Classification", 300, 2, 8, 0.1, 1)
    assert donnees.generer_synthetique("Classification", 300, 3, 8, 0.1, 1)["cible"].nunique() == 8


def test_message_d_erreur_jamais_en_anglais():
    assert donnees.texte_erreur(ValueError("Input X contains NaN."), "message clair") == "message clair"
    assert donnees.texte_erreur(ErreurDonnees("Déjà clair."), "autre") == "Déjà clair."


# -------------------------------------------------------------- préparation
def test_cible_entierement_vide():
    df = pd.DataFrame({"x": np.arange(50.0), "t": ["a", "b"] * 25, "y": [np.nan] * 50})
    recommandations = pt.diagnostiquer(df, {"x": tv.NOMBRE, "t": tv.CATEGORIE, "y": tv.NOMBRE}, "y")  # plantait
    assert recommandations[0].message.startswith("« y » n'a aucune valeur")
    with pytest.raises(ErreurDonnees, match="toutes les lignes"):
        pt.appliquer_recommandations(df, {}, recommandations)


def test_preparation_qui_retirerait_toutes_les_colonnes():
    df = pd.DataFrame({"numero": range(30), "k": [1] * 30})
    with pytest.raises(ErreurDonnees, match="toutes les colonnes"):  # disait « toutes les lignes »
        pt.appliquer_recommandations(df, {}, pt.diagnostiquer(df, tv.detecter_types(df)))


def test_colonne_vide_annoncee_comme_vide():
    df = pd.DataFrame({"t": [np.nan] * 40, "x": np.arange(40.0), "y": [0, 1] * 20})
    retirees = {r.colonne: r.message for r in pt.diagnostiquer(df, {"t": tv.NOMBRE}, "y") if r.action == "supprimer_colonnes"}
    assert retirees["t"] == "« t » est vide : elle n'apporte aucune information."


def test_colonne_constante_apres_retrait_de_lignes():
    # « k » ne varie que sur les 3 lignes retirées pour les valeurs manquantes de « m ».
    df = pd.DataFrame({"x": np.random.default_rng(1).normal(size=100), "k": [9] * 3 + [5] * 97,
                       "m": [np.nan] * 3 + list(np.random.default_rng(2).normal(size=97)), "y": [0, 1] * 50})
    assert pt.indispensables(_second_diagnostic(df, tv.detecter_types(df), "y")) == []
    assert "k" in {r.colonne for r in pt.diagnostiquer(df, tv.detecter_types(df), "y") if r.code == "constante"}


def test_fuite_creee_par_l_encodage():
    # Le groupe « zz » est exactement « y = 1 » : la colonne 0/1 « res_zz » recopie la variable à prédire.
    df = pd.DataFrame({"x": np.random.default_rng(1).normal(size=90), "y": [0] * 45 + [1] * 45,
                       "res": ["aa"] * 20 + ["ab"] * 25 + ["zz"] * 45})
    types = tv.detecter_types(df)
    assert ("fuite", "res_zz") in {(r.code, r.colonne) for r in pt.diagnostiquer(df, types, "y")}
    assert pt.indispensables(_second_diagnostic(df, types, "y")) == []


def test_valeurs_completees_memorisees_pour_la_page_modele():
    df = donnees.charger_exemple("Titanic (à nettoyer)")
    types = tv.detecter_types(df)
    prepare, _ = pt.appliquer_recommandations(df, types, [r for r in pt.diagnostiquer(df, types, "survived") if r.cochee_par_defaut])
    assert {"age", "fare"} <= set(prepare.attrs["valeurs_modifiees"])  # médiane, plafonnement
    assert "survived" not in prepare.attrs["valeurs_modifiees"]


# ------------------------------------------------------------------ modèles
def test_svm_avec_une_classe_rare():
    df = _aleatoire(60).assign(y=["A"] * 28 + ["B"] * 30 + ["C"] * 2)  # « C » : 2 exemples, la calibration en voulait 3
    for plis in (0, 5):
        r = modeles.entrainer(df, CLASSIFICATION, "svm", {}, list("abc"), "y", plis_cv=plis)
        assert graphiques.figures_resultat(r)
    sans_calibration = modeles.creer_estimateur("svm", CLASSIFICATION, {}, plis_calibration=1)
    assert not hasattr(sans_calibration, "predict_proba")  # une classe d'un seul exemple d'entraînement
    assert modeles.creer_estimateur("svm", CLASSIFICATION, {}, plis_calibration=2).cv == 2


def test_classe_d_un_seul_exemple_refusee_clairement():
    df = _aleatoire(60).assign(y=["A"] * 30 + ["B"] * 29 + ["C"])
    with pytest.raises(ErreurDonnees, match="« C » de « y » n'apparaît que sur une ligne"):
        modeles.entrainer(df, CLASSIFICATION, "arbre_decision", {}, list("abc"), "y")
    with pytest.raises(ErreurDonnees, match="n'apparaît que sur une ligne"):  # un seul message, avant tout essai
        modeles.trouver_meilleur(df, CLASSIFICATION, list("abc"), "y")


def test_classe_absente_du_jeu_d_entrainement():
    # 5 classes de 2 lignes, 2 lignes de test : le découpage ne peut pas garder chaque classe des deux côtés.
    df = _aleatoire(10, "ab").assign(y=list("AABBCCDDEE"))
    absente = 0
    for graine in range(30):
        r = modeles.entrainer(df, CLASSIFICATION, "reg_logistique", {}, ["a", "b"], "y", graine=graine)
        absente += r["y_train"].nunique() < 5
        assert r["y_proba"].shape[1] == 5
        assert graphiques.figures_resultat(r)  # la courbe ROC plantait (IndexError)
    assert absente


def test_reglages_impossibles_refuses_en_francais():
    df = _aleatoire(60).assign(y=["A", "B"] * 30)
    with pytest.raises(ErreurDonnees, match="voisins k"):
        modeles.entrainer(df, CLASSIFICATION, "knn", {"k": 100}, list("abc"), "y")
    with pytest.raises(ErreurDonnees, match="groupes demandés"):
        modeles.entrainer(df.head(5), CLUSTERING, "kmeans", {"k": 8}, list("abc"))
    regression = _aleatoire(50, "abcdefghij").assign(y=np.arange(50.0))
    with pytest.raises(ErreurDonnees, match="3002 termes"):
        modeles.entrainer(regression, REGRESSION, "reg_polynomiale", {"degre": 5}, list("abcdefghij"), "y")


def test_validation_croisee_sans_score_impossible():
    df = pd.DataFrame({"x": np.arange(12.0), "y": np.arange(12.0) * 2 + np.random.default_rng(0).normal(size=12)})
    cv = modeles.entrainer(df, REGRESSION, "reg_lin_multiple", {}, ["x"], "y", plis_cv=10)["cv"]
    assert cv["plis"] == 6 and not np.isnan(cv["moyennes"]["R²"])  # une ligne par pli donnait un R² « nan »
    assert evaluation.plis_effectifs(pd.Series([0, 1] * 10), CLASSIFICATION, 10) == 10


def test_alerte_quand_l_apprentissage_n_est_pas_fini():
    df = donnees.charger_exemple("Iris (classification, propre)")
    variables = [c for c in df.columns if c != "target"]
    r = modeles.entrainer(df, CLASSIFICATION, "reseau_neurones", {"max_iter": 50}, variables, "target")
    assert r["non_converge"]
    assert any("avant d'avoir fini d'apprendre" in a for a in interpretation.interpreter(r)["alertes"])
    assert not modeles.entrainer(df, CLASSIFICATION, "arbre_decision", {}, variables, "target")["non_converge"]


# ------------------------------------------------------ exploration, export
def test_phrases_d_exploration_avec_une_seule_categorie():
    df = pd.DataFrame({"g": ["a"] * 10, "v": np.arange(10.0), "h": ["u"] * 10, "k": list("abababcbab")})
    types = {"g": tv.CATEGORIE, "v": tv.NOMBRE, "h": tv.CATEGORIE, "k": tv.CATEGORIE}
    assert interpretation.lire_exploration(df, ["v", "g"], types) == \
        "Toutes les lignes ont « g » = « a » : « v » y vaut 4,5 en moyenne."
    assert interpretation.lire_exploration(df, ["k", "h"], types) == "Toutes les lignes ont « h » = « u »."


def test_acp_impossible_sans_lignes_completes():
    df = _aleatoire(20).assign(c=np.nan)
    assert graphiques.projection_acp(df, ["a", "b", "c"]) is not None  # la colonne vide est laissée de côté
    assert graphiques.projection_acp(df, ["a", "c"]) is None


def test_noms_de_fichiers_et_archive_sans_collision():
    assert export.nom_fichier("Forêt aléatoire — ça marche") == "foret_aleatoire_ca_marche"
    df = donnees.charger_exemple("Iris (classification, propre)")
    r = modeles.entrainer(df, CLASSIFICATION, "knn", {}, [c for c in df.columns if c != "target"], "target")
    noms = zipfile.ZipFile(io.BytesIO(export.archive_complete({"KNN": r, "knn": r}, df, "Iris", [], {}, en_image=False))).namelist()
    assert {"modeles/knn/modele.joblib", "modeles/knn_2/modele.joblib"} <= set(noms)


# ------------------------------------------------------------ état de session
def _bouton(at, libelle):
    return next(b for b in at.button if b.label == libelle)


def _charger(nom):
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.selectbox[0].set_value(nom)
    _bouton(at, "Charger ce jeu d'exemple").click().run()
    return at


def test_recherche_du_meilleur_modele_jamais_perimee():
    at = _charger("Iris perturbé (à nettoyer)")
    at.switch_page("vues/preparation.py").run()
    _bouton(at, "Préparer mes données").click().run()
    at.switch_page("vues/comparaison.py").run()
    _bouton(at, "Trouver le meilleur modèle").click().run()
    assert any(h.value.startswith("Meilleure méthode") for h in at.subheader)
    at.switch_page("vues/preparation.py").run()
    _bouton(at, "Annuler la dernière opération").click().run()
    at.switch_page("vues/comparaison.py").run()
    assert not at.exception
    assert not any(h.value.startswith("Meilleure méthode") for h in at.subheader)  # calculée sur d'autres données


def test_type_nombre_oublie_quand_la_colonne_redevient_du_texte():
    at = _charger("Titanic (à nettoyer)")
    s = at.session_state
    # Ce que fait la page Données quand on choisit « Nombre » pour « sex » : conversion, avec annulation possible.
    converti = s.df.copy()
    converti["sex"] = pd.to_numeric(converti["sex"], errors="coerce")
    s.pile, s.df, s.historique = [s.df], converti, ["Conversion en nombre : sex"]
    s.types = {**s.types, "sex": tv.NOMBRE}
    s.version += 1
    at.switch_page("vues/exploration.py").run()
    assert not at.exception  # l'ACP plantait sur la colonne entièrement vide
    at.switch_page("vues/preparation.py").run()
    _bouton(at, "Annuler la dernière opération").click().run()
    assert at.session_state.types["sex"] == tv.CATEGORIE
    at.switch_page("vues/exploration.py").run()
    at.multiselect[0].set_value(["sex"]).run()
    assert not at.exception  # « bad operand type for abs(): 'str' »


def _coude_affiche(at):
    return any(c.value.startswith("Retenez le nombre de groupes") for c in at.caption)


def test_progression_coude_et_archive_lies_aux_donnees_courantes():
    at = _charger("Iris (classification, propre)")
    at.switch_page("vues/modele.py").run()
    _bouton(at, "Entraîner").click().run()
    at.segmented_control[0].set_value("Trouver des groupes").run()
    next(r for r in at.radio if r.label == "Nombre de groupes").set_value("Je choisis").run()
    _bouton(at, "Méthode du coude").click().run()
    assert _coude_affiche(at)
    at.switch_page("vues/export.py").run()
    _bouton(at, "Préparer l'archive complète").click().run()
    assert any(b.label == "Télécharger l'archive ZIP" for b in at.get("download_button"))

    at.switch_page("vues/accueil.py").run()
    at.selectbox[0].set_value("Wine (classification / clustering, propre)")
    _bouton(at, "Charger ce jeu d'exemple").click().run()
    progression = [m.value for m in at.sidebar.markdown if m.value.startswith((":green[", ":gray["))]
    assert progression[-1] == ":gray[:material/radio_button_unchecked: Au moins un modèle entraîné]"
    assert at.session_state.resultats == {}  # les modèles d'Iris sont effacés : pas de confusion avec Wine
    at.switch_page("vues/modele.py").run()
    at.segmented_control[0].set_value("Trouver des groupes").run()
    next(r for r in at.radio if r.label == "Nombre de groupes").set_value("Je choisis").run()
    assert not _coude_affiche(at)  # le coude d'Iris n'est plus affiché
    at.switch_page("vues/export.py").run()
    assert not any(b.label == "Télécharger l'archive ZIP" for b in at.get("download_button"))


# ------------------------------------------------ nombre de groupes automatique
def test_nombre_de_groupes_choisi_par_la_silhouette():
    df = donnees.charger_exemple("Wine (classification / clustering, propre)")
    variables = [c for c in df.columns if c != "target"]
    r = modeles.entrainer(df, CLUSTERING, "kmeans", {"k": modeles.K_AUTO}, variables)
    choix = r["choix_k"]
    tableau = choix["tableau"]
    assert list(tableau["k"]) == list(range(2, 11))
    assert choix["k"] == int(tableau.loc[tableau["Silhouette"].idxmax(), "k"]) == r["params"]["k"] == 3
    assert r["metriques"]["Groupes"] == 3 and choix["k_coude"] == 3
    assert interpretation.interpreter(r)["phrases"][0].startswith("**3 groupes retenus automatiquement.**")
    assert "Nombre de groupes" in graphiques.figures_resultat(r) and "Nombre de groupes" in interpretation.LECTURE


def test_coude_sur_une_courbe_nette():
    tableau = pd.DataFrame({"k": [2, 3, 4, 5, 6], "Inertie": [400.0, 100.0, 90.0, 82.0, 76.0], "Silhouette": [0.4, 0.7, 0.5, 0.4, 0.3]})
    assert evaluation.k_du_coude(tableau) == 3
    assert evaluation.choisir_k(tableau)["k"] == 3
    assert evaluation.k_du_coude(tableau.head(2)) is None


def test_nombre_de_groupes_auto_sur_tres_peu_de_lignes():
    df = pd.DataFrame({"a": [0.0, 0.1, 5.0, 5.1], "b": [0.0, 0.2, 5.0, 5.2]})
    r = modeles.entrainer(df, CLUSTERING, "kmeans", {"k": modeles.K_AUTO}, ["a", "b"])
    assert r["params"]["k"] in (2, 3)


# ------------------------------------------------ variables choisies automatiquement
def _diabete():
    df = donnees.charger_exemple("Diabetes (régression, propre)")
    return df, [c for c in df.columns if c != "target"]


@pytest.mark.parametrize("cle, regle", [("reg_lin_simple", modeles.CORRELATION), ("arbre_decision", modeles.TOUTES),
                                        ("reseau_neurones", modeles.INFORMATION), ("reg_lin_multiple", modeles.PAS_A_PAS)])
def test_regle_de_selection_par_methode(cle, regle):
    df, variables = _diabete()
    r = modeles.entrainer(df, REGRESSION, cle, {}, variables, "target", selection_auto=True)
    choix = r["selection"]
    assert choix["regle"] == regle and choix["explication"]
    assert r["variables"] == choix["variables"] and list(r["X_train"].columns) == r["variables"]
    assert set(r["variables"]) | set(choix["retirees"]) == set(variables)
    if regle == modeles.TOUTES:
        assert r["variables"] == variables
    if regle == modeles.CORRELATION:
        assert r["variables"] == ["bmi"]  # la plus corrélée à la progression du diabète
    if regle == modeles.PAS_A_PAS:
        assert 1 <= len(r["variables"]) < len(variables) and "bmi" in r["variables"]
    assert len(modeles.predire(r, df[variables].head(3))) == 3  # on prédit encore à partir de toutes les colonnes


def test_selection_ne_regarde_pas_le_jeu_de_test():
    df, variables = _diabete()
    r = modeles.entrainer(df, REGRESSION, "reg_lin_multiple", {}, variables, "target", selection_auto=True)
    abime = df.copy()
    abime.loc[r["X_test"].index, "target"] = 0.0  # changer le jeu de test ne change pas le choix
    autre = modeles.entrainer(abime, REGRESSION, "reg_lin_multiple", {}, variables, "target", selection_auto=True)
    assert autre["variables"] == r["variables"]


def test_meilleur_modele_avec_selection_propose_la_regression_simple():
    df, variables = _diabete()
    assert "reg_lin_simple" in [a.cle for a in modeles.algorithmes_adaptes(REGRESSION, len(variables), len(df), True)]
    classement, erreurs = modeles.trouver_meilleur(df, REGRESSION, variables, "target", selection_auto=True)
    assert not erreurs and all(r.get("selection") for r in classement)
    assert "Variables choisies automatiquement" in export.rapport_markdown({"m": classement[0]}, "Diabetes", [])


# ------------------------------------------------------------ fichiers Excel
def test_excel_a_plusieurs_feuilles():
    a, b = pd.DataFrame({"x": [1, 2]}), pd.DataFrame({"y": [3.5, 4.5], "z": ["u", "v"]})
    contenu = export.en_excel({"Notes": a, "Données": b})
    assert donnees.feuilles_excel("f.xlsx", contenu) == ["Notes", "Données"]
    assert donnees.feuilles_excel("f.csv", b"a,b") == []
    assert list(donnees.lire_fichier("f.xlsx", contenu).columns) == ["x"]
    assert list(donnees.lire_fichier("f.xlsx", contenu, feuille="Données").columns) == ["y", "z"]
    assert list(donnees.lire_fichier("f.xlsm", contenu).columns) == ["x"]


def test_page_modele_annonce_les_choix_automatiques():
    at = _charger("Wine (classification / clustering, propre)")
    at.switch_page("vues/modele.py").run()
    at.segmented_control[0].set_value("Trouver des groupes").run()
    _bouton(at, "Trouver les groupes").click().run()
    assert not at.exception
    assert "Groupes (k = 3)" in at.session_state.resultats
    assert any("3 groupes retenus automatiquement" in m.value for m in [*at.success, *at.warning, *at.error])

    at.segmented_control[0].set_value("Prédire une variable").run()
    _bouton(at, "Entraîner").click().run()
    assert not at.exception
    assert any(i.value.startswith("**Variables retenues automatiquement") for i in at.info)
    at.switch_page("vues/comparer.py").run()
    assert not at.exception and any(m.value.startswith("Meilleur modèle") for m in at.success)
