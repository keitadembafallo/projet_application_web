"""Captures d'écran du rapport : parcours de démonstration sur Titanic, puis regroupement sur Wine.

Prérequis : pip install playwright (le script utilise Google Chrome déjà installé, thème clair).
Lancement, depuis la racine du projet :
    streamlit run app.py --server.headless true --server.port 8599      (dans un autre terminal)
    python rapport/sources/scripts/captures/captures.py rapport/sources/figures/rognees
Les captures ne contiennent que la zone principale, sauf ecran_accueil.png qui garde la barre latérale.
Des captures de contrôle de la page entière sont écrites dans <sortie>/controle (à supprimer ensuite).
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from outils_capture import (aller, attendre, attendre_graphiques, bloc, choisir, cliquer, entete, onglet,  # noqa: E402
                            ouvrir, rogner, texte)

SORTIE = Path(sys.argv[1])
CONTROLE = SORTIE / "controle"
CONTROLE.mkdir(parents=True, exist_ok=True)


def controle(page, nom):
    page.screenshot(path=CONTROLE / f"{nom}.png")


def multiselection(page, valeurs):
    boite = page.locator('[data-testid="stMain"] [data-testid="stMultiSelect"]').first
    champ = boite.locator('input')
    champ.click()
    for _ in range(4):
        champ.press("Backspace")
    for v in valeurs:
        champ.fill(v)
        page.locator('[role="option"]', has_text=v).first.click()
        attendre(page, 0.4)
    page.keyboard.press("Escape")
    attendre(page)


with sync_playwright() as p:
    nav = p.chromium.launch(channel="chrome")
    ctx = nav.new_context(viewport={"width": 1440, "height": 3200}, device_scale_factor=1.5, color_scheme="light")
    page = ctx.new_page()
    ouvrir(page)

    # --- Accueil : capture complète, barre latérale comprise, à hauteur d'écran usuelle
    page.set_viewport_size({"width": 1440, "height": 1240})
    attendre(page, 1)
    page.screenshot(path=SORTIE / "ecran_accueil.png")
    page.set_viewport_size({"width": 1440, "height": 3200})
    attendre(page, 0.5)

    # --- Étape 1 : Données (Titanic)
    choisir(page, 0, "Titanic")
    cliquer(page, "Charger ce jeu d'exemple")
    aller(page, "1. Données")
    page.locator('[data-testid="stMain"] [data-testid="stRadio"] label', has_text="Titanic").first.click()
    attendre(page)
    controle(page, "donnees")
    rogner(page, SORTIE / "ecran_donnees.png", entete(page), texte(page, "Vos variables", exact=True), bord_bas="top")
    rogner(page, SORTIE / "ecran_donnees_types.png", texte(page, "Vos variables", exact=True),
           texte(page, "Aperçu", exact=True), bord_bas="top")

    # --- Étape 2 : Exploration
    aller(page, "2. Exploration")
    multiselection(page, ["sex", "survived"])
    attendre_graphiques(page)
    controle(page, "exploration")
    rogner(page, SORTIE / "ecran_exploration.png", entete(page), bloc(texte(page, "Comment lire ce graphique")))
    page.locator('[data-testid="stMain"] [data-testid="stExpander"] summary', has_text="Autres vues").first.click()
    attendre(page)
    onglet(page, "Liens entre variables")
    attendre_graphiques(page)
    controle(page, "exploration_liens")
    rogner(page, SORTIE / "ecran_exploration_liens.png", page.locator('[data-testid="stMain"] [role="tablist"]'),
           bloc(texte(page, "Chaque case va de")))

    # --- Étape 3 : Préparation
    aller(page, "3. Préparation")
    choisir(page, "Variable à prédire", "survived")
    controle(page, "preparation")
    rogner(page, SORTIE / "ecran_preparation.png", entete(page),
           page.locator('[data-testid="stMain"] [data-testid="stExpander"]', has_text="Options avancées"))
    cliquer(page, "Préparer mes données")
    controle(page, "preparation_faite")
    rogner(page, SORTIE / "ecran_preparation_faite.png", bloc(texte(page, "Vos données ont été préparées")),
           bloc(texte(page, "Vos données sont prêtes")))

    # --- Étape 4 : Modèle
    aller(page, "4. Modèle")
    controle(page, "modele")
    rogner(page, SORTIE / "ecran_modele.png", entete(page),
           page.locator('[data-testid="stMain"]').get_by_role("button", name="Entraîner"))
    page.locator('[data-testid="stMain"] [data-testid="stRadio"] label', has_text="Random Forest").first.click()
    attendre(page)
    cliquer(page, "Entraîner", exact=True)
    attendre_graphiques(page)
    controle(page, "modele_resultat")
    rogner(page, SORTIE / "ecran_modele_resultat.png", texte(page, "Résultats", exact=True),
           bloc(texte(page, "Comment lire ce graphique")))
    cliquer(page, "Je ne sais pas quelle méthode choisir")
    attendre(page, 3)
    attendre_graphiques(page)
    controle(page, "meilleur")
    garder = page.locator('[data-testid="stMain"]').get_by_role("button", name="Garder ce modèle")
    rogner(page, SORTIE / "ecran_meilleur.png", entete(page), garder)
    garder.first.click()
    attendre(page)

    # --- Étape 5 : Export
    aller(page, "5. Export")
    controle(page, "export")
    rogner(page, SORTIE / "ecran_export.png", entete(page),
           page.locator('[data-testid="stMain"]').get_by_role("button", name="Préparer l'archive complète"))

    # --- Regroupement sur Wine
    aller(page, "1. Données")
    page.locator('[data-testid="stMain"] [data-testid="stRadio"] label', has_text="Wine").first.click()
    attendre(page)
    cliquer(page, "Charger", exact=True)
    controle(page, "wine_charge")
    aller(page, "4. Modèle")
    page.locator('[data-testid="stMain"] [data-testid="stButtonGroup"] button', has_text="Trouver des groupes").first.click()
    attendre(page)
    controle(page, "groupes_avant")
    cliquer(page, "Trouver les groupes")
    attendre_graphiques(page)
    controle(page, "groupes")
    rogner(page, SORTIE / "ecran_groupes.png", texte(page, "Résultats", exact=True),
           bloc(texte(page, "Comment lire ce graphique")))

    nav.close()
