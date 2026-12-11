"""Outils communs aux scripts de capture de l'application (Playwright + Chrome installé)."""
import time

URL = "http://localhost:8599"
CACHER = """
[data-testid="stToolbar"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { visibility: hidden !important; }
"""


def attendre(page, delai=0.6):
    """Attend que Streamlit ait fini d'exécuter la page (plus d'indicateur « Running », plus de spinner)."""
    time.sleep(delai)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"] button') "
        "&& document.querySelectorAll('[data-testid=\"stSpinner\"]').length === 0"
        "&& !document.querySelector('.stale-element, [data-stale=\"true\"]')",
        timeout=300_000)
    time.sleep(1.0)


def ouvrir(page):
    page.goto(URL)
    page.wait_for_selector('[data-testid="stSidebarNav"]', timeout=60_000)
    page.add_style_tag(content=CACHER)
    attendre(page, 2)


def aller(page, libelle):
    page.locator('[data-testid="stSidebarNav"] a', has_text=libelle).first.click()
    attendre(page, 1.5)


def choisir(page, etiquette_ou_index, option, dans=None):
    """Choisit ``option`` dans une liste déroulante (repérée par son libellé ou son rang dans la page)."""
    zone = dans or page.locator('[data-testid="stMain"]')
    if isinstance(etiquette_ou_index, int):
        boite = zone.locator('[data-testid="stSelectbox"]').nth(etiquette_ou_index)
    else:
        boite = zone.locator('[data-testid="stSelectbox"]', has_text=etiquette_ou_index).first
    boite.locator('[role="combobox"]').click()
    page.locator('[role="option"]', has_text=option).first.click()
    attendre(page)


def cliquer(page, texte, exact=False):
    page.locator('[data-testid="stMain"]').get_by_role("button", name=texte, exact=exact).first.click()
    attendre(page, 1.0)


def onglet(page, texte):
    page.locator('[data-testid="stMain"] [role="tab"]', has_text=texte).first.click()
    attendre(page)


def texte_main(page):
    return page.locator('[data-testid="stMain"]').inner_text()


def attendre_graphiques(page):
    """Attend que tous les graphiques Plotly visibles soient dessinés."""
    page.wait_for_function(
        "() => [...document.querySelectorAll('[data-testid=\"stPlotlyChart\"]')].every(g => g.querySelector('.main-svg'))",
        timeout=120_000)
    time.sleep(1.5)


def boite(loc):
    loc.first.scroll_into_view_if_needed()
    return loc.first.bounding_box()


def rogner(page, chemin, haut, bas, bord_bas="bottom", marge=18):
    """Capture la zone principale (sans barre latérale) entre le haut de ``haut`` et le bas (ou le haut) de ``bas``."""
    attendre_graphiques(page)
    page.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); if (m) m.scrollTop = 0; }")
    time.sleep(0.3)
    conteneur = page.locator('[data-testid="stMainBlockContainer"]').bounding_box()
    h, b = boite(haut), boite(bas)
    page.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); if (m) m.scrollTop = 0; }")
    time.sleep(0.3)
    h, b = haut.first.bounding_box(), bas.first.bounding_box()
    x0 = conteneur["x"] + 48   # le conteneur a une marge intérieure de 3 rem de chaque côté
    largeur = conteneur["width"] - 96
    y0 = h["y"] - marge
    y1 = b["y"] + b["height"] + marge if bord_bas == "bottom" else b["y"] - 6
    page.screenshot(path=chemin, clip={"x": x0 - marge, "y": y0, "width": largeur + 2 * marge, "height": y1 - y0})


def entete(page):
    return page.locator(".ml-entete")


def texte(page, t, exact=False):
    return page.locator('[data-testid="stMain"]').get_by_text(t, exact=exact)


def bloc(loc):
    """Élément Streamlit complet (paragraphe, graphique…) qui contient ``loc``."""
    return loc.first.locator("xpath=ancestor::div[@data-testid='stElementContainer'][1]")
