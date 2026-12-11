"""Apparence de l'application : palette, thème clair / sombre, icônes, en-têtes de page colorés.

Tout le style visuel est ici. Les pages n'appellent que ``entete()`` et ``section()`` ;
app.py appelle ``appliquer()`` (avant la page) et ``choix_theme()`` (dans la barre latérale).

Les deux thèmes sont déclarés dans .streamlit/config.toml ([theme.light] et [theme.dark]) : Streamlit
colore lui-même ses composants. Les couleurs propres à l'application sont des variables CSS qui
changent selon le thème actif, détecté dans le navigateur.
"""

from __future__ import annotations

import base64
import html
import inspect
import json

import streamlit as st
import streamlit.components.v1 as components

# Une couleur par étape du parcours : on la retrouve dans l'en-tête de la page et sur l'accueil.
COULEURS = {
    "accueil": "#6366f1",      # indigo
    "donnees": "#3b82f6",      # bleu
    "exploration": "#14b8a6",  # turquoise
    "preparation": "#f59e0b",  # ambre
    "modele": "#8b5cf6",       # violet
    "meilleur": "#f97316",     # orange
    "comparer": "#ec4899",     # rose
    "export": "#10b981",       # vert
    "tutoriels": "#0ea5e9",    # bleu ciel
}

# Icônes au trait (style « Lucide »), dessinées en SVG : nettes à toutes les tailles, sans emoji.
_TRACES = {
    "donnees": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
               '<path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>',
    "exploration": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "preparation": '<path d="M21 4h-7M10 4H3M21 12h-9M8 12H3M21 20h-5M12 20H3M14 2v4M8 10v4M16 18v4"/>',
    "modele": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
              '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "meilleur": '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/>'
                '<path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/>'
                '<path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/>'
                '<path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
    "comparer": '<path d="M3 3v18h18"/><path d="M7 16h8"/><path d="M7 11h12"/><path d="M7 6h3"/>',
    "export": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M7 10l5 5 5-5"/><path d="M12 15V3"/>',
    "tutoriels": '<path d="M22 10v6"/><path d="M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/>',
    "accueil": '<path d="M3 10l9-7 9 7v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M9 22V12h6v10"/>',
}


def icone(nom: str, taille: int = 26, couleur: str = "#ffffff") -> str:
    """Icône au trait, en image SVG intégrée (Streamlit retire les balises <svg> écrites directement)."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{taille}" height="{taille}" viewBox="0 0 24 24" '
           f'fill="none" stroke="{couleur}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
           f'{_TRACES.get(nom, _TRACES["accueil"])}</svg>')
    return (f'<img class="ml-svg" alt="" width="{taille}" height="{taille}" '
            f'src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">')


CSS = """
<style>
/* ---------- Variables : thème clair (par défaut) et thème sombre ---------- */
:root {
  --ml-fond: #f8f9ff;
  --ml-halo-1: rgba(236, 72, 153, .07);
  --ml-halo-2: rgba(99, 102, 241, .09);
  --ml-carte: #ffffff;
  --ml-carte-voile: rgba(255, 255, 255, .8);
  --ml-bord: #e6e6f5;
  --ml-texte: #1e1b4b;
  --ml-doux: #4b5563;
  --ml-titre: #312e81;
  --ml-base: #ffffff;               /* couleur avec laquelle on mélange les teintes d'étape */
  --ml-ombre: rgba(30, 27, 75, .18);
  --ml-survol: rgba(99, 102, 241, .08);
  --ml-lateral: linear-gradient(180deg, #eef0ff 0%, #f5efff 55%, #fff0f7 100%);
  --ml-teinte: 15%;
}
html[data-ml-theme="dark"] {
  --ml-fond: #0f1020;
  --ml-halo-1: rgba(236, 72, 153, .10);
  --ml-halo-2: rgba(99, 102, 241, .16);
  --ml-carte: #17182d;
  --ml-carte-voile: rgba(23, 24, 45, .85);
  --ml-bord: #2a2b48;
  --ml-texte: #eef0ff;
  --ml-doux: #a6a9c9;
  --ml-titre: #c7d2fe;
  --ml-base: #17182d;
  --ml-ombre: rgba(0, 0, 0, .55);
  --ml-survol: rgba(129, 140, 248, .14);
  --ml-lateral: linear-gradient(180deg, #15162c 0%, #1a1631 55%, #21152a 100%);
  --ml-teinte: 22%;
}

/* Composants techniques invisibles (scripts) : aucun espace */
div[data-testid="stElementContainer"]:has(> iframe[height="0"]),
div.element-container:has(> iframe[height="0"]) { display: none; }

/* ---------- Fond et typographie ---------- */
.stApp {
  background:
    radial-gradient(1200px 500px at 100% -10%, var(--ml-halo-1), transparent 60%),
    radial-gradient(900px 500px at -10% 0%, var(--ml-halo-2), transparent 60%),
    var(--ml-fond);
}
h1, h2, h3 { letter-spacing: -0.01em; }
h2, h3 { color: var(--ml-titre) !important; }
.block-container { padding-top: 3.6rem; }
/* Pas de petite icône de lien à côté des titres */
[data-testid="stHeaderActionElements"], h1 a[href^="#"], h2 a[href^="#"], h3 a[href^="#"] { display: none !important; }

/* ---------- Barre latérale ---------- */
section[data-testid="stSidebar"] { background: var(--ml-lateral); border-right: 1px solid var(--ml-bord); }
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] { border-radius: 10px; margin: 1px 0; }
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover { background: var(--ml-survol); }
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
  background: linear-gradient(90deg, rgba(99, 102, 241, .22), rgba(236, 72, 153, .12));
}

/* ---------- Boutons ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 12px; font-weight: 600; transition: transform .12s ease, box-shadow .12s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 55%, #ec4899 100%);
  border: none; color: white; box-shadow: 0 6px 16px -6px rgba(139, 92, 246, .65);
}
.stButton > button[kind="primary"]:hover { box-shadow: 0 10px 22px -8px rgba(139, 92, 246, .8); color: white; }

/* ---------- Cartes : conteneurs à bordure, blocs repliés, métriques ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]),
div[data-testid="stExpander"] details {
  background: var(--ml-carte-voile); border-radius: 16px !important; border-color: var(--ml-bord) !important;
  box-shadow: 0 8px 24px -16px var(--ml-ombre);
}
div[data-testid="stExpander"] summary:hover { color: #8b5cf6; }

div[data-testid="stMetric"] {
  background: var(--ml-carte); border: 1px solid var(--ml-bord); border-radius: 16px; padding: 14px 16px;
  border-top: 4px solid #6366f1; box-shadow: 0 8px 22px -16px var(--ml-ombre);
}
div[data-testid="stColumn"]:nth-child(6n+2) div[data-testid="stMetric"] { border-top-color: #14b8a6; }
div[data-testid="stColumn"]:nth-child(6n+3) div[data-testid="stMetric"] { border-top-color: #f59e0b; }
div[data-testid="stColumn"]:nth-child(6n+4) div[data-testid="stMetric"] { border-top-color: #ec4899; }
div[data-testid="stColumn"]:nth-child(6n+5) div[data-testid="stMetric"] { border-top-color: #10b981; }
div[data-testid="stColumn"]:nth-child(6n+6) div[data-testid="stMetric"] { border-top-color: #0ea5e9; }

/* ---------- Onglets : boutons espacés (structure récente « stTab » et ancienne « baseweb ») ---------- */
div[role="tablist"] { gap: 10px !important; padding: 4px 2px 14px; border-bottom: none !important; flex-wrap: wrap; }
div[data-testid="stTab"], .stTabs button[data-baseweb="tab"] {
  background: var(--ml-carte) !important; border: 1px solid var(--ml-bord) !important; border-radius: 999px !important;
  padding: 7px 18px !important; height: auto !important; white-space: nowrap; margin: 0 !important;
}
div[data-testid="stTab"]:hover, .stTabs button[data-baseweb="tab"]:hover { border-color: #a5a8f0 !important; }
div[data-testid="stTab"][aria-selected="true"], .stTabs button[data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; border-color: transparent !important;
  box-shadow: 0 6px 14px -8px rgba(99, 102, 241, .8);
}
div[data-testid="stTab"][aria-selected="true"] p, div[data-testid="stTab"][aria-selected="true"] span,
.stTabs button[data-baseweb="tab"][aria-selected="true"] p,
.stTabs button[data-baseweb="tab"][aria-selected="true"] span { color: white !important; }
div[role="tablist"]::before, div[role="tablist"]::after,
div[data-testid="stTab"] > div:not([data-testid]),
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ---------- Tableaux, graphiques, alertes ---------- */
div[data-testid="stDataFrame"], div[data-testid="stPlotlyChart"] {
  background: var(--ml-carte); border-radius: 14px; border: 1px solid var(--ml-bord); padding: 4px; overflow: hidden;
}
div[data-testid="stAlert"] > div { border-radius: 14px; }
hr { border-color: var(--ml-bord) !important; }

/* ---------- Liens de page (étape suivante, raccourcis) ---------- */
div[data-testid="stPageLink"] a { border-radius: 12px; }
div[data-testid="stPageLink"] a:hover { background: var(--ml-survol); }

/* ---------- En-tête de page ---------- */
.ml-entete {
  display: flex; align-items: center; gap: 18px; padding: 20px 24px; margin-bottom: 18px;
  border-radius: 20px; border: 1px solid color-mix(in srgb, var(--c) 28%, var(--ml-base));
  background: linear-gradient(120deg, color-mix(in srgb, var(--c) var(--ml-teinte), var(--ml-base)) 0%, var(--ml-base) 75%);
}
.ml-entete .ml-icone {
  flex: none; width: 56px; height: 56px; border-radius: 16px; display: grid; place-items: center; color: white;
  background: var(--c); box-shadow: 0 10px 22px -10px var(--c);
}
.ml-entete .ml-titre { margin: 0; font-size: 1.9rem; font-weight: 800; line-height: 1.15; color: var(--ml-texte); }
.ml-entete .ml-sous { margin: 4px 0 0; color: var(--ml-doux); font-size: 1rem; }
.ml-entete .ml-pastille {
  display: inline-block; font-size: .72rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--c); background: color-mix(in srgb, var(--c) 14%, var(--ml-base)); border-radius: 999px;
  padding: 2px 10px; margin-bottom: 6px;
}

/* ---------- Accueil ---------- */
.st-key-hero {
  border-radius: 24px; padding: 34px 36px; margin-bottom: 22px; color: white; position: relative; overflow: hidden;
  background: linear-gradient(125deg, #4f46e5 0%, #7c3aed 45%, #db2777 100%);
  box-shadow: 0 24px 50px -28px rgba(124, 58, 237, .9); gap: 6px;
}
.st-key-hero::after {
  content: ""; position: absolute; right: -80px; top: -80px; width: 280px; height: 280px; border-radius: 50%;
  background: rgba(255, 255, 255, .12); pointer-events: none;
}
.st-key-hero::before {
  content: ""; position: absolute; right: 120px; bottom: -110px; width: 220px; height: 220px; border-radius: 50%;
  background: rgba(255, 255, 255, .08); pointer-events: none;
}
.st-key-hero .ml-hero-titre { position: relative; z-index: 1; color: white; margin: 0 0 8px; font-size: 2.5rem; font-weight: 800; line-height: 1.1; }
.st-key-hero p { margin: 0; max-width: 1000px; font-size: 1.12rem; line-height: 1.6; opacity: .95; color: white; position: relative; z-index: 1; }
.st-key-hero_liens { margin-top: 12px; flex-wrap: wrap; position: relative; z-index: 1; }
.st-key-hero_liens [data-testid="stPageLink"] a {
  background: rgba(255, 255, 255, .18); border: 1px solid rgba(255, 255, 255, .3); border-radius: 999px;
  padding: 4px 14px; transition: background .15s ease, transform .15s ease;
}
.st-key-hero_liens [data-testid="stPageLink"] a:hover { background: rgba(255, 255, 255, .32); transform: translateY(-1px); }
.st-key-hero_liens [data-testid="stPageLink"] a p,
.st-key-hero_liens [data-testid="stPageLink"] a span { color: white !important; font-weight: 600; font-size: .88rem; opacity: 1; }
[class*="st-key-carte_"] {
  position: relative; background: var(--ml-carte) !important; border: 1px solid var(--ml-bord) !important;
  border-radius: 18px !important; box-shadow: 0 1px 2px rgba(15, 15, 40, .04), 0 10px 24px -18px var(--ml-ombre) !important;
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; cursor: pointer;
}
[class*="st-key-carte_"]:hover {
  transform: translateY(-4px);
  border-left-color: #c7c8f5 !important; border-right-color: #c7c8f5 !important; border-bottom-color: #c7c8f5 !important;
  box-shadow: 0 2px 4px rgba(15, 15, 40, .04), 0 18px 32px -20px var(--ml-ombre) !important;
}
html[data-ml-theme="dark"] [class*="st-key-carte_"]:hover {
  border-left-color: #3d3f6b !important; border-right-color: #3d3f6b !important; border-bottom-color: #3d3f6b !important;
}
/* le lien couvre toute la carte et reste invisible */
[class*="st-key-carte_"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]),
[class*="st-key-carte_"] .element-container:has([data-testid="stPageLink"]) { position: static !important; height: 0; margin: 0; }
[class*="st-key-carte_"] [data-testid="stPageLink"], [class*="st-key-carte_"] [data-testid="stPageLink"] * { position: static !important; }
[class*="st-key-carte_"] [data-testid="stPageLink"] a {
  position: absolute !important; inset: 0; z-index: 2; opacity: 0; border-radius: 18px;
}
.ml-carte-texte { min-height: 0 !important; margin-bottom: 0 !important; }

/* ---------- Cartes d'une même rangée : même hauteur ---------- */
div[data-testid="stColumn"] div:has(> [class*="st-key-carte_"]) { flex: 1 1 auto; display: flex; flex-direction: column; }
div[data-testid="stColumn"] > div:has([class*="st-key-carte_"]) { height: 100%; }
[class*="st-key-carte_"] { flex: 1 1 auto; }

.ml-carte-titre { display: flex; align-items: center; gap: 10px; font-weight: 700; color: var(--ml-texte); font-size: 1.02rem; }
.ml-carte-titre .ml-num {
  width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center; color: var(--c);
  background: color-mix(in srgb, var(--c) 16%, var(--ml-base));
}
.ml-carte-texte { color: var(--ml-doux); font-size: .92rem; margin: 8px 0 4px; min-height: 5.2em; }
.ml-section { display: flex; align-items: center; gap: 10px; margin: 26px 0 10px; }
.ml-section .ml-barre { width: 6px; height: 26px; border-radius: 4px; background: linear-gradient(#6366f1, #ec4899); }
.ml-section .ml-section-titre { margin: 0; font-size: 1.35rem; font-weight: 700; color: var(--ml-titre); }
</style>
"""

# Repère le thème actif d'après la couleur du texte de l'application et le note sur <html data-ml-theme>,
# pour que les variables CSS ci-dessus suivent (y compris quand on change de thème depuis le menu ⋮).
_JS_SUIVI = """
(() => {
  if (window.__mlSuiviTheme) return;
  window.__mlSuiviTheme = true;
  const noter = () => {
    const app = document.querySelector('.stApp');
    if (!app) return;
    // La couleur du texte vient du thème Streamlit (le fond, lui, est redéfini par notre CSS).
    const m = getComputedStyle(app).color.match(/\\d+(\\.\\d+)?/g);
    if (!m) return;
    const [r, g, b] = m.map(Number);
    const sombre = (0.299 * r + 0.587 * g + 0.114 * b) > 140;
    const valeur = sombre ? 'dark' : 'light';
    if (document.documentElement.dataset.mlTheme !== valeur) document.documentElement.dataset.mlTheme = valeur;
  };
  noter();
  setInterval(noter, 250);

  // Une liste déroulante ouverte se ferme quand l'utilisateur fait défiler la page (molette, pavé tactile, doigt).
  // Seuls les gestes de l'utilisateur comptent : le petit défilement que Streamlit fait lui-même pour montrer
  // la liste à son ouverture ne la referme pas.
  const listeOuverte = () => document.querySelector('[role="listbox"]:not([data-testid="stMainMenuList"]), [data-testid="stSelectboxVirtualDropdown"]');
  const fermer = () => {
    const zone = document.querySelector('[data-testid="stMain"]') || document.body;
    const o = {bubbles: true, cancelable: true, clientX: 1, clientY: 1, pointerType: 'mouse', isPrimary: true};
    zone.dispatchEvent(new PointerEvent('pointerdown', o));
    zone.dispatchEvent(new MouseEvent('mousedown', o));
    zone.dispatchEvent(new PointerEvent('pointerup', o));
    zone.dispatchEvent(new MouseEvent('mouseup', o));
    zone.dispatchEvent(new MouseEvent('click', o));
    const actif = document.activeElement;
    if (actif && actif !== document.body) {
      actif.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', code: 'Escape', keyCode: 27, bubbles: true}));
      actif.blur();
    }
  };
  const gesteDefilement = (e) => {
    const cible = e.target;
    if (cible instanceof Element && cible.closest('[role="listbox"], [data-baseweb="popover"], [data-testid="stSelectboxVirtualDropdown"]')) return;  // défilement dans la liste : on laisse
    if (listeOuverte()) fermer();
  };
  document.addEventListener('wheel', gesteDefilement, {capture: true, passive: true});
  document.addEventListener('touchmove', gesteDefilement, {capture: true, passive: true});
  // Si une liste vient d'être refermée par un défilement (Streamlit récent le fait de lui-même), le champ ne garde
  // pas le curseur de saisie.
  document.addEventListener('scroll', () => {
    setTimeout(() => {
      const actif = document.activeElement;
      if (!listeOuverte() && actif && actif.getAttribute && actif.getAttribute('role') === 'combobox' &&
          actif.closest('[data-testid="stSelectbox"], [data-testid="stMultiSelect"]')) actif.blur();
    }, 80);
  }, true);
})();
"""

# Bascule le thème sans recharger la page (les données chargées et les modèles sont conservés), en passant
# par le menu ⋮ de Streamlit : boutons Clair / Sombre du menu (Streamlit ≥ 1.55), sinon la fenêtre
# « Settings » → « Choose app theme » (versions plus anciennes). Le menu et la fenêtre restent invisibles.
_JS_BASCULE = """
(() => {
  const voulu = "%s";
  const attendre = (trouver, delai = 3000) => new Promise((ok, ko) => {
    const debut = Date.now();
    const essai = () => { const r = trouver(); if (r) return ok(r); if (Date.now() - debut > delai) return ko(); setTimeout(essai, 40); };
    essai();
  });
  const cliquer = (el) => {
    const r = el.getBoundingClientRect();
    const o = {bubbles: true, cancelable: true, clientX: r.x + 4, clientY: r.y + 4, pointerType: 'mouse', isPrimary: true};
    el.dispatchEvent(new PointerEvent('pointerdown', o)); el.dispatchEvent(new MouseEvent('mousedown', o));
    el.dispatchEvent(new PointerEvent('pointerup', o)); el.dispatchEvent(new MouseEvent('mouseup', o));
    el.dispatchEvent(new MouseEvent('click', o));
  };
  const masque = document.createElement('style');
  masque.textContent = '[data-baseweb="popover"], [data-testid="stMainMenuPopover"], [role="dialog"], ' +
    '[data-baseweb="modal"], [data-testid="stMainMenuList"] { opacity: 0 !important; }';
  document.head.appendChild(masque);
  const fin = () => setTimeout(() => masque.remove(), 250);
  const menu = document.querySelector('[data-testid="stMainMenu"] button') || document.querySelector('#MainMenu button');
  if (!menu) return fin();
  menu.click();
  (async () => {
    try {
      const liste = await attendre(() => document.querySelector('[data-testid="stMainMenuList"]') ||
                                         document.querySelector('[data-testid="stMainMenuPopover"]'));
      const direct = document.querySelector('[data-testid="stMainMenuItem-theme-' + voulu + '"]');
      if (direct) {                                            // Streamlit récent : boutons dans le menu
        direct.click();
        await new Promise(r => setTimeout(r, 60));
        if (document.querySelector('[data-testid="stMainMenuList"]')) menu.click();
        return fin();
      }
      // Streamlit plus ancien : Settings → Choose app theme
      const reglages = [...liste.querySelectorAll('li, [role="menuitem"], [role="option"], button')]
        .find(e => e.textContent.trim().startsWith('Settings'));
      if (!reglages) { menu.click(); return fin(); }
      cliquer(reglages);
      const fenetre = await attendre(() => [...document.querySelectorAll('[role="dialog"]')]
        .find(d => d.textContent.includes('Choose app theme')));
      const choix = fenetre.querySelector('[data-baseweb="select"] > div') || fenetre.querySelector('[role="combobox"]');
      cliquer(choix);
      const nom = (o) => o.textContent.trim();
      const options = await attendre(() => {      // les options du thème (pas celles du menu ⋮ en train de se fermer)
        const o = [...document.querySelectorAll('[role="option"]')].filter(x => !x.closest('[data-testid="stMainMenuList"]'));
        return o.some(x => ['Light', 'Dark', 'Custom Theme', 'Custom Theme Light'].includes(nom(x))) ? o : null;
      });
      const cible = voulu === 'Dark'
        ? (options.find(o => nom(o) === 'Custom Theme Dark') || options.find(o => nom(o) === 'Dark'))
        : (options.find(o => nom(o) === 'Custom Theme Light') || options.find(o => nom(o) === 'Custom Theme') ||
           options.find(o => nom(o) === 'Light'));
      if (cible) cliquer(cible);
      await new Promise(r => setTimeout(r, 120));
      const fermer = fenetre.querySelector('[aria-label="Close"]') || document.querySelector('[role="dialog"] [aria-label="Close"]');
      if (fermer) fermer.click();
      else document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', code: 'Escape', keyCode: 27, bubbles: true}));
    } catch (e) { document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', keyCode: 27, bubbles: true})); }
    fin();
  })();
})();
"""


# Streamlit ≥ 1.51 sait exécuter du JavaScript avec st.html ; avant, on passe par un composant (iframe invisible)
# qui recopie le script dans la page principale.
_JS_DIRECT = "unsafe_allow_javascript" in inspect.signature(st.html).parameters




def _executer_js(code: str) -> None:
    """Exécute ``code`` (JavaScript) dans la page principale, quelle que soit la version de Streamlit."""
    if _JS_DIRECT:
        st.html(f"<script>{code}</script>", unsafe_allow_javascript=True)
    else:
        components.html(
            "<script>const d = window.parent.document, s = d.createElement('script');"
            f"s.textContent = {json.dumps(code)}; d.head.appendChild(s);</script>",
            height=0,
        )


def appliquer() -> None:
    """Injecte la feuille de style et le suivi du thème (une fois par exécution, avant la page)."""
    st.html(CSS)
    _executer_js(_JS_SUIVI)


def theme_actif() -> str:
    """« dark » ou « light » selon le thème affiché dans le navigateur (clair si inconnu)."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


CLAIR, SOMBRE = ":material/light_mode: Clair", ":material/dark_mode: Sombre"


def _theme_change() -> None:
    s = st.session_state
    if s.ml_theme_choisi is None:                 # clic sur l'option déjà choisie : on la garde sélectionnée
        s.ml_theme_choisi = s.get("ml_theme_precedent", CLAIR)
        return
    s.ml_theme_precedent = s.ml_theme_choisi
    s.ml_theme_a_appliquer = s.ml_theme_choisi


def choix_theme() -> None:
    """Sélecteur Clair / Sombre (dans la barre latérale). Le choix est gardé dans la session ;
    le changement est appliqué une fois, au moment où l'utilisateur clique."""
    s = st.session_state
    if s.get("ml_theme_choisi") not in (CLAIR, SOMBRE):
        s.ml_theme_choisi = SOMBRE if theme_actif() == "dark" else CLAIR
        s.ml_theme_precedent = s.ml_theme_choisi
    st.segmented_control("Apparence", [CLAIR, SOMBRE], key="ml_theme_choisi", on_change=_theme_change,
                         width="stretch", label_visibility="collapsed")
    demande = s.pop("ml_theme_a_appliquer", None)
    if demande in (CLAIR, SOMBRE):
        _executer_js(_JS_BASCULE % ("Dark" if demande == SOMBRE else "Light"))


def entete(titre: str, sous_titre: str = "", page: str = "accueil", etape: str = "") -> None:
    """En-tête coloré de page : icône, titre, sous-titre et éventuellement « Étape n »."""
    couleur = COULEURS.get(page, COULEURS["accueil"])
    pastille = f'<div class="ml-pastille">{html.escape(etape)}</div>' if etape else ""
    sous = f'<p class="ml-sous">{html.escape(sous_titre)}</p>' if sous_titre else ""
    st.html(
        f'<div class="ml-entete" style="--c:{couleur}"><div class="ml-icone">{icone(page, 28)}</div>'
        f'<div>{pastille}<div class="ml-titre">{html.escape(titre)}</div>{sous}</div></div>'
    )


def section(titre: str) -> None:
    """Titre de section avec une petite barre colorée."""
    st.html(f'<div class="ml-section"><div class="ml-barre"></div><div class="ml-section-titre">{html.escape(titre)}</div></div>')
