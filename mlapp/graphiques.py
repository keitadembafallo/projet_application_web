"""Graphiques interactifs (Plotly) pour l'exploration et les résultats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn import metrics
from sklearn.decomposition import PCA

from . import evaluation
from . import types_variables as tv
from .modeles import modele_final

COULEURS = px.colors.qualitative.Safe
ECHELLE = "Blues"
BLEU, ORANGE = "#2563eb", "#ea580c"
BLEU_CLAIR = "rgba(37, 99, 235, 0.55)"


def _style(fig: go.Figure, titre: str, hauteur: int = 430) -> go.Figure:
    fig.update_layout(title=titre, height=hauteur, template="plotly_white", colorway=COULEURS,
                      margin=dict(l=50, r=30, t=60, b=50), legend_title_text="")
    return fig


def _cat(serie: pd.Series) -> pd.Series:
    """Une variable de couleur numérique à peu de valeurs est traitée comme catégorie."""
    return serie.astype(str) if serie.nunique() <= 12 else serie


# ---------------------------------------------------------------- exploration
def histogramme(df, colonne, couleur=None, classes=30):
    fig = px.histogram(df, x=colonne, color=_cat(df[couleur]) if couleur else None, nbins=classes, marginal="box", barmode="overlay",
                       opacity=0.75 if couleur else 1)
    return _style(fig, f"Distribution de « {colonne} »")


def boite(df, colonnes, groupe=None):
    if groupe:
        fig = px.box(df, x=df[groupe].astype(str), y=colonnes[0], color=df[groupe].astype(str), points="outliers")
        fig.update_layout(xaxis_title=groupe, showlegend=False)
        return _style(fig, f"« {colonnes[0]} » selon « {groupe} »")
    fig = go.Figure([go.Box(y=df[c], name=c, boxpoints="outliers") for c in colonnes])
    return _style(fig, "Boîtes à moustaches").update_layout(showlegend=False)


def nuage(df, x, y, couleur=None, tendance=False):
    fig = px.scatter(df, x=x, y=y, color=_cat(df[couleur]) if couleur else None, opacity=0.7)
    if tendance:
        donnees = df[[x, y]].dropna()
        if len(donnees) > 2 and donnees[x].nunique() > 1:
            a, b = np.polyfit(donnees[x], donnees[y], 1)
            xs = np.array([donnees[x].min(), donnees[x].max()])
            fig.add_trace(go.Scatter(x=xs, y=a * xs + b, mode="lines", name="Tendance linéaire", line=dict(color=ORANGE, width=2)))
    return _style(fig, f"« {y} » en fonction de « {x} »")


def correlation(df, methode="pearson"):
    matrice = df.select_dtypes(include="number").corr(method=methode).round(2)
    fig = px.imshow(matrice, text_auto=len(matrice) <= 15, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    return _style(fig, f"Matrice de corrélation ({methode})", hauteur=max(430, 32 * len(matrice) + 140))


def barres(df, colonne, groupe=None, maximum=25):
    if groupe:
        compte = df.groupby([colonne, groupe], dropna=False).size().reset_index(name="Effectif").astype({colonne: str, groupe: str})
        fig = px.bar(compte, x=colonne, y="Effectif", color=groupe, barmode="group")
    else:
        compte = df[colonne].dropna().astype(str).value_counts()
        total = compte.sum()
        compte = compte.head(maximum).rename_axis(colonne).reset_index(name="Effectif")
        compte["Texte"] = [f"{n} ({round(100 * n / total)} %)" for n in compte["Effectif"]]  # effectif et pourcentage
        fig = px.bar(compte, x=colonne, y="Effectif", text="Texte")
    titre = f"Effectifs de « {colonne} »" + (f" selon « {groupe} »" if groupe else "")
    return _style(fig, titre).update_xaxes(type="category")


def genre_exploration(df, colonnes, types) -> str:
    """Graphique adapté au type d'une ou deux variables (voir la page Exploration)."""
    nombres = sum((types.get(c) or tv.detecter_type(df[c])) == tv.NOMBRE for c in colonnes)
    if len(colonnes) == 1:
        return "Histogramme" if nombres else "Barres"
    return {2: "Nuage de points", 1: "Boîtes par catégorie", 0: "Barres groupées"}[nombres]


def exploration(df, colonnes, types):
    genre = genre_exploration(df, colonnes, types)
    if genre == "Histogramme":
        return histogramme(df, colonnes[0])  # avec la boîte à moustaches au-dessus
    if genre == "Barres":
        return barres(df, colonnes[0])
    if genre == "Nuage de points":
        return nuage(df, *colonnes)
    if genre == "Barres groupées":
        return barres(df, *colonnes)
    nombre = [c for c in colonnes if (types.get(c) or tv.detecter_type(df[c])) == tv.NOMBRE]
    return boite(df, nombre, [c for c in colonnes if c not in nombre][0])


def camembert(df, colonne, maximum=10):
    compte = df[colonne].astype(str).value_counts()
    if len(compte) > maximum:
        compte = pd.concat([compte.head(maximum - 1), pd.Series({"Autres": compte.iloc[maximum - 1:].sum()})])
    fig = px.pie(values=compte.values, names=compte.index, hole=0.45)
    return _style(fig, f"Répartition de « {colonne} »")


def matrice_nuages(df, colonnes, couleur=None):
    fig = px.scatter_matrix(df, dimensions=colonnes, color=_cat(df[couleur]) if couleur else None, opacity=0.6)
    fig.update_traces(diagonal_visible=False, marker=dict(size=3))
    return _style(fig, "Matrice de nuages de points", hauteur=max(500, 170 * len(colonnes)))


def manquantes(df):
    taux = (df.isna().mean() * 100).sort_values(ascending=True)
    fig = px.bar(x=taux.values, y=taux.index, orientation="h", labels={"x": "% de valeurs manquantes", "y": ""})
    fig.update_traces(marker_color=ORANGE)
    return _style(fig, "Valeurs manquantes par colonne", hauteur=max(300, 24 * len(taux) + 120)).update_xaxes(range=[0, 100])


def projection_acp(df, colonnes, couleur=None):
    donnees = df[colonnes].dropna()
    X = (donnees - donnees.mean()) / donnees.std(ddof=0).replace(0, 1)
    acp = PCA(n_components=2).fit(X)
    points = acp.transform(X)
    v1, v2 = acp.explained_variance_ratio_ * 100
    teinte = _cat(df.loc[donnees.index, couleur]) if couleur else None
    fig = px.scatter(x=points[:, 0], y=points[:, 1], color=teinte, opacity=0.75,
                     labels={"x": f"Composante 1 ({v1:.1f} %)", "y": f"Composante 2 ({v2:.1f} %)"})
    return _style(fig, "Projection ACP en 2 dimensions")


# ------------------------------------------------------------------ résultats
def reel_vs_predit(r):
    y, p = np.asarray(r["y_test"]), r["y_pred"]
    bornes = [min(y.min(), p.min()), max(y.max(), p.max())]
    fig = go.Figure([
        go.Scatter(x=y, y=p, mode="markers", name="Prédictions (test)", marker=dict(color=BLEU_CLAIR, size=6)),
        go.Scatter(x=bornes, y=bornes, mode="lines", name="Prédiction parfaite", line=dict(color=ORANGE, dash="dash")),
    ])
    fig.update_layout(xaxis_title=f"Valeur réelle ({r['cible']})", yaxis_title="Valeur prédite")
    return _style(fig, "Valeurs réelles et valeurs prédites")



def residus(r):
    res = np.asarray(r["y_test"]) - r["y_pred"]
    fig = go.Figure(go.Scatter(x=r["y_pred"], y=res, mode="markers", marker=dict(color=BLEU_CLAIR, size=6), name="Résidus"))
    fig.add_hline(y=0, line_dash="dash", line_color=ORANGE)
    fig.update_layout(xaxis_title="Valeur prédite", yaxis_title="Résidu (réel − prédit)", showlegend=False)
    return _style(fig, "Résidus du modèle")


def distribution_residus(r):
    res = np.asarray(r["y_test"]) - r["y_pred"]
    fig = px.histogram(x=res, nbins=30, labels={"x": "Résidu (réel − prédit)"})
    fig.update_traces(marker_color=BLEU)
    return _style(fig, "Distribution des résidus").update_layout(yaxis_title="Effectif")


def droite_regression(r):
    """Courbe ajustée pour un modèle à une seule variable explicative."""
    variable = r["variables"][0]
    x_train, x_test = r["X_train"][variable], r["X_test"][variable]
    grille = pd.DataFrame({variable: np.linspace(min(x_train.min(), x_test.min()), max(x_train.max(), x_test.max()), 200)})
    fig = go.Figure([
        go.Scatter(x=x_train, y=r["y_train"], mode="markers", name="Entraînement", marker=dict(color="rgba(100,116,139,0.45)", size=5)),
        go.Scatter(x=x_test, y=r["y_test"], mode="markers", name="Test", marker=dict(color=BLEU_CLAIR, size=6)),
        go.Scatter(x=grille[variable], y=r["modele"].predict(grille), mode="lines", name="Modèle", line=dict(color=ORANGE, width=3)),
    ])
    fig.update_layout(xaxis_title=variable, yaxis_title=r["cible"])
    return _style(fig, "Courbe ajustée par le modèle")


def confusion(r, normaliser=False):
    matrice = evaluation.matrice_confusion(r)
    valeurs = matrice.div(matrice.sum(axis=1).replace(0, 1), axis=0).round(2) if normaliser else matrice
    fig = px.imshow(valeurs, text_auto=True, color_continuous_scale=ECHELLE, aspect="auto",
                    labels=dict(x="Classe prédite", y="Classe réelle", color="Part" if normaliser else "Effectif"))
    fig.update_xaxes(type="category").update_yaxes(type="category")
    return _style(fig, "Matrice de confusion (jeu de test)")


def courbe_roc(r):
    y, proba, classes = np.asarray(r["y_test"]), r["y_proba"], r["classes"]
    fig = go.Figure()
    indices = [1] if len(classes) == 2 else range(len(classes))
    for i in indices:
        if (y == i).sum() in (0, len(y)):
            continue
        fpr, tpr, _ = metrics.roc_curve((y == i).astype(int), proba[:, i])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{classes[i]} (AUC = {metrics.auc(fpr, tpr):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hasard", line=dict(color="gray", dash="dash")))
    fig.update_layout(xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs")
    return _style(fig, "Courbe ROC" + ("" if len(classes) == 2 else " (une classe contre les autres)"))


def importance_variables(r):
    """Importances (arbres) ou coefficients (modèles linéaires). None si indisponible."""
    modele = modele_final(r)
    noms = r["variables"]
    if hasattr(modele, "feature_importances_"):
        valeurs, titre, axe = modele.feature_importances_, "Importance des variables", "Importance"
    elif hasattr(modele, "noms_termes"):
        valeurs, noms, titre, axe = modele.coef_, modele.noms_termes(noms), "Coefficients du modèle", "Coefficient"
    elif hasattr(modele, "coef_") and np.ndim(modele.coef_) <= 2 and np.shape(modele.coef_)[-1] == len(noms):
        coefs = np.asarray(modele.coef_)
        valeurs = np.abs(coefs).mean(axis=0) if coefs.ndim == 2 and coefs.shape[0] > 1 else coefs.ravel()
        titre = "Coefficients du modèle" + (" (moyenne des valeurs absolues)" if coefs.ndim == 2 and coefs.shape[0] > 1 else "")
        axe = "Coefficient"
    else:
        return None
    tableau = pd.DataFrame({"Variable": noms, axe: valeurs})
    tableau = tableau.reindex(tableau[axe].abs().sort_values().index).tail(25)
    fig = px.bar(tableau, x=axe, y="Variable", orientation="h")
    fig.update_traces(marker_color=BLEU)
    return _style(fig, titre, hauteur=max(320, 26 * len(tableau) + 130))


def courbe_cout(r):
    """Évolution du coût pendant l'apprentissage. None si le modèle n'en garde pas."""
    modele = modele_final(r)
    modele = getattr(modele, "regressor_", modele)  # régresseur à cible transformée
    for attribut, nom in (("historique_cout_", "Coût"), ("loss_curve_", "Coût"), ("historique_inertie_", "Inertie")):
        valeurs = getattr(modele, attribut, None)
        if valeurs is not None and len(valeurs) > 1:
            fig = px.line(x=np.arange(1, len(valeurs) + 1), y=valeurs, labels={"x": "Itération", "y": nom})
            fig.update_traces(line_color=BLEU)
            return _style(fig, f"{nom} au fil de l'apprentissage")
    return None


def clusters(r):
    X, etiquettes = r["X_modele"], r["etiquettes"].astype(str)
    centres = getattr(modele_final(r), "cluster_centers_", None)
    if X.shape[1] > 2:
        acp = PCA(n_components=2).fit(X)
        points = acp.transform(X)
        centres = acp.transform(centres) if centres is not None else None
        v = acp.explained_variance_ratio_ * 100
        axes = {"x": f"Composante 1 ({v[0]:.1f} %)", "y": f"Composante 2 ({v[1]:.1f} %)"}
        titre = "Groupes trouvés (projection ACP)"
    else:
        points = X if X.shape[1] == 2 else np.column_stack([X[:, 0], np.zeros(len(X))])
        axes = {"x": r["variables"][0], "y": r["variables"][1] if X.shape[1] == 2 else ""}
        titre = "Groupes trouvés"
    ordre = sorted(set(etiquettes), key=int)
    fig = px.scatter(x=points[:, 0], y=points[:, 1], color=etiquettes, labels={**axes, "color": "Groupe"},
                     opacity=0.75, category_orders={"color": ordre})
    if centres is not None:
        ys = centres[:, 1] if centres.shape[1] > 1 else np.zeros(len(centres))
        fig.add_trace(go.Scatter(x=centres[:, 0], y=ys, mode="markers", name="Centres",
                                 marker=dict(symbol="x", size=14, color="black", line=dict(width=2))))
    return _style(fig, titre)


def coude(tableau: pd.DataFrame):
    fig = go.Figure([
        go.Scatter(x=tableau["k"], y=tableau["Inertie"], mode="lines+markers", name="Inertie", line=dict(color=BLEU)),
        go.Scatter(x=tableau["k"], y=tableau["Silhouette"], mode="lines+markers", name="Silhouette", yaxis="y2", line=dict(color=ORANGE)),
    ])
    fig.update_layout(xaxis_title="Nombre de groupes k", yaxis_title="Inertie",
                      yaxis2=dict(title="Silhouette", overlaying="y", side="right", showgrid=False, tickformat=".2f"),
                      legend=dict(orientation="h", y=1.08, x=0))
    return _style(fig, "Méthode du coude et score de silhouette")


def validation_croisee(cv: dict):
    details = cv["details"]
    fig = go.Figure([go.Bar(x=details.index, y=details[c], name=c) for c in details.columns if c in ("R²", "Exactitude", "F1")])
    fig.update_layout(barmode="group", yaxis_title="Score")
    return _style(fig, f"Scores par pli (validation croisée à {cv['plis']} plis)", hauteur=360)


def comparaison(tableau: pd.DataFrame, metrique: str, plus_grand_meilleur=True):
    donnees = tableau.dropna(subset=[metrique]).sort_values(metrique, ascending=plus_grand_meilleur)
    fig = px.bar(donnees, x=metrique, y="Modèle", orientation="h", color="Implémentation", text=donnees[metrique].round(3),
                 color_discrete_map={"Manuelle (NumPy)": ORANGE, "scikit-learn": BLEU})
    fig.update_layout(yaxis=dict(categoryorder="array", categoryarray=donnees["Modèle"].tolist()))
    return _style(fig, f"Comparaison des modèles — {metrique}", hauteur=max(340, 34 * len(donnees) + 140))


def figures_resultat(r) -> dict[str, go.Figure]:
    """Toutes les figures disponibles pour un modèle (utilisé par la page et l'export)."""
    figures = {}
    if r["tache"] == "Régression":
        if len(r["variables"]) == 1:
            figures["Courbe ajustée"] = droite_regression(r)
        figures["Réel et prédit"] = reel_vs_predit(r)
        figures["Résidus"] = residus(r)
        figures["Distribution des résidus"] = distribution_residus(r)
    elif r["tache"] == "Classification":
        figures["Matrice de confusion"] = confusion(r)
        if r.get("y_proba") is not None:
            figures["Courbe ROC"] = courbe_roc(r)
    else:
        figures["Groupes"] = clusters(r)
    for nom, fabrique in (("Variables", importance_variables), ("Apprentissage", courbe_cout)):
        fig = fabrique(r)
        if fig is not None:
            figures[nom] = fig
    if r.get("cv"):
        figures["Validation croisée"] = validation_croisee(r["cv"])
    return figures
