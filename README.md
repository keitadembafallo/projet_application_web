# Atelier ML — Projet de fin de module

Master IDIA · Module « Programmation avancée pour la data science » · Année 2026/2027

Application web Python (Streamlit) qui analyse un jeu de données de bout en bout :
chargement, exploration graphique, préparation automatique des données, entraînement de 11 algorithmes de
Machine Learning, validation, visualisation des résultats et export.

## Installation et lancement

```powershell
py -3 -m venv .venv
.venv\Scripts\activate            # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur à l'adresse http://localhost:8501.
Python 3.10 ou plus récent est requis.

## Fonctionnalités (énoncé → application)

| Fonctionnalité demandée | Où dans l'application |
|---|---|
| Interface intuitive : créer, importer, extraire des données | Page **Données** : 6 jeux d'exemple, import CSV/TSV/TXT/Excel/JSON, extraction depuis scikit-learn, OpenML ou une adresse web, génération de données synthétiques, saisie manuelle |
| Représentation des données | Page **Exploration** : statistiques, histogramme, boîte à moustaches, nuage de points, barres, diagramme circulaire, matrice de nuages, projection ACP, corrélations, valeurs manquantes |
| Gestion des données | Page **Données** : type de chaque variable (nombre, catégorie, catégorie ordonnée, identifiant). Page **Préparation** : diagnostic automatique (colonnes inutiles, fuite de données, colonnes redondantes, doublons, valeurs manquantes, valeurs extrêmes, encodage) avec corrections à valider, options avancées, historique avec annulation |
| Algorithmes de Machine Learning | Page **Modèle** : la tâche est déduite du type de la variable à prédire, seuls les algorithmes adaptés sont proposés (11 au total), hyperparamètres dans les options avancées. Page **Meilleur modèle** : essaie toutes les méthodes adaptées et garde la meilleure |
| Validation des modèles | Découpage entraînement/test, validation croisée k-fold, comparaison entraînement/test (sur-apprentissage), méthode du coude |
| Visualisation des résultats | Matrice de confusion, courbe ROC, réel/prédit, résidus, importance des variables, courbe d'apprentissage, groupes, chacun avec « Comment lire ce graphique » ; explication en phrases (niveau bon / moyen / faible, alertes sur-apprentissage, fuite, classes déséquilibrées) ; page **Meilleur modèle** |
| Exportation des résultats | Page **Export** : données (CSV, Excel), métriques, prédictions, figures (HTML), modèles (.joblib), archive ZIP complète |
| Documentation et tutoriels | Page **Tutoriels**, ce README, code commenté |

## Algorithmes : implémentation hybride

| Algorithme | Tâche | Codé à la main (NumPy) | scikit-learn |
|---|---|:-:|:-:|
| Régression linéaire simple | Régression | ✔ | ✔ |
| Régression linéaire multiple | Régression | ✔ | ✔ |
| Régression polynomiale | Régression | ✔ | ✔ |
| Régression logistique | Classification | ✔ | ✔ |
| K plus proches voisins | Classification, régression | ✔ | ✔ |
| Naïf bayésien gaussien | Classification | ✔ | ✔ |
| K-means | Clustering | ✔ | ✔ |
| Arbre de décision | Classification, régression | | ✔ |
| Random Forest | Classification, régression | | ✔ |
| SVM | Classification, régression | | ✔ |
| Réseau de neurones (MLP) | Classification, régression | | ✔ |

Les algorithmes manuels sont dans `mlapp/algorithmes/`. Les tests vérifient qu'ils
retrouvent les résultats de scikit-learn.

## Organisation du code

```
app.py                  point d'entrée Streamlit (navigation, barre latérale)
vues/                   une page par fichier (accueil, données, exploration, ...)
mlapp/
  algorithmes/          algorithmes codés à la main avec NumPy
  donnees.py            création, import, extraction des jeux de données
  types_variables.py    type de chaque variable (détection automatique)
  pretraitement.py      nettoyage, diagnostic et préparation automatique
  modeles.py            catalogue des algorithmes, entraînement, prédiction
  interpretation.py     résultats expliqués en phrases simples
  evaluation.py         métriques, validation croisée, méthode du coude
  graphiques.py         figures Plotly (exploration et résultats)
  export.py             CSV, Excel, joblib, HTML, archive ZIP, rapport de session
  interface.py          composants d'interface partagés
  etat.py               état de session (jeu courant, historique, modèles)
  tutoriels.py          textes pédagogiques
datasets/               jeux d'exemple (voir datasets/README.md)
scripts/                génération des jeux d'exemple
tests/                  tests automatiques (pytest)
docs/                   plan Scrum
```

Les modules de `mlapp/` (sauf `interface.py` et `etat.py`) ne dépendent pas de
Streamlit : ils s'utilisent et se testent seuls.

## Tests

```powershell
python -m pytest tests -q
```

116 tests : équivalence manuel / scikit-learn, lecture de fichiers valides et invalides,
types de variables, préparation automatique, choix guidé des algorithmes, résultats expliqués, entraînement et export de chaque algorithme, messages d'erreur.

## Parcours de démonstration (5 minutes)

1. **Données** → exemple « Titanic (à nettoyer) ».
2. **Exploration** → barres de `survived` découpées selon `sex` ; onglet Valeurs manquantes.
3. **Préparation** → garder `survived` comme variable à prédire, lire les recommandations
   (`deck` trop incomplète, `alive` copie de la cible, `class` et `embark_town` redondantes…),
   puis « Appliquer les corrections ».
4. **Modèle** → « Prédire une variable », méthode « Régression logistique », « Entraîner » : lire l'encadré d'explication.
5. **Meilleur modèle** → « Trouver le meilleur modèle », puis « Garder ce modèle ».
6. **Export** → archive ZIP complète.

> `alive` est une copie de la cible `survived` : la laisser dans les variables donne 100 %
> d'exactitude par fuite de données. C'est un bon exemple à montrer en soutenance.

## Réutiliser un modèle exporté

```python
import joblib, pandas as pd

paquet = joblib.load("modele.joblib")      # à lancer depuis la racine du projet
nouvelles = pd.read_csv("nouvelles_donnees.csv")
print(paquet["modele"].predict(nouvelles[paquet["variables"]]))
```
