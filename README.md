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

L'application s'ouvre à l'adresse http://localhost:8501. Python 3.10 ou plus récent est requis.
L'export des figures en PNG utilise Google Chrome ; sans Chrome, elles sont exportées en HTML.

## Parcours

L'application vise un public sans connaissance technique : chaque variable a un type (nombre, catégorie,
catégorie ordonnée, identifiant) qui décide des graphiques, corrections et méthodes proposés ; chaque page
applique des réglages par défaut et range le reste dans des « Options avancées ».

| Étape | Ce qu'on y fait |
|---|---|
| **1. Données** | 6 jeux d'exemple, import CSV/TSV/TXT/Excel/JSON, extraction (scikit-learn, OpenML, adresse web), données synthétiques, saisie manuelle |
| **2. Exploration** | une ou deux variables : le graphique adapté s'affiche avec une phrase de lecture ; statistiques, corrélations, ACP, valeurs manquantes |
| **3. Préparation** | diagnostic automatique (fuite de données, doublons, valeurs manquantes, valeurs extrêmes, encodage…) et correction en un bouton, avec annulation |
| **4. Modèle** | entraîner une méthode, « Trouver le meilleur modèle » (toutes les méthodes adaptées), « Comparer les modèles » ; résultats expliqués en phrases |
| **5. Export** | données, résultats, modèles (.joblib), figures en PNG, archive ZIP complète |

La page **Tutoriels** explique le parcours et chaque algorithme. Le thème clair ou sombre se choisit dans le menu
de Streamlit (⋮ → *Settings*).

## Algorithmes

Tous viennent de scikit-learn.

| Algorithme | Tâche |
|---|---|
| Régression linéaire simple, multiple, polynomiale | Régression |
| Régression logistique, Naïf bayésien gaussien | Classification |
| K plus proches voisins, Arbre de décision, Random Forest, SVM, Réseau de neurones (MLP) | Classification, régression |
| K-means | Clustering |

## Organisation du code

```
app.py              point d'entrée Streamlit (navigation, barre latérale)
vues/               une page par fichier
mlapp/              logique : données, types de variables, préparation, modèles, évaluation,
                    interprétation, graphiques, export, thème
datasets/           jeux d'exemple
tests/              tests automatiques (pytest)
rapport/            rapport du projet (rapport.pdf)
```

## Tests

```powershell
python -m pytest tests -q
```

## Démonstration (5 minutes)

1. **Accueil** → « Titanic (à nettoyer) », « Charger ce jeu d'exemple ».
2. **2. Exploration** → `sex` puis `survived` : barres groupées et phrase de lecture.
3. **3. Préparation** → variable à prédire `survived`, puis « Préparer mes données » : `alive`, copie de la
   variable à prédire, est repérée comme fuite de données et retirée.
4. **4. Modèle** → « Régression logistique », « Entraîner », puis « Je ne sais pas quelle méthode choisir » pour
   trouver le meilleur modèle.
5. **5. Export** → une figure en PNG, puis l'archive ZIP complète.

## Réutiliser un modèle exporté

```python
import joblib, pandas as pd

paquet = joblib.load("modele.joblib")      # à lancer depuis la racine du projet
nouvelles = pd.read_csv("nouvelles_donnees.csv")
predictions = paquet["modele"].predict(nouvelles[paquet["variables"]])
if paquet["encodeur"] is not None:         # classification : retrouver le nom des classes
    predictions = paquet["encodeur"].inverse_transform(predictions)
print(predictions)
```

Les nouvelles données doivent avoir les colonnes des données **préparées** (par exemple `sex_male`), comme le
fichier « Données préparées » de la page Export.
