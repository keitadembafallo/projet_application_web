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
Python 3.10 ou plus récent est requis. L'export des figures en image utilise Google Chrome (via le paquet kaleido) ; sans Chrome,
les figures sont exportées en HTML.

## Inspiration SPSS

L'application s'adresse à un public sans connaissance technique en Machine Learning. Elle reprend trois principes
du logiciel SPSS :

1. **Chaque variable a un type** (nombre, catégorie, catégorie ordonnée, identifiant), comme le niveau de mesure
   de SPSS. Le type décide de ce qui est proposé ensuite : graphiques, corrections, méthodes. L'utilisateur ne voit
   jamais un choix inadapté.
2. **Préparation automatique** : l'application diagnostique les problèmes des données selon des règles fixes et
   les corrige en un bouton, « Préparer mes données ». Le détail des corrections reste modifiable dans les options
   avancées.
3. **Réglages par défaut, options avancées repliées** : chaque page montre l'essentiel ; le reste est dans un bloc
   « Options avancées », replié, qui n'affiche que des choix valides.

Le parcours suit 5 étapes : **1. Données**, **2. Exploration**, **3. Préparation**, **4. Modèle** (avec « Trouver le
meilleur modèle » et « Comparer les modèles »), **5. Export**. Charger un nouveau jeu de données efface les modèles
et résultats de l'ancien (un avertissement le signale avant), pour éviter toute confusion. La barre latérale montre la progression et chaque page se termine par
« Étape suivante → ».

## Fonctionnalités (énoncé → application)

| Fonctionnalité demandée | Où dans l'application |
|---|---|
| Interface intuitive : créer, importer, extraire des données | Page **Données** : 6 jeux d'exemple, import CSV/TSV/TXT/Excel (.xlsx, .xlsm, .xls, choix de la feuille)/JSON (séparateur et virgule décimale reconnus, fichiers enregistrés par Excel en français acceptés), extraction depuis scikit-learn, OpenML ou une adresse web, génération de données synthétiques, saisie manuelle |
| Représentation des données | Page **Exploration** : l'utilisateur choisit une ou deux variables, le graphique est choisi selon leur type (histogramme, barres avec pourcentages, nuage de points, moyenne par catégorie, barres groupées) avec une phrase de lecture. « Autres vues » : statistiques, liens entre variables (force du lien avec la variable à prédire, de 0 à 1, et matrice de corrélation de Pearson incluant les catégories à deux valeurs et les catégories ordonnées), projection ACP, valeurs manquantes, diagramme circulaire |
| Gestion des données | Page **Données** : type de chaque variable (nombre, catégorie, catégorie ordonnée, identifiant). Page **Préparation** : diagnostic automatique (colonnes inutiles, fuite de données, colonnes redondantes, doublons, valeurs manquantes, valeurs extrêmes, encodage) et préparation en un bouton ; options avancées pour choisir chaque correction ; historique avec annulation |
| Algorithmes de Machine Learning | Page **Modèle** : la tâche est déduite du type de la variable à prédire, seuls les algorithmes adaptés sont proposés (11 au total), chaque méthode choisit automatiquement ses variables sur le seul jeu d'entraînement (régression simple : la plus corrélée ; arbre et forêt : toutes ; SVM et réseau de neurones : information mutuelle ; autres : sélection pas à pas en validation croisée), désactivable dans les options avancées ; hyperparamètres dans les options avancées. K-means : nombre de groupes choisi automatiquement (silhouette la plus élevée entre 2 et 10, coude indiqué en comparaison) et annoncé. Page **Trouver le meilleur modèle** : essaie toutes les méthodes adaptées (classées par validation croisée) et garde la meilleure. Page **Comparer les modèles** : les modèles entraînés côte à côte |
| Validation des modèles | Découpage entraînement/test, validation croisée k-fold, comparaison entraînement/test (sur-apprentissage), méthode du coude |
| Visualisation des résultats | Matrice de confusion, courbe ROC, réel/prédit, résidus, importance des variables, courbe d'apprentissage, groupes, chacun avec « Comment lire ce graphique » ; explication en phrases (niveau bon / moyen / faible, alertes sur-apprentissage, fuite, classes déséquilibrées) ; comparaison des modèles entraînés en tableau (du meilleur au moins bon, toutes les métriques dans un bloc replié) |
| Exportation des résultats | Page **Export** : données (CSV, Excel), métriques, prédictions, figures (images PNG sur fond blanc ; à défaut, HTML autonome lisible sans Internet), modèles (.joblib), archive ZIP complète |
| Documentation et tutoriels | Page **Tutoriels** (parcours en 5 étapes, types de variables, métriques, fiche de chaque algorithme), ce README, code commenté |

## Algorithmes

Tous les algorithmes viennent de scikit-learn.

| Algorithme | Tâche |
|---|---|
| Régression linéaire simple | Régression |
| Régression linéaire multiple | Régression |
| Régression polynomiale | Régression |
| Régression logistique | Classification |
| K plus proches voisins | Classification, régression |
| Naïf bayésien gaussien | Classification |
| K-means | Clustering |
| Arbre de décision | Classification, régression |
| Random Forest | Classification, régression |
| SVM | Classification, régression |
| Réseau de neurones (MLP) | Classification, régression |

## Préparation automatique : valeurs manquantes

Colonne par colonne, de la moins incomplète à la plus incomplète :

- une colonne avec plus de 50 % de valeurs manquantes est retirée ;
- si les lignes sans valeur représentent au plus 5 % des lignes, ces lignes sont retirées, tant que le total des
  lignes retirées pour valeurs manquantes reste sous 5 % ; dès qu'il serait dépassé, cette colonne et les suivantes
  sont complétées comme ci-dessous ;
- sinon, les cases vides sont remplacées selon le type : la **médiane** pour un nombre, une nouvelle catégorie
  **« Inconnu »** pour une catégorie (elle garde l'information que la valeur manquait), la médiane ou la valeur la
  plus fréquente pour une catégorie ordonnée.

Les lignes sans valeur pour la variable à prédire sont toujours retirées (on ne peut pas apprendre sur elles) ;
elles ne comptent pas dans ce total.

## Limites

La préparation est calculée sur toutes les lignes, avant le découpage entraînement/test : la médiane qui
complète les valeurs manquantes et les limites des valeurs extrêmes (3 écarts-types) voient donc aussi les lignes
de test. C'est une petite fuite « de méthode ». Son effet est négligeable : sur Titanic, sur 20 découpages, la
médiane de l'âge calculée sur toutes les lignes ne s'écarte que de 0,34 an en moyenne (1 an au plus) de celle du
seul jeu d'entraînement, alors que le choix du découpage fait à lui seul varier l'exactitude de ± 3 points.
Seules ces statistiques d'ensemble sur les variables explicatives voient le jeu de test ; la variable à prédire
n'est jamais transformée. La corriger demanderait de refaire la préparation à l'intérieur de chaque découpage.

## Organisation du code

```
app.py                  point d'entrée Streamlit (navigation, barre latérale)
vues/                   une page par fichier (accueil, données, exploration, préparation, modèle, ...)
mlapp/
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

152 tests : lecture de fichiers valides et invalides,
types de variables, préparation automatique (dont la règle des valeurs manquantes), choix guidé des algorithmes, résultats expliqués, exploration guidée, force des liens entre variables, tableau de comparaison des modèles,
entraînement et export de chaque algorithme, messages d'erreur, chargement de chaque page sur chacun des 6 jeux d'exemple (avec `AppTest`)
et parcours Titanic de bout en bout. `tests/test_cas_limites.py` couvre les cas limites : fichiers mal formés,
classes très rares, variable à prédire vide, réglages impossibles, résultats périmés après un changement de données.

## Parcours de démonstration (5 minutes)

1. **Accueil** → « Titanic (à nettoyer) », « Charger ce jeu d'exemple ». Dans la page **1. Données**, le tableau
   « Vos variables » montre le type deviné de chaque colonne.
2. **2. Exploration** → choisir `sex` puis `survived` : barres groupées et la phrase « La part de « survived » = « 0 »
   va de 26 % (quand « sex » vaut « female ») à 81 % (quand « sex » vaut « male ») ». Essayer aussi `age` seule.
3. **3. Préparation** → la variable à prédire est `survived`. Lire les recommandations : `alive` **recopie la
   variable à prédire** (fuite de données, détectée automatiquement), `deck` est trop incomplète, `class` et
   `embark_town` sont redondantes… Puis « Préparer mes données » : l'encadré résume ce qui a été fait et la barre latérale coche « Données prêtes ».
4. **4. Modèle** → « Prédire une variable », méthode « Régression logistique », « Entraîner » : lire l'encadré
   d'explication. Puis « Je ne sais pas quelle méthode choisir » → la page **Trouver le meilleur modèle** essaie
   toutes les méthodes ; « Garder ce modèle ».
5. **5. Export** → archive ZIP complète.

> `alive` (« yes » / « no ») est une copie de `survived` : utilisée pour prédire, elle donnerait une exactitude
> presque parfaite, mais fausse (fuite de données). La page Préparation propose de la retirer ; si une telle
> variable est utilisée malgré tout, l'explication du modèle le signale : « « alive_yes » reproduit la variable
> à prédire ».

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
