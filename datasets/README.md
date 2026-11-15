# Jeux de données de test

Ces fichiers sont générés par `scripts/generate_datasets.py`. Les jeux distants ne sont jamais remplacés par des données fictives : le script affiche un avertissement explicite si leur source est indisponible.

| Dataset | Source | Problème ML | Variable cible | État | Algorithmes à tester |
| --- | --- | --- | --- | --- | --- |
| `clean/iris.csv` | [scikit-learn Iris](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset) | Classification multiclasse | `target` | Propre | KNN, SVM, Naive Bayes, arbre de décision, Random Forest, régression logistique, réseau de neurones |
| `clean/wine.csv` | [scikit-learn Wine](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-dataset) | Classification, clustering | `target` | Propre | KNN, SVM, Random Forest, K-means |
| `clean/diabetes.csv` | [scikit-learn Diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) | Régression | `target` | Propre | Régression linéaire simple, multiple et polynomiale |
| `clean/california_housing.csv` | [scikit-learn California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) | Régression | `median_house_value` | Propre | Régression linéaire, Random Forest, réseau de neurones |
| `raw/iris_dirty.csv` | Iris scikit-learn, perturbé de façon déterministe | Prétraitement, classification | `target` | Brut : valeurs manquantes, doublons, valeurs aberrantes | Imputation, suppression des doublons et traitement des valeurs aberrantes, puis classification |
| `raw/titanic.csv` | [seaborn-data Titanic](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv) | Prétraitement, classification | `survived` | Brut : valeurs manquantes et variables catégorielles conservées | Encodage, imputation, régression logistique, arbre de décision, Random Forest |

## Régénération

Depuis la racine du projet, exécuter :

```powershell
py -3 scripts/generate_datasets.py
```

Le script réécrit les mêmes fichiers à chaque exécution. La graine `2026` garantit que `iris_dirty.csv` est identique d'une exécution à l'autre.
