"""Textes pédagogiques : guide d'utilisation et fiche de chaque algorithme."""

GUIDE = """
### Le parcours en 5 étapes

La barre latérale montre où vous en êtes : données chargées, données prêtes, modèle entraîné.
En bas de chaque page, « Étape suivante → » vous emmène plus loin.

1. **Données** — choisissez un jeu d'exemple, importez un fichier (CSV, Excel, JSON), extrayez un jeu
   depuis scikit-learn, OpenML ou une adresse web, ou créez vos propres données. Vérifiez ensuite le type
   de chaque variable dans le tableau « Vos variables ».
2. **Exploration** — choisissez une ou deux variables : l'application affiche le graphique adapté à leur type
   (histogramme, barres, nuage de points, moyenne par catégorie, barres groupées) et une phrase pour le lire.
   Dans « Autres vues », l'onglet « Liens entre variables » classe les variables selon la force de leur lien avec
   la variable à prédire, de 0 (aucun lien) à 1 (lien parfait), et montre la matrice de corrélation.
3. **Préparation** — l'application repère les problèmes (colonnes inutiles, colonne qui recopie la variable à
   prédire, valeurs manquantes, doublons, valeurs extrêmes, catégories à transformer). « Préparer mes données »
   les corrige en un clic ; un seul « Annuler » défait l'ensemble. Les options avancées permettent de choisir
   chaque correction.
4. **Modèle** — choisissez « Prédire une variable » ou « Trouver des groupes ». Le type de la variable à prédire
   décide de la tâche et seules les méthodes adaptées sont proposées. Toutes les variables utilisables sont prises ;
   « Choisir les variables » permet d'en retirer. Les résultats sont expliqués en phrases.
   Vous hésitez ? « Trouver le meilleur modèle » essaie toutes les méthodes adaptées et garde la meilleure.
5. **Export** — téléchargez les données préparées, les résultats, les prédictions, les graphiques et les modèles.

### Les 4 types de variables

Le type d'une variable décide de ce que l'application propose : graphiques, corrections, méthodes.
Il est deviné automatiquement ; corrigez-le dans la page Données si besoin.

| Type | Ce que c'est | Exemples | Ce que l'application en fait |
|---|---|---|---|
| **Nombre** | une quantité mesurable | âge, prix, température | histogramme ; manquants complétés par la médiane ; à prédire : régression |
| **Catégorie** | des groupes sans ordre | sexe, ville, couleur | barres ; manquants remplacés par la catégorie « Inconnu » ; transformée en colonnes 0/1 ; à prédire : classification |
| **Catégorie ordonnée** | des groupes avec un ordre | petit < moyen < grand, classe 1 < 2 < 3 | comme une catégorie, mais codée 0, 1, 2… dans l'ordre |
| **Identifiant** | un numéro qui se suit (1, 2, 3…) ou un texte différent à chaque ligne | numéro de passager, nom | ignorée : elle n'aide pas à prédire |

Une colonne de nombres entiers avec 5 valeurs différentes ou moins (0/1, 1 à 5…) est vue comme une catégorie.

Valeurs manquantes : une colonne vide à plus de 50 % est retirée ; si les lignes sans valeur font au plus 5 %
des données, ces lignes sont retirées ; sinon les cases vides sont complétées comme l'indique le tableau.
Au total, pas plus de 5 % des lignes ne sont retirées pour des valeurs manquantes : au-delà, les colonnes
restantes sont complétées.

### Quelle tâche choisir ?

| Vous voulez prédire… | Tâche | Exemple |
|---|---|---|
| un **nombre** | Régression | le prix d'un logement |
| une **catégorie** | Classification | l'espèce d'une fleur, survie ou non |
| rien : trouver des **groupes** | Clustering | des profils de vins |

### Lire les métriques

**Régression** — *R²* : part de la variance expliquée (1 = parfait, 0 = pas mieux que la moyenne).
*MAE* : erreur absolue moyenne, dans l'unité de la cible. *RMSE* : comme la MAE mais pénalise davantage les grosses erreurs.

**Classification** — *Exactitude* : part de prédictions correctes. *Précision* : parmi les prédictions d'une classe,
part de vraies. *Rappel* : parmi les vrais cas d'une classe, part retrouvée. *F1* : moyenne harmonique des deux.
*AUC* : capacité à classer un cas positif avant un cas négatif (0,5 = hasard, 1 = parfait).

**Clustering** — *Inertie* : somme des distances au carré aux centres (plus faible = groupes plus compacts).
*Silhouette* : entre −1 et 1, plus élevé = groupes mieux séparés. *Davies-Bouldin* : plus faible = mieux.

### Éviter les pièges

- **Sur-apprentissage** : si le score d'entraînement est bien supérieur au score de test, le modèle a mémorisé
  les données. Simplifiez-le (profondeur, degré, nombre de neurones) ou régularisez.
- **Validation croisée** : un seul découpage entraînement/test peut être chanceux. La validation croisée à k plis
  répète l'évaluation k fois et donne une moyenne et un écart-type.
- **Standardisation** : KNN, SVM, K-means, régression logistique et réseaux de neurones sont sensibles à l'échelle
  des variables. L'option « Standardiser » de la page Modèle (options avancées) est ajustée sur le seul jeu d'entraînement,
  ce qui évite toute fuite d'information vers le jeu de test.
"""

ALGORITHMES = {
    "Régression linéaire simple": r"""
**Principe.** On cherche la droite $y = a\,x + b$ qui passe au plus près des points, en minimisant la somme
des carrés des écarts verticaux (moindres carrés).

$$a = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2}, \qquad b = \bar y - a\,\bar x$$

**Hyperparamètres.** Aucun : $a$ et $b$ sont calculés directement par les formules ci-dessus.

**Atouts.** Très simple, rapide, interprétable : $a$ est l'effet d'une unité de $x$ sur $y$.
**Limites.** Une seule variable ; suppose une relation linéaire ; sensible aux valeurs aberrantes.
""",
    "Régression linéaire multiple": r"""
**Principe.** Généralisation à plusieurs variables : $\hat y = b + w_1 x_1 + \dots + w_p x_p$.
Sous forme matricielle, la solution des moindres carrés est l'**équation normale** :

$$\hat\theta = (X^\top X)^{-1} X^\top y$$

La **descente de gradient** arrive au même résultat par petits pas :
$\theta \leftarrow \theta - \alpha \,\frac{1}{n} X^\top (X\theta - y)$.

**Atouts.** Coefficients interprétables, entraînement instantané.
**Limites.** Relation supposée linéaire ; variables très corrélées = coefficients instables.
""",
    "Régression polynomiale": r"""
**Principe.** On ajoute aux variables leurs puissances et leurs produits ($x^2$, $x_1 x_2$, …) jusqu'au degré
choisi, puis on applique une régression linéaire sur ces nouvelles colonnes. Le modèle reste linéaire par
rapport aux coefficients, mais peut suivre une courbe.

$$\hat y = b + w_1 x + w_2 x^2 + \dots + w_d x^d$$

**Hyperparamètre clé.** Le **degré** : trop faible, le modèle sous-apprend ; trop élevé, il sur-apprend
(excellent en entraînement, mauvais en test).
**Limites.** Le nombre de termes explose avec le nombre de variables et le degré.
""",
    "Régression logistique": r"""
**Principe.** Malgré son nom, c'est un algorithme de **classification**. Un score linéaire est transformé
en probabilité par la fonction sigmoïde (softmax s'il y a plus de deux classes) :

$$P(y=1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}$$

Les poids minimisent l'**entropie croisée** par descente de gradient.

**Hyperparamètres.** Itérations, *C* : inverse de la régularisation L2 (plus *C* est petit, plus la taille des poids est limitée).
**Atouts.** Probabilités bien calibrées, rapide, interprétable.
**Limites.** Frontière de décision linéaire.
""",
    "Arbre de décision": r"""
**Principe.** L'arbre pose une suite de questions du type « variable ≤ seuil ? ». À chaque nœud, il choisit
la question qui rend les deux sous-groupes les plus purs, selon l'indice de **Gini** ou l'**entropie** :

$$\text{Gini} = 1 - \sum_k p_k^2 \qquad \text{Entropie} = -\sum_k p_k \log_2 p_k$$

En régression, il minimise la variance dans chaque feuille.

**Hyperparamètres.** Profondeur maximale, exemples minimum pour diviser, exemples minimum par feuille.
**Atouts.** Lisible comme un organigramme, aucune normalisation nécessaire, gère les relations non linéaires.
**Limites.** Sur-apprend facilement s'il n'est pas limité ; instable (un petit changement de données change l'arbre).
""",
    "Naïf bayésien (gaussien)": r"""
**Principe.** On applique le théorème de Bayes en supposant — naïvement — que les variables sont
indépendantes à l'intérieur de chaque classe :

$$P(c \mid x) \propto P(c)\,\prod_j P(x_j \mid c), \qquad
P(x_j \mid c) = \frac{1}{\sqrt{2\pi\sigma_{cj}^2}}\exp\!\left(-\frac{(x_j-\mu_{cj})^2}{2\sigma_{cj}^2}\right)$$

L'apprentissage consiste simplement à calculer une moyenne et une variance par classe et par variable.

**Atouts.** Extrêmement rapide, fonctionne avec peu de données, peu d'hyperparamètres.
**Limites.** L'hypothèse d'indépendance est rarement vraie ; suppose des variables de loi normale.
""",
    "Support Vector Machine (SVM)": r"""
**Principe.** Le SVM cherche l'hyperplan qui sépare les classes avec la **marge** la plus large possible.
Seuls les points les plus proches de la frontière — les *vecteurs de support* — la déterminent.

$$\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \xi_i \quad\text{avec}\quad y_i(w^\top x_i + b) \ge 1-\xi_i$$

L'**astuce du noyau** (RBF, polynomial) permet des frontières courbes sans calculer explicitement de nouvelles variables.

**Hyperparamètres.** *C* : grand = peu d'erreurs tolérées (risque de sur-apprentissage). *Noyau* et *gamma* :
forme et portée de la frontière.
**Atouts.** Très efficace en grande dimension. **Limites.** Lent sur de gros jeux de données ; standardisation indispensable.
""",
    "Random Forest": r"""
**Principe.** Une forêt entraîne de nombreux arbres de décision, chacun sur un échantillon tiré au hasard
avec remise (*bagging*) et en ne testant qu'un sous-ensemble aléatoire de variables à chaque division.
La prédiction est le **vote majoritaire** (classification) ou la **moyenne** (régression) des arbres.

**Hyperparamètres.** Nombre d'arbres, profondeur maximale, variables testées par division.
**Atouts.** Robuste, peu de réglages, fournit l'importance des variables, sur-apprend bien moins qu'un arbre seul.
**Limites.** Moins interprétable qu'un arbre unique ; plus lent et plus lourd.
""",
    "K plus proches voisins (KNN)": r"""
**Principe.** Pour prédire un nouveau point, on cherche ses $k$ exemples d'entraînement les plus proches
et on prend la classe majoritaire (ou la moyenne en régression). Il n'y a pas d'apprentissage : le modèle
mémorise les données.

$$d_{\text{euclidienne}}(a,b) = \sqrt{\sum_j (a_j-b_j)^2} \qquad d_{\text{Manhattan}}(a,b) = \sum_j \lvert a_j-b_j\rvert$$

**Hyperparamètres.** $k$ : petit = frontière irrégulière (sur-apprentissage), grand = frontière lissée.
Distance, pondération des voisins par l'inverse de la distance.
**Atouts.** Intuitif, aucune hypothèse sur les données.
**Limites.** Prédiction lente sur de gros volumes ; standardisation indispensable ; souffre en grande dimension.
""",
    "K-means": r"""
**Principe.** Algorithme **non supervisé** : pas de variable cible. Il répartit les données en $k$ groupes :

1. choisir $k$ centres initiaux (méthode *k-means++* : centres éloignés les uns des autres) ;
2. affecter chaque point au centre le plus proche ;
3. déplacer chaque centre à la moyenne de ses points ;
4. répéter 2 et 3 jusqu'à ce que les centres ne bougent plus.

Il minimise l'**inertie** : $\;J = \sum_{c=1}^{k}\sum_{x \in G_c} \lVert x - \mu_c \rVert^2$.

**Choisir k.** La **méthode du coude** trace l'inertie selon $k$ : on retient le $k$ à partir duquel le gain
devient faible. Le score de **silhouette** confirme ce choix.
**Limites.** Il faut fixer $k$ ; suppose des groupes sphériques de taille comparable ; sensible à l'échelle.
""",
    "Réseau de neurones (MLP)": r"""
**Principe.** Un perceptron multicouche empile des couches de neurones. Chaque neurone calcule une somme
pondérée de ses entrées puis applique une fonction d'activation non linéaire :

$$a^{(l)} = f\!\left(W^{(l)} a^{(l-1)} + b^{(l)}\right), \qquad \text{ReLU}(z) = \max(0, z)$$

Les poids sont ajustés par **rétropropagation du gradient** : l'erreur de sortie est propagée vers l'arrière
pour corriger chaque poids, époque après époque.

**Hyperparamètres.** Nombre et taille des couches cachées, activation, taux d'apprentissage, régularisation
*alpha*, nombre d'époques maximum (500 par défaut).
**Arrêt anticipé.** Avec assez de lignes (environ 300 d'entraînement), 10 % d'entre elles sont mises de côté :
l'apprentissage s'arrête quand le score sur ces lignes ne progresse plus pendant 10 époques, et le réseau garde
son meilleur état. Il apprend ainsi plus vite et colle moins aux données d'entraînement. Sur un petit jeu, cette
part serait trop petite pour juger : le réseau apprend alors jusqu'à ce que son erreur ne baisse plus.
**Atouts.** Peut approcher des relations très complexes.
**Limites.** Demande plus de données et de réglages ; peu interprétable ; standardisation indispensable.
""",
}
