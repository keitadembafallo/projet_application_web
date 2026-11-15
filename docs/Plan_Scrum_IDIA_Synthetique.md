# Plan Scrum — Projet ML IDIA

**Équipe :** 4 membres (M1 à M4, noms à attribuer)  
**Durée :** 14 jours — 2 sprints de 7 jours  
**Stack :** Python, Streamlit, pandas, scikit-learn  
**Implémentation :** hybride (algorithmes manuels à confirmer avec l'enseignante)  
**Livrables :** application, dépôt GitHub, README, rapport PDF, démonstration.

## 1. Répartition du travail

| Membre | Développement | Algorithmes | Rapport |
|---|---|---|---|
| **M1** | Interface Streamlit, statistiques, graphiques | Régressions linéaires simple, multiple et polynomiale | Interface, régressions, captures |
| **M2** | Import CSV/Excel/exemples, nettoyage, encodage, normalisation, export CSV | Régression logistique, KNN | Données, prétraitement, modèles |
| **M3** | Évaluation, métriques, tests de classification | Arbre de décision, Random Forest, Naive Bayes | Classification, évaluation, tests |
| **M4** | Clustering, sauvegarde des modèles, export de graphiques | SVM, K-means, réseau de neurones | Modèles, clustering, export |

**Tous :** développement, tests, intégration GitHub, rédaction du rapport et démonstration.  


## 2. Product Backlog (tâches prioritaires)

| ID | Travail | Responsable |
|---|---|---|
 | 01 | Interface, navigation, exploration graphique | M1 |
| 02 | Chargement CSV/Excel/exemples et prétraitement | M2 |
| 03 | Régressions simple, multiple et polynomiale | M1 |
| 04 | Régression logistique et KNN | M2 |
| 05 | Arbre de décision, Random Forest, Naive Bayes | M3 |
| 06 | SVM, K-means, réseau de neurones | M4 |
| 07 | Métriques et validation des modèles | M3 + contribution de tous |
| 08 | Export données, résultats, figures et modèles | M2 + M4 |
| 09 | Tests, intégration et correction des bugs | Tous |
| 10 | Documentation + rapport PDF progressif | Tous |

**Après la version de base, si le temps le permet :** comparaison automatique des modèles, réglage avancé des paramètres et améliorations d'interface.

## 3. 🗓️ Planning Scrum (14 jours)

**Sprint 1 : J1 à J7** | **Sprint 2 : J8 à J14**  
**Responsables : M1, M2, M3, M4** (à attribuer au démarrage).

| ID | Tâche et ce qu'il faut faire | Resp. | Jours |
|---|---|---|---|
| S1-1 | **Initialisation du projet** : dépôt GitHub, structure Python, `requirements.txt`, base Streamlit et règles d'intégration. | M1 | J1 |
| S1-2 | **Importation des données** : charger CSV/Excel, proposer des jeux d'exemple et contrôler les fichiers. | M2 | J1–J3 |
| S1-3 | **Interface et exploration** : navigation, aperçu des données, statistiques et graphiques. | M1 | J2–J5 |
| S1-4 | **Prétraitement** : valeurs manquantes, doublons, encodage, normalisation et découpage train/test. | M2 | J3–J6 |
| S1-5 | **Régressions** : linéaire simple, multiple, polynomiale et logistique ; entraînement et prédiction. | M3 | J2–J5 |
| S1-6 | **Classification** : arbre de décision, Naive Bayes et KNN ; entraînement et prédiction. | M4 | J2–J5 |
| S1-7 | **Modèles complémentaires** : SVM et Random Forest, avec paramètres de base. | M3 | J5–J7 |
| S1-8 | **Clustering** : K-means, affichage des clusters et premier indicateur d'évaluation. | M4 | J5–J7 |
| S1-9 | **Intégration et revue Sprint 1** : connecter les modules disponibles, tester un parcours complet et corriger les blocages. | Tous | J6–J7 |
| S2-1 | **Réseaux de neurones** : modèle simple (MLP), entraînement et prédiction. | M4 | J8–J10 |
| S2-2 | **Évaluation des modèles** : métriques de régression/classification et graphiques comparatifs. | M3 | J8–J10 |
| S2-3 | **Visualisation des résultats** : matrices de confusion, courbes, prédictions et affichage dans Streamlit. | M1 | J8–J11 |
| S2-4 | **Exportation** : résultats CSV, graphiques et sauvegarde des modèles entraînés. | M2 | J8–J11 |
| S2-5 | **Connexion de tous les algorithmes** : sélection du problème et du modèle depuis l'interface, messages d'erreur et cohérence du parcours. | M1 + M3 | J10–J12 |
| S2-6 | **Tests et robustesse** : fichiers invalides, valeurs manquantes, petits jeux de données et vérification de tous les modèles. | M2 + M4 | J10–J12 |
| S2-7 | **Documentation utilisateur** : installation, lancement, utilisation et exemples. | M1 + M2 | J11–J12 |
| S2-8 | **Résultats et limites** : comparer les algorithmes sur les jeux d'exemple, relever les limites et conserver les figures. | M3 + M4 | J11–J12 |
| S2-9 | **Finalisation du rapport PDF** : rassembler les sections, uniformiser la présentation, vérifier les captures et exporter en PDF. | Tous | J12–J13 |
| S2-10 | **Livraison** : test final sur installation propre, dépôt GitHub à jour et démonstration de l'application. | Tous | J14 |

> **Implémentation hybride :** décider dès J1 quels algorithmes sont codés manuellement et lesquels utilisent `scikit-learn`, en respectant les consignes du professeur. Chaque membre documente ses choix.

---

## 4. 📝 Rapport PDF : chaque membre rédige sa partie

| Section | Rédacteur | Échéance |
|---|---|---|
|
| Architecture de l'application et interface Streamlit | M1 | J3–J7 |
| Importation, description et prétraitement des données | M2 | J3–J7 |
| Régressions, SVM, Random Forest et évaluation | M3 | J5–J11 |
| Arbre de décision, Naive Bayes, KNN, K-means et réseaux de neurones | M4 | J5–J11 |
| Visualisations et expérience utilisateur | M1 | J9–J12 |
| Exportation, tests des données et documentation | M2 | J9–J12 |
| Résultats expérimentaux, métriques et limites | M3 + M4 | J10–J12 |
| Conclusion, relecture, mise en forme et export PDF | Tous | J12–J13 |

**Règle :** chacun rédige au fur et à mesure, en ajoutant explications courtes, captures utiles et résultats de ses fonctionnalités. Le rapport ne commence pas à J13.

---

## 5. ✅ Checklist finale

- [ ] Application Streamlit exécutable et dépôt GitHub à jour
- [ ] Import CSV, Excel et jeux de données d'exemple
- [ ] Exploration, visualisations et prétraitement fonctionnels
- [ ] Régressions simple, multiple, polynomiale et logistique
- [ ] Arbre de décision, Naive Bayes, SVM, Random Forest et KNN
- [ ] K-means et réseau de neurones
- [ ] Évaluation et visualisation des résultats
- [ ] Export des résultats, graphiques et modèles
- [ ] Tests d'intégration et documentation d'installation/utilisation
- [ ] Rapport PDF complet avec contribution des 4 membres
- [ ] Démonstration finale préparée
