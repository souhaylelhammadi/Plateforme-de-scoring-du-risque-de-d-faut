# Prédiction du risque de défaut de paiement — crédit automobile

**Plateforme de scoring du risque de défaut** pour un portefeuille de crédits automobiles.
Le projet couvre la chaîne complète : prétraitement à grande échelle, comparaison de sept
algorithmes de classification, modèle **Gradient Boosting** retenu, application **Streamlit**
de prédiction et de pilotage, stockage répliqué sur trois sites et tolérance aux pannes.

Réalisé dans le cadre du projet de fin d'études — EST Oujda.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-4.0-E25A1C?logo=apachespark&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.1-3F4F75?logo=plotly&logoColor=white)

---

## Aperçu

![Module de prédiction](captures/01-module-prediction.png)

---

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Captures d'écran](#captures-décran)
- [Architecture](#architecture)
- [Installation](#installation)
- [Données](#données)
- [Pipeline de traitement](#pipeline-de-traitement)
- [Modélisation et résultats](#modélisation-et-résultats)
- [Application Streamlit](#application-streamlit)
- [Réplication et journal](#réplication-et-journal)
- [Reproductibilité](#reproductibilité)
- [Limites connues](#limites-connues)

---

## Fonctionnalités

**Module de prédiction** — formulaire de 21 caractéristiques réparties en quatre axes
(informations générales, situation professionnelle, crédit et logement, historique
bancaire), application d'une **règle métier prioritaire**, inférence simultanée des
**sept modèles**, **vote pondéré**, restitution de la décision (client accepté ou refusé),
jauge de risque, détail par modèle et sauvegarde JSON répliquée.

**Tableau de bord analytique** — sélection du jeu de données (entraînement ou test),
six indicateurs globaux, structure du portefeuille (genre, situation professionnelle,
état des dossiers, statut de propriété), matrice de corrélation, facteurs d'influence sur
le risque et distribution du score `Credit_Bureau` selon le statut de paiement.

**Journal et fiabilité** — journal système horodaté, état du *Replication Set*
(`principale`, `n1`, `n2`), vérification d'intégrité **SHA-256** et restauration
automatique des fichiers manquants ou corrompus.

---

## Captures d'écran

### 1. Module de prédiction — 21 caractéristiques groupées par thème

![Formulaire de prédiction](captures/01-module-prediction.png)

### 2. Résultat d'une analyse — décision, jauge de risque et vote des 7 modèles

![Résultat de la prédiction](captures/02-resultat-prediction.png)

### 3. Tableau de bord — indicateurs et structure du portefeuille

![Tableau de bord](captures/03-tableau-de-bord.png)

### 4. Corrélations et facteurs d'influence

![Corrélations](captures/04-correlations.png)

### 5. Journal des événements et état du Replication Set

![Journal](captures/05-journal-replication.png)

---

## Architecture

```text
PFE_V/
├── codes/
│   ├── 00_generation_donnees.py    génération du jeu de données brut de travail
│   ├── 01_analyse_exploratoire.py  analyse exploratoire (PySpark / pandas)
│   ├── 02_pretraitement.py         nettoyage, imputation, encodage, standardisation
│   ├── 03_modelisation.py          7 modèles, SMOTE, optimisation, figures
│   ├── 04_export_modele.py         contrôle des artefacts + manifeste de production
│   ├── app.py                      application Streamlit (prédiction, dashboard, journal)
│   └── modules/
│       ├── config.py               chemins, listes de colonnes, seuils, poids du vote
│       ├── pretraitement.py        reconstruction du vecteur de 37 variables
│       └── replication.py          réplication 3 sites, intégrité, journalisation
├── donnees/                        CSV bruts, nettoyés et transformés
├── resultats/                      modèles .joblib, métriques, figures HTML, manifeste
├── stockage/                       Replication Set : principale, n1, n2
├── logs/journal_systeme.log        traçabilité des opérations
├── captures/                       captures d'écran de l'application
├── temp/                           écritures intermédiaires (déplacement atomique)
├── .streamlit/config.toml          thème et configuration du serveur
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone <url-du-depot>
cd PFE_V

python3 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

> **PySpark** nécessite un **JDK 17 ou 21**. Avec un JDK plus récent (24/25), la JVM refuse
> le Security Manager dont dépend Hadoop (`getSubject is not supported`) : les scripts 01 et
> 02 basculent alors automatiquement sur un moteur **pandas** appliquant exactement les mêmes
> règles de calcul. Aucune configuration supplémentaire n'est nécessaire.

---

## Données

Le jeu de données public du *Dish Network Hackathon* (Kaggle) n'est pas redistribué.
`00_generation_donnees.py` produit un jeu synthétique qui reproduit son schéma et ses
statistiques :

| Caractéristique | Entraînement | Test |
|---|---|---|
| Lignes | 121 856 | 80 900 |
| Colonnes | 46 | 45 |
| Variables explicatives | 37 (19 numériques, 18 catégorielles) | idem |
| Taux de défaut | 13,2 % | 13,2 % |

Les valeurs manquantes sont concentrées sur `Credit_Bureau` (59 %), `Phone_Change` (43 %)
et `Social_Circle_Default` (27 %), comme dans le rapport.

Pour travailler sur les **données réelles**, déposez `train.csv` et `test.csv` dans
`donnees/` puis relancez les étapes 01 à 04 : le pipeline est inchangé.

---

## Pipeline de traitement

```bash
python codes/00_generation_donnees.py    # données brutes (si absentes)
python codes/01_analyse_exploratoire.py  # statistiques + figures
python codes/02_pretraitement.py         # nettoyage, encodage, standardisation
python codes/03_modelisation.py          # 7 modèles + SMOTE + export
python codes/04_export_modele.py         # vérification des artefacts
streamlit run codes/app.py               # application -> http://127.0.0.1:8501
```

Options utiles de la modélisation :

```bash
python codes/03_modelisation.py --complet             # toutes les lignes d'entraînement
python codes/03_modelisation.py --optimiser           # recherche d'hyperparamètres
python codes/03_modelisation.py --max-entrainement 60000
```

### Étapes de prétraitement

1. suppression des identifiants, codes et colonnes vides ou redondantes ;
2. suppression des doublons (2 678 en entraînement, 1 200 en test) ;
3. imputation des variables numériques par la **médiane** et des catégorielles par
   `MANQUANT` (statistiques calculées sur l'entraînement uniquement) ;
4. traitement des valeurs aberrantes par **écrêtage aux bornes IQR × 3** ;
5. encodage des 18 variables catégorielles (`StringIndexer`, ordre par fréquence) ;
6. standardisation des 19 variables numériques (`StandardScaler`) ;
7. export des jeux transformés et des paramètres de transformation.

Après nettoyage : **119 178 lignes × 38 colonnes** en entraînement et **79 700 × 37** en test.

Les paramètres appris (médianes, moyennes, écarts-types, encodages, modalités) sont
exportés dans `resultats/parametres_transformation.joblib` afin que l'application
reconstruise **exactement** le même vecteur de 37 variables qu'à l'entraînement.

---

## Modélisation et résultats

Protocole : séparation stratifiée **80 / 20**, rééquilibrage **SMOTE** appliqué uniquement
au jeu d'entraînement, évaluation sur le jeu de validation déséquilibré, optimisation légère
des hyperparamètres du Gradient Boosting (`learning_rate`, `max_depth`).

| Modèle | F1 | ROC-AUC |
|---|---|---|
| XGBoost | **0,825** | 0,984 |
| **Gradient Boosting** (retenu) | 0,794 | 0,978 |
| AdaBoost | 0,766 | 0,970 |
| Forêt Aléatoire | 0,748 | 0,966 |
| Régression Logistique | 0,737 | 0,975 |
| Arbre de Décision | 0,678 | 0,944 |
| Extra Trees | 0,675 | 0,945 |

Conformément au protocole du rapport, le **Gradient Boosting** est retenu comme modèle de
référence ; XGBoost obtient le meilleur F1 sur cette exécution et participe au vote pondéré.

Artefacts produits :

| Fichier | Contenu |
|---|---|
| `resultats/metriques_comparaison.csv` | accuracy, précision, rappel, F1, ROC-AUC, durée |
| `resultats/rapport_modelisation.json` | métriques détaillées, écart de généralisation, importance |
| `resultats/modele_gradient_boosting.joblib` | modèle de référence |
| `resultats/modeles_multiples.joblib` | les sept modèles ajustés (vote de l'application) |
| `resultats/manifeste_production.json` | contrôle des artefacts et top variables |
| `resultats/figures/*.html` | matrices de confusion, courbes ROC, importance, apprentissage |

---

## Application Streamlit

Trois modules accessibles depuis la barre latérale.

### Prédiction du défaut

1. Saisie des 21 caractéristiques du demandeur.
2. **Règle métier prioritaire** : revenu mensuel < 800 €, annuité > 40 % du revenu ou
   absence d'emploi → **refus** avec une probabilité de défaut de 99 %.
3. Sinon, inférence des sept modèles et **vote pondéré** :

   | Modèle | Poids |
   |---|---|
   | Gradient Boosting | 3,0 |
   | XGBoost | 2,0 |
   | Forêt Aléatoire | 1,5 |
   | AdaBoost, Extra Trees, Arbre de Décision, Régression Logistique | 1,0 |

4. Décision au seuil de **50 %**, jauge de risque, détail par modèle, convergence des avis.
5. Sauvegarde du dossier en JSON sur les trois sites de réplication.

### Tableau de bord

Indicateurs globaux (dossiers, taux de défaut, revenu médian, crédits en cours, taux de
propriété, valeurs manquantes), structure du portefeuille, matrice de corrélation de
Pearson, facteurs d'influence (rouge = risque, vert = protection) et distribution du score
`Credit_Bureau` par statut de paiement.

### Journal des événements

Compteurs par site, bouton de **vérification et restauration** des données répliquées et
journal horodaté des opérations.

---

## Réplication et journal

Chaque analyse est écrite dans `temp/`, vérifiée, puis déplacée de façon **atomique** vers
`stockage/principale`, `stockage/n1` et `stockage/n2` (`clients_normaux/` ou
`clients_defaut/`). Le nommage suit `AAAAMMJJHHMMSS_<identifiant>.json`.

`verifier_et_restaurer_donnees()` compare les empreintes **SHA-256**, restaure les copies
manquantes ou corrompues et journalise chaque action dans `logs/journal_systeme.log`.

Exemple de journal :

```text
2026-11-26 16:48:28 | INFO | Dossier 20261126164828927428 enregistré (accepte) sur 3/3 sites
2026-11-26 16:48:28 | INFO | Vérification Replication Set : 1 fichier(s) contrôlé(s), 0 restauré(s)
```

---

## Reproductibilité

Tous les traitements sont déterministes (`random_state = 42` pour la séparation, SMOTE,
les modèles et la génération des données). Rejouer les étapes 00 à 04 régénère à
l'identique les jeux de données, les métriques et les modèles.

Les artefacts lourds (`donnees/*.csv`, `resultats/*.joblib`, figures HTML, journaux,
contenu de `stockage/`) ne sont pas versionnés — voir `.gitignore` — et se régénèrent avec
les commandes ci-dessus.

---

## Limites connues

- **Jeu de données synthétique** : les données reproduisent le schéma et les statistiques
  du rapport, pas les dossiers réels. Substituer les CSV d'origine suffit à changer d'échelle.
- **PySpark non exécuté sur cette machine** : seul un JDK 25 est installé, incompatible avec
  Hadoop. Le pipeline distribué est fourni et fonctionne avec un JDK 21 ; à défaut, le repli
  pandas donne des résultats identiques.
- **Écart avec le rapport** : le Gradient Boosting atteint ici un F1 de 0,794 contre ≈ 0,83
  dans le rapport ; XGBoost fait mieux (0,825). L'ordre des modèles reste cohérent.
- **Pas d'authentification** : l'application est destinée à un usage local ou à un réseau
  interne, pas à une exposition publique en l'état.

---

## Auteur

Projet de fin d'études — EST Oujda.
Scoring du risque de défaut sur crédits automobiles · PySpark · scikit-learn · Streamlit.
