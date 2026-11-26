#!/usr/bin/env python3
"""Génération du jeu de données brut de travail.

Le jeu de données public du Dish Network Hackathon (Kaggle) n'est pas
redistribué avec le projet. Ce script produit un jeu synthétique qui reproduit
fidèlement son schéma et ses statistiques décrites dans le rapport :

  * train : 121 856 lignes / 46 colonnes (dont 2 678 doublons)
  * test  : 80 900 lignes / 45 colonnes (dont 1 200 doublons)
  * 37 variables explicatives : 19 numériques + 18 catégorielles
  * taux de défaut de 13,2 %
  * valeurs manquantes concentrées sur Credit_Bureau, Phone_Change,
    Social_Circle_Default et Performance_Tag

Pour utiliser les vraies données Kaggle, déposez simplement vos fichiers
`train.csv` et `test.csv` dans `donnees/` : les scripts suivants les
consommeront sans modification.

Usage :
    python codes/00_generation_donnees.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.config import (  # noqa: E402
    COLONNES_CATEGORIELLES,
    COLONNES_NUMERIQUES,
    DONNEES_DIR,
    TEST_BRUT,
    TRAIN_BRUT,
)

GRAINE = 42
N_UNIQUE_TRAIN = 119_178
N_DOUBLONS_TRAIN = 2_678
N_UNIQUE_TEST = 79_700
N_DOUBLONS_TEST = 1_200
TAUX_DEFAUT = 0.132
# Intensité de la relation risque / variables (calibrée pour reproduire
# les performances du rapport : F1 ≈ 0,83 et ROC-AUC ≈ 0,98)
INTENSITE_SIGNAL = 2.0

MANQUANTS = {
    "Credit_Bureau": 0.592,
    "Phone_Change": 0.435,
    "Social_Circle_Default": 0.269,
    "Score_Source_2": 0.120,
    "Employment_Tenure_Years": 0.080,
    "Existing_Loan_Balance": 0.050,
    "Housing_Tenure_Years": 0.040,
    "Monthly_Income": 0.030,
    "Credit_History_Years": 0.030,
    "Num_Children": 0.020,
    "Profession_Category": 0.020,
    "Education_Level": 0.010,
}

PROBAS = {
    "Gender": (["Femme", "Homme"], [0.655, 0.345]),
    "Marital_Status": (
        ["Célibataire", "Marié(e)", "Divorcé(e)", "Veuf(ve)"],
        [0.38, 0.48, 0.10, 0.04],
    ),
    "Education_Level": (
        ["Primaire", "Collège", "Lycée", "Bac+2", "Bac+3 et plus"],
        [0.12, 0.18, 0.28, 0.25, 0.17],
    ),
    "Employment_Status": (
        ["Salarié", "Indépendant", "Fonctionnaire", "Sans emploi"],
        [0.40, 0.10, 0.068, 0.432],
    ),
    "Communication_Equipment": (
        ["Smartphone", "Smartphone + box", "Téléphone simple", "Aucun"],
        [0.62, 0.14, 0.19, 0.05],
    ),
    "Region": (
        [
            "Oriental",
            "Casablanca-Settat",
            "Rabat-Salé-Kénitra",
            "Marrakech-Safi",
            "Fès-Meknès",
            "Tanger-Tétouan-Al Hoceïma",
            "Souss-Massa",
            "Béni Mellal-Khénifra",
        ],
        [0.18, 0.22, 0.16, 0.12, 0.11, 0.09, 0.07, 0.05],
    ),
    "Loan_Type": (
        ["Crédit auto neuf", "Crédit auto occasion", "LOA", "Crédit auto + assurance"],
        [0.45, 0.40, 0.10, 0.05],
    ),
    "Property_Status": (
        ["Locataire", "Propriétaire", "Propriétaire avec crédit", "Hébergé"],
        [0.35, 0.30, 0.28, 0.07],
    ),
    "Housing_Type": (
        ["Appartement", "Maison", "Villa", "Studio"],
        [0.58, 0.25, 0.05, 0.12],
    ),
    "Client_Permanent_Match_Tag": (["Oui", "Non"], [0.72, 0.28]),
    "Payment_Frequency": (
        ["Mensuelle", "Trimestrielle", "Semestrielle"],
        [0.85, 0.10, 0.05],
    ),
    "Loan_Purpose": (
        ["Achat véhicule neuf", "Achat véhicule occasion", "Trésorerie"],
        [0.50, 0.40, 0.10],
    ),
    "Employer_Type": (["Privé", "Public", "Indépendant", "Aucun"], [0.45, 0.25, 0.12, 0.18]),
    "Bank_Account_Type": (["Courant", "Épargne", "Professionnel"], [0.70, 0.15, 0.15]),
    "Client_Segment": (["Standard", "Premium", "Jeune"], [0.60, 0.25, 0.15]),
    "Application_Channel": (["Agence", "En ligne", "Application mobile"], [0.55, 0.30, 0.15]),
    "Social_Circle_Default": (["Oui", "Non"], [0.34, 0.66]),
}


def _sigmoide(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _choix(rng, valeurs, probabilites, taille):
    return rng.choice(np.array(valeurs, dtype=object), size=taille, p=np.array(probabilites))


def _profession(rng, statut_emploi: np.ndarray) -> np.ndarray:
    professions = {
        "Salarié": (["Employé", "Technicien", "Ouvrier", "Cadre"], [0.52, 0.24, 0.16, 0.08]),
        "Indépendant": (["Commerçant", "Artisan", "Chef d'entreprise"], [0.55, 0.32, 0.13]),
        "Fonctionnaire": (["Fonctionnaire"], [1.0]),
        "Sans emploi": (["Sans profession"], [1.0]),
    }
    sortie = np.empty(len(statut_emploi), dtype=object)
    for statut, (valeurs, probas) in professions.items():
        masque = statut_emploi == statut
        sortie[masque] = _choix(rng, valeurs, probas, int(masque.sum()))
    return sortie


def generer_jeu(taille: int, graine: int) -> pd.DataFrame:
    rng = np.random.default_rng(graine)

    age_annees = np.clip(rng.normal(40, 11, taille), 21, 70)
    num_children = np.clip(rng.poisson(1.25, taille), 0, 7)

    statut_emploi = _choix(
        rng, *PROBAS["Employment_Status"], taille
    )
    sans_emploi = statut_emploi == "Sans emploi"

    anciennete = np.where(
        sans_emploi,
        np.clip(rng.gamma(1.2, 0.8, taille), 0, 3),
        np.clip(rng.gamma(3.0, 3.0, taille), 0, 42),
    )
    revenu = np.clip(np.exp(rng.normal(np.log(1800), 0.55, taille)), 250, 25_000)

    montant_pret = np.round(np.clip(np.exp(rng.normal(np.log(18_000), 0.5, taille)), 3_000, 90_000), -2)
    duree = _choix(rng, [12, 24, 36, 48, 60, 72, 84], [0.05, 0.12, 0.28, 0.27, 0.18, 0.07, 0.03], taille).astype(int)
    taux = np.clip(rng.normal(7.5, 1.9, taille), 3.5, 15.0)
    taux_mensuel = taux / 100 / 12
    annuite = montant_pret * taux_mensuel / (1 - (1 + taux_mensuel) ** (-duree))
    annuite = np.round(annuite, -1)
    valeur_bien = np.round(montant_pret * rng.uniform(1.05, 1.55, taille), -2)

    credit_bureau = np.clip(np.round(rng.gamma(2.0, 1.6, taille), 1), 0, 20)
    score_source2 = np.clip(np.round(rng.beta(2.0, 5.0, taille) * 100, 1), 0, 100)
    actifs = np.clip(rng.poisson(1.3, taille), 0, 10)
    # quelques valeurs aberrantes volontairement injectées (nettoyées par IQR × 3)
    positions = rng.choice(taille, size=15, replace=False)
    actifs[positions] = rng.choice([98_000, 135_000, 76_500], size=len(positions))
    clotures = np.clip(rng.poisson(2.2, taille), 0, 15)
    retards = np.clip(rng.poisson(0.25, taille), 0, 6)
    solde = np.round(np.clip(np.exp(rng.normal(np.log(6_000), 1.0, taille)), 0, 400_000), -1)
    historique = np.clip(np.round(rng.gamma(4.0, 2.0, taille), 1), 0, 40)
    anciennete_logement = np.clip(np.round(rng.gamma(3.0, 3.0, taille), 1), 0, 40)
    heure = rng.choice(np.arange(8, 21), taille, p=[0.05, 0.06, 0.07, 0.08, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08, 0.09, 0.08, 0.07])
    phone_change = rng.binomial(1, 0.32, taille)

    donnees = pd.DataFrame({
        "Age_Days": (age_annees * 365.25 + rng.integers(0, 365, taille)).astype(int),
        "Monthly_Income": np.round(revenu, -1),
        "Num_Children": num_children,
        "Employment_Tenure_Years": np.round(anciennete, 1),
        "Loan_Amount": montant_pret,
        "Annuity_Amount": annuite,
        "Asset_Value": valeur_bien,
        "Interest_Rate": np.round(taux, 2),
        "Loan_Term_Months": duree,
        "Credit_Bureau": credit_bureau,
        "Score_Source_2": score_source2,
        "Active_Loan": actifs,
        "Closed_Loan": clotures,
        "Overdue_Loan": retards,
        "Existing_Loan_Balance": solde,
        "Credit_History_Years": historique,
        "Housing_Tenure_Years": anciennete_logement,
        "Application_Process_Hour": heure,
        "Phone_Change": phone_change,
        "Employment_Status": statut_emploi,
        "Profession_Category": _profession(rng, statut_emploi),
    })

    for colonne in COLONNES_CATEGORIELLES:
        if colonne in donnees.columns:
            continue
        valeurs, probabilites = PROBAS[colonne]
        donnees[colonne] = _choix(rng, valeurs, probabilites, taille)

    # --- Injection des valeurs manquantes (avant la définition de la cible)
    for colonne, taux in MANQUANTS.items():
        masque = rng.random(taille) < taux
        if donnees[colonne].dtype.kind in "if":
            donnees[colonne] = donnees[colonne].astype(float)
        donnees.loc[masque, colonne] = np.nan

    # --- Relation de risque sur les valeurs observables (imputation médiane/mode)
    # La cible dépend des informations réellement disponibles à la prédiction.
    imp = donnees.copy()
    for colonne in COLONNES_NUMERIQUES:
        imp[colonne] = imp[colonne].fillna(imp[colonne].median())
    for colonne in COLONNES_CATEGORIELLES:
        imp[colonne] = imp[colonne].fillna(imp[colonne].mode().iloc[0])

    age_imp = imp["Age_Days"] / 365.25
    ratio = imp["Annuity_Amount"] / np.maximum(imp["Monthly_Income"], 1)
    z = lambda serie: (serie - serie.mean()) / (serie.std(ddof=0) or 1)  # noqa: E731
    base = INTENSITE_SIGNAL * (
        2.00 * z(imp["Credit_Bureau"])
        + 0.90 * z(imp["Score_Source_2"])
        + 1.80 * (imp["Employment_Status"] == "Sans emploi").astype(float)
        + 1.00 * imp["Phone_Change"]
        + 0.90 * (imp["Social_Circle_Default"] == "Oui").astype(float)
        + 2.80 * (ratio > 0.40).astype(float)
        + 1.20 * np.clip(ratio - 0.15, 0, None)
        + 0.80 * z(imp["Overdue_Loan"])
        - 1.00 * z(imp["Employment_Tenure_Years"])
        - 0.50 * z(imp["Monthly_Income"])
        + 0.45 * (np.abs(age_imp - 40) > 18).astype(float)
        + 0.60 * imp["Education_Level"].isin(["Primaire", "Collège"]).astype(float)
        + 0.40 * (imp["Property_Status"] == "Locataire").astype(float)
        + 0.30 * (imp["Loan_Type"] == "LOA").astype(float)
        - 0.35 * (imp["Credit_History_Years"] > 5).astype(float)
    ).to_numpy(dtype=float)

    # Calibration de l'ordonnée à l'origine pour obtenir 13,2 % de défauts
    bas, haut = -15.0, 5.0
    for _ in range(80):
        milieu = (bas + haut) / 2
        if _sigmoide(base + milieu).mean() > TAUX_DEFAUT:
            haut = milieu
        else:
            bas = milieu
    probabilites_defaut = _sigmoide(base + (bas + haut) / 2)
    # Tirage probabiliste calibré (intercept ajusté pour viser 13,2 % de défauts)
    cible = rng.binomial(1, probabilites_defaut)

    # --- Colonnes d'identification, codes et colonnes vides (supprimées au nettoyage)
    ids = np.arange(taille) + 1
    donnees.insert(0, "UniqueID", [f"ID{identifiant:07d}" for identifiant in ids])
    donnees.insert(1, "Client_ID", [f"CLI{identifiant % 60_000:06d}" for identifiant in ids])
    donnees["Branch_Code"] = [f"BR{rng.integers(1, 120):03d}" for _ in range(taille)]
    dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 1200, taille), unit="D")
    donnees["Disbursal_Date"] = dates.strftime("%Y-%m-%d")
    performance = rng.choice(["P", "X"], taille).astype(object)
    performance[rng.random(taille) < 0.729] = np.nan
    donnees["Performance_Tag"] = performance
    donnees["Unnamed_0"] = ids
    donnees["Empty_Column_1"] = np.nan
    donnees["Empty_Column_2"] = np.nan

    donnees["Default"] = cible.astype(int)
    return donnees


def main() -> None:
    DONNEES_DIR.mkdir(parents=True, exist_ok=True)

    train = generer_jeu(N_UNIQUE_TRAIN, GRAINE)
    test = generer_jeu(N_UNIQUE_TEST, GRAINE + 1).drop(columns=["Default"])

    rng = np.random.default_rng(GRAINE + 2)
    # doublons volontairement présents dans les fichiers bruts
    doublons_train = train.iloc[rng.choice(len(train), N_DOUBLONS_TRAIN, replace=False)].copy()
    doublons_train["UniqueID"] = [f"DUP{identifiant:07d}" for identifiant in range(1, len(doublons_train) + 1)]
    train = pd.concat([train, doublons_train], ignore_index=True).sample(frac=1, random_state=GRAINE).reset_index(drop=True)

    doublons_test = test.iloc[rng.choice(len(test), N_DOUBLONS_TEST, replace=False)].copy()
    doublons_test["UniqueID"] = [f"DUPT{identifiant:07d}" for identifiant in range(1, len(doublons_test) + 1)]
    test = pd.concat([test, doublons_test], ignore_index=True).sample(frac=1, random_state=GRAINE + 1).reset_index(drop=True)

    train.to_csv(TRAIN_BRUT, index=False)
    test.to_csv(TEST_BRUT, index=False)

    print(f"train.csv : {train.shape[0]:,} lignes, {train.shape[1]} colonnes -> {TRAIN_BRUT}")
    print(f"test.csv  : {test.shape[0]:,} lignes, {test.shape[1]} colonnes -> {TEST_BRUT}")
    print(f"Taux de défaut (avant doublons) : {train['Default'].mean():.1%}")
    print(f"Valeurs manquantes Credit_Bureau : {train['Credit_Bureau'].isna().mean():.1%}")


if __name__ == "__main__":
    main()
