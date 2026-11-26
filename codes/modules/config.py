"""Configuration centrale du projet de prédiction du défaut de paiement.

Toutes les chemins sont dérivés de la racine du projet afin que les scripts
(prétraitement, modélisation, application Streamlit) partagent exactement la
même organisation de dossiers que celle décrite dans le rapport :

    donnees/    données brutes, nettoyées et transformées
    codes/      scripts Python et application Streamlit
    resultats/  modèles exportés (.joblib), métriques et figures
    stockage/   persistance JSON + Replication Set (principale, n1, n2)
    logs/       journal système
    temp/       écritures intermédiaires (puis déplacement atomique)
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DONNEES_DIR = BASE_DIR / "donnees"
CODES_DIR = BASE_DIR / "codes"
RESULTATS_DIR = BASE_DIR / "resultats"
FIGURES_DIR = RESULTATS_DIR / "figures"
STOCKAGE_DIR = BASE_DIR / "stockage"
LOGS_DIR = BASE_DIR / "logs"
TEMP_DIR = BASE_DIR / "temp"

JOURNAL_SYSTEME = LOGS_DIR / "journal_systeme.log"

SITES_REPLICATION = ["principale", "n1", "n2"]

DOSSIERS_STOCKAGE = {
    "accepte": "clients_normaux",
    "refuse": "clients_defaut",
}

# Fichiers produits par le pipeline
TRAIN_BRUT = DONNEES_DIR / "train.csv"
TEST_BRUT = DONNEES_DIR / "test.csv"
TRAIN_NETTOYE = DONNEES_DIR / "train_nettoye.csv"
TEST_NETTOYE = DONNEES_DIR / "test_nettoye.csv"
TRAIN_TRANSFORME = DONNEES_DIR / "train_transforme.csv"
TEST_TRANSFORME = DONNEES_DIR / "test_transforme.csv"

MODELE_GB = RESULTATS_DIR / "modele_gradient_boosting.joblib"
MODELES_MULTIPLES = RESULTATS_DIR / "modeles_multiples.joblib"
STANDARDISEUR = RESULTATS_DIR / "standardiseur.joblib"
PARAMETRES = RESULTATS_DIR / "parametres_transformation.joblib"
METRIQUES = RESULTATS_DIR / "metriques_comparaison.csv"
RAPPORT_MODELISATION = RESULTATS_DIR / "rapport_modelisation.json"
RAPPORT_PRETRAITEMENT = RESULTATS_DIR / "rapport_pretraitement.json"
OPTIMISATION = RESULTATS_DIR / "optimisation_gradient_boosting.json"

CIBLE = "Default"

# 19 variables numériques
COLONNES_NUMERIQUES = [
    "Age_Days",
    "Monthly_Income",
    "Num_Children",
    "Employment_Tenure_Years",
    "Loan_Amount",
    "Annuity_Amount",
    "Asset_Value",
    "Interest_Rate",
    "Loan_Term_Months",
    "Credit_Bureau",
    "Score_Source_2",
    "Active_Loan",
    "Closed_Loan",
    "Overdue_Loan",
    "Existing_Loan_Balance",
    "Credit_History_Years",
    "Housing_Tenure_Years",
    "Application_Process_Hour",
    "Phone_Change",
]

# 18 variables catégorielles
COLONNES_CATEGORIELLES = [
    "Gender",
    "Marital_Status",
    "Education_Level",
    "Employment_Status",
    "Profession_Category",
    "Communication_Equipment",
    "Region",
    "Loan_Type",
    "Property_Status",
    "Housing_Type",
    "Client_Permanent_Match_Tag",
    "Payment_Frequency",
    "Loan_Purpose",
    "Employer_Type",
    "Bank_Account_Type",
    "Client_Segment",
    "Application_Channel",
    "Social_Circle_Default",
]

FEATURES = COLONNES_NUMERIQUES + COLONNES_CATEGORIELLES  # 37 variables explicatives

# Colonnes supprimées au nettoyage : identifiants, codes, colonnes vides/rédondantes
COLONNES_A_SUPPRIMER = [
    "UniqueID",
    "Client_ID",
    "Branch_Code",
    "Disbursal_Date",
    "Performance_Tag",
    "Unnamed_0",
    "Empty_Column_1",
    "Empty_Column_2",
]

# Règle métier prioritaire (appliquée avant toute inférence)
SEUIL_REVENU_MIN = 800.0          # € / mois
SEUIL_RATIO_ANNUITE = 0.40        # annuité > 40 % du revenu
PROBABILITE_REFUS_REGLE = 0.99

# Vote majoritaire pondéré : le Gradient Boosting a un poids prépondérant
POIDS_MODELES = {
    "Gradient Boosting": 3.0,
    "XGBoost": 2.0,
    "Forêt Aléatoire": 1.5,
    "Extra Trees": 1.0,
    "AdaBoost": 1.0,
    "Arbre de Décision": 1.0,
    "Régression Logistique": 1.0,
}
SEUIL_DECISION = 0.50

NOM_APPLICATION = "CREDIT SCORE IA"
SOUS_TITRE_APPLICATION = "Scoring du risque de défaut — crédit automobile"
