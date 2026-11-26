#!/usr/bin/env python3
"""Pipeline de prétraitement distribué (Apache PySpark).

Étapes (conformes au chapitre III du rapport) :
  1. suppression des identifiants, codes et colonnes vides/rédondantes ;
  2. suppression des doublons ;
  3. imputation : médiane (numériques) / catégorie « MANQUANT » (qualitatives) ;
  4. filtrage des valeurs aberrantes par la méthode IQR × 3 ;
  5. encodage des 18 variables catégorielles (StringIndexer, ordre par fréquence) ;
  6. standardisation des 19 variables numériques (StandardScaler) ;
  7. export des jeux transformés et des paramètres de transformation.

Sorties :
  donnees/train_nettoye.csv, donnees/test_nettoye.csv       (lisible, dashboard)
  donnees/train_transforme.csv, donnees/test_transforme.csv (37 colonnes encodées)
  resultats/parametres_transformation.joblib
  resultats/standardiseur.joblib
  resultats/rapport_pretraitement.json

Usage :
    python codes/02_pretraitement.py
"""

from __future__ import annotations

import getpass
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Spark 4 + JDK récent : évite l'appel Hadoop UserGroupInformation incompatible
os.environ.setdefault("SPARK_USER", getpass.getuser())

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.config import (  # noqa: E402
    CIBLE,
    COLONNES_A_SUPPRIMER,
    COLONNES_CATEGORIELLES,
    COLONNES_NUMERIQUES,
    DONNEES_DIR,
    FEATURES,
    PARAMETRES,
    RAPPORT_PRETRAITEMENT,
    RESULTATS_DIR,
    STANDARDISEUR,
    TEST_BRUT,
    TEST_NETTOYE,
    TEST_TRANSFORME,
    TRAIN_BRUT,
    TRAIN_NETTOYE,
    TRAIN_TRANSFORME,
)

METHODE_IMPUTATION = "mediane"


def demarrer_spark():
    try:
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.appName("Pretraitement_Defaut_Paiement")
            .config("spark.driver.memory", "3g")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        spark.range(1).count()
        print("[INFO] Moteur : Apache PySpark", spark.version)
        return spark
    except Exception as exc:  # pragma: no cover
        print(f"[AVERTISSEMENT] PySpark indisponible ({exc}) — bascule sur pandas.")
        return None


def _parametres_depuis_df(
    train_propre: pd.DataFrame,
    bornes_iqr: dict,
    encodages: dict,
    moyennes: dict,
    ecarts: dict,
    moteur: str,
    rapport: dict,
) -> dict:
    """Construit les paramètres réutilisés par l'application Streamlit."""
    medianes = {c: float(train_propre[c].median()) for c in COLONNES_NUMERIQUES}
    valeurs_reference = {}
    ordre_modalites = {}
    for colonne in COLONNES_NUMERIQUES:
        valeurs_reference[colonne] = medianes[colonne]
    for colonne in COLONNES_CATEGORIELLES:
        frequences = train_propre[colonne].astype(str).value_counts()
        modalites = [m for m in frequences.index if m != "MANQUANT"]
        ordre_modalites[colonne] = modalites
        valeurs_reference[colonne] = modalites[0] if modalites else "MANQUANT"

    bornes_saisie = {}
    for colonne in COLONNES_NUMERIQUES:
        serie = train_propre[colonne].astype(float)
        bornes_saisie[colonne] = {
            "min": float(serie.quantile(0.01)),
            "max": float(serie.quantile(0.99)),
            "mediane": float(serie.median()),
        }

    return {
        "features": FEATURES,
        "colonnes_numeriques": COLONNES_NUMERIQUES,
        "colonnes_categorielle": COLONNES_CATEGORIELLES,
        "medianes": medianes,
        "encodages": encodages,
        "moyennes": moyennes,
        "ecarts_types": ecarts,
        "valeurs_reference": valeurs_reference,
        "modalites": ordre_modalites,
        "bornes_iqr": {k: list(v) for k, v in bornes_iqr.items()},
        "bornes_saisie": bornes_saisie,
        "methode_imputation": METHODE_IMPUTATION,
        "moteur": moteur,
        "date_creation": datetime.now().isoformat(timespec="seconds"),
        "meta": rapport,
    }


def _exporter(train_transforme: pd.DataFrame, test_transforme: pd.DataFrame) -> None:
    colonnes_train = FEATURES + [CIBLE]
    train_transforme[colonnes_train].to_csv(TRAIN_TRANSFORME, index=False)
    test_transforme[FEATURES].to_csv(TEST_TRANSFORME, index=False)


def pretraiter_spark(spark) -> dict:
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StandardScaler, StringIndexer, VectorAssembler
    from pyspark.sql import functions as F

    train = spark.read.csv(str(TRAIN_BRUT), header=True, inferSchema=True)
    test = spark.read.csv(str(TEST_BRUT), header=True, inferSchema=True)

    rapport = {
        "moteur": f"PySpark {spark.version}",
        "train_lignes_brutes": train.count(),
        "train_colonnes_brutes": len(train.columns),
        "test_lignes_brutes": test.count(),
        "test_colonnes_brutes": len(test.columns),
        "methode_imputation": METHODE_IMPUTATION,
    }

    suppr_train = [c for c in COLONNES_A_SUPPRIMER if c in train.columns]
    suppr_test = [c for c in COLONNES_A_SUPPRIMER if c in test.columns]
    train = train.drop(*suppr_train)
    test = test.drop(*suppr_test)
    rapport["colonnes_supprimees"] = suppr_train
    rapport["train_colonnes_nettoyees"] = len(train.columns)
    rapport["test_colonnes_nettoyees"] = len(test.columns)

    avant = train.count()
    train = train.dropDuplicates()
    rapport["train_doublons_supprimes"] = avant - train.count()
    avant_test = test.count()
    test = test.dropDuplicates()
    rapport["test_doublons_supprimes"] = avant_test - test.count()

    for colonne in COLONNES_NUMERIQUES:
        train = train.withColumn(colonne, F.col(colonne).cast("double"))
        test = test.withColumn(colonne, F.col(colonne).cast("double"))
    for colonne in COLONNES_CATEGORIELLES:
        train = train.withColumn(colonne, F.col(colonne).cast("string"))
        test = test.withColumn(colonne, F.col(colonne).cast("string"))

    # Valeurs manquantes avant imputation
    manquants = train.select(
        *[
            F.sum(F.when(F.col(c).isNull() | F.isnan(F.col(c)), 1).otherwise(0)).alias(c)
            for c in COLONNES_NUMERIQUES
        ],
        *[
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
            for c in COLONNES_CATEGORIELLES
        ],
    ).first().asDict()
    rapport["valeurs_manquantes_imputees"] = int(sum(manquants.values()))
    rapport["manquants_par_variable"] = {k: int(v) for k, v in manquants.items() if v}

    medianes = {
        colonne: float(valeur[0])
        for colonne, valeur in zip(
            COLONNES_NUMERIQUES,
            train.approxQuantile(COLONNES_NUMERIQUES, [0.5], 0.001),
        )
    }
    train = train.fillna(medianes)
    train = train.fillna({c: "MANQUANT" for c in COLONNES_CATEGORIELLES})
    test = test.fillna(medianes)
    test = test.fillna({c: "MANQUANT" for c in COLONNES_CATEGORIELLES})

    # Valeurs aberrantes : filtrage IQR × 3 (bornes calculées sur le train)
    quantiles = train.approxQuantile(COLONNES_NUMERIQUES, [0.25, 0.75], 0.001)
    bornes = {}
    for colonne, (q1, q3) in zip(COLONNES_NUMERIQUES, quantiles):
        ecart_interquartile = q3 - q1
        # Un IQR nul (variable majoritairement constante après imputation)
        # signifie que l'écrêtage détruirait l'information : on le désactive.
        if ecart_interquartile > 0:
            bornes[colonne] = (
                q1 - 3 * ecart_interquartile,
                q3 + 3 * ecart_interquartile,
            )
    rapport["valeurs_ecretees_iqr"] = 0
    if bornes:
        ecretes = train.select(
            *[
                F.sum(
                    F.when(
                        (F.col(c) < borne_basse) | (F.col(c) > borne_haute), 1
                    ).otherwise(0)
                ).alias(c)
                for c, (borne_basse, borne_haute) in bornes.items()
            ]
        ).first().asDict()
        rapport["valeurs_ecretees_iqr"] = int(sum(ecretes.values()))
    for colonne, (borne_basse, borne_haute) in bornes.items():
        train = train.withColumn(
            colonne,
            F.least(F.greatest(F.col(colonne), F.lit(borne_basse)), F.lit(borne_haute)),
        )
        test = test.withColumn(
            colonne,
            F.least(F.greatest(F.col(colonne), F.lit(borne_basse)), F.lit(borne_haute)),
        )

    # Encodage StringIndexer (ordre par fréquence, handleInvalid="keep")
    indexeurs = [
        StringIndexer(inputCol=c, outputCol=f"{c}__idx", handleInvalid="keep")
        for c in COLONNES_CATEGORIELLES
    ]
    modele_index = Pipeline(stages=indexeurs).fit(train)
    train_indexe = modele_index.transform(train)
    test_indexe = modele_index.transform(test)
    encodages = {
        colonne: {str(label): i for i, label in enumerate(stage.labelsArray[0])}
        for colonne, stage in zip(COLONNES_CATEGORIELLES, modele_index.stages)
    }

    # Standardisation des variables numériques
    assembleur = VectorAssembler(inputCols=COLONNES_NUMERIQUES, outputCol="num_vec")
    standardiseur = StandardScaler(
        inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True
    )
    modele_standard = Pipeline(stages=[assembleur, standardiseur]).fit(train_indexe)
    etape_standard = modele_standard.stages[1]
    moyennes = {c: float(v) for c, v in zip(COLONNES_NUMERIQUES, etape_standard.mean)}
    ecarts = {c: float(v) for c, v in zip(COLONNES_NUMERIQUES, etape_standard.std)}

    train_final = modele_standard.transform(train_indexe)
    test_final = modele_standard.transform(test_indexe)

    selection_train = [
        F.col(f"{c}__idx").cast("double").alias(c) for c in COLONNES_CATEGORIELLES
    ] + [
        F.col("num_scaled").getItem(i).alias(c)
        for i, c in enumerate(COLONNES_NUMERIQUES)
    ] + [F.col(CIBLE).cast("int").alias(CIBLE)]
    train_transforme = train_final.select(*selection_train).toPandas()
    test_transforme = test_final.select(*selection_train[:-1]).toPandas()

    # Versions lisibles pour le tableau de bord
    train_propre = train_indexe.select(*FEATURES, CIBLE).toPandas()
    test_propre = test_indexe.select(*FEATURES).toPandas()

    rapport["train_lignes_finales"] = int(len(train_propre))
    rapport["test_lignes_finales"] = int(len(test_propre))

    parametres = _parametres_depuis_df(
        train_propre, bornes, encodages, moyennes, ecarts, rapport["moteur"], rapport
    )
    return {
        "train_propre": train_propre,
        "test_propre": test_propre,
        "train_transforme": train_transforme,
        "test_transforme": test_transforme,
        "parametres": parametres,
        "rapport": rapport,
    }


def pretraiter_pandas() -> dict:
    train = pd.read_csv(TRAIN_BRUT)
    test = pd.read_csv(TEST_BRUT)
    rapport = {
        "moteur": "pandas (repli)",
        "train_lignes_brutes": int(len(train)),
        "train_colonnes_brutes": int(train.shape[1]),
        "test_lignes_brutes": int(len(test)),
        "test_colonnes_brutes": int(test.shape[1]),
        "methode_imputation": METHODE_IMPUTATION,
    }

    suppr_train = [c for c in COLONNES_A_SUPPRIMER if c in train.columns]
    suppr_test = [c for c in COLONNES_A_SUPPRIMER if c in test.columns]
    train = train.drop(columns=suppr_train)
    test = test.drop(columns=suppr_test)
    rapport["colonnes_supprimees"] = suppr_train
    rapport["train_colonnes_nettoyees"] = int(train.shape[1])
    rapport["test_colonnes_nettoyees"] = int(test.shape[1])

    avant = len(train)
    train = train.drop_duplicates()
    rapport["train_doublons_supprimes"] = int(avant - len(train))
    avant_test = len(test)
    test = test.drop_duplicates()
    rapport["test_doublons_supprimes"] = int(avant_test - len(test))

    for colonne in COLONNES_NUMERIQUES:
        train[colonne] = pd.to_numeric(train[colonne], errors="coerce")
        test[colonne] = pd.to_numeric(test[colonne], errors="coerce")
    for colonne in COLONNES_CATEGORIELLES:
        train[colonne] = train[colonne].astype("string")
        test[colonne] = test[colonne].astype("string")

    manquants = {c: int(train[c].isna().sum()) for c in FEATURES}
    rapport["valeurs_manquantes_imputees"] = int(sum(manquants.values()))
    rapport["manquants_par_variable"] = {k: v for k, v in manquants.items() if v}

    medianes = {c: float(train[c].median()) for c in COLONNES_NUMERIQUES}
    train = train.fillna(medianes)
    test = test.fillna(medianes)
    for colonne in COLONNES_CATEGORIELLES:
        train[colonne] = train[colonne].fillna("MANQUANT").astype(str)
        test[colonne] = test[colonne].fillna("MANQUANT").astype(str)

    bornes = {}
    for colonne in COLONNES_NUMERIQUES:
        q1, q3 = train[colonne].quantile([0.25, 0.75])
        ecart_interquartile = q3 - q1
        # Un IQR nul (variable majoritairement constante après imputation)
        # signifie que l'écrêtage détruirait l'information : on le désactive.
        if ecart_interquartile > 0:
            bornes[colonne] = (
                float(q1 - 3 * ecart_interquartile),
                float(q3 + 3 * ecart_interquartile),
            )

    nb_ecretes = 0
    for colonne, (borne_basse, borne_haute) in bornes.items():
        nb_ecretes += int(
            ((train[colonne] < borne_basse) | (train[colonne] > borne_haute)).sum()
        )
        train[colonne] = train[colonne].clip(borne_basse, borne_haute)
        test[colonne] = test[colonne].clip(borne_basse, borne_haute)
    rapport["valeurs_ecretees_iqr"] = nb_ecretes

    encodages = {}
    codes_train = {}
    codes_test = {}
    for colonne in COLONNES_CATEGORIELLES:
        frequences = train[colonne].value_counts()
        labels = list(frequences.index)
        encodages[colonne] = {str(label): i for i, label in enumerate(labels)}
        codes_train[colonne] = train[colonne].map(encodages[colonne]).fillna(len(labels)).astype(float)
        codes_test[colonne] = test[colonne].map(encodages[colonne]).fillna(len(labels)).astype(float)

    moyennes = {c: float(train[c].mean()) for c in COLONNES_NUMERIQUES}
    ecarts = {c: float(train[c].std(ddof=0)) or 1.0 for c in COLONNES_NUMERIQUES}

    train_transforme = pd.DataFrame(codes_train)
    test_transforme = pd.DataFrame(codes_test)
    for colonne in COLONNES_NUMERIQUES:
        train_transforme[colonne] = (train[colonne] - moyennes[colonne]) / ecarts[colonne]
        test_transforme[colonne] = (test[colonne] - moyennes[colonne]) / ecarts[colonne]
    train_transforme[CIBLE] = train[CIBLE].astype(int)
    train_transforme = train_transforme[FEATURES + [CIBLE]]
    test_transforme = test_transforme[FEATURES]

    train_propre = train[FEATURES + [CIBLE]].reset_index(drop=True)
    test_propre = test[FEATURES].reset_index(drop=True)
    rapport["train_lignes_finales"] = int(len(train_propre))
    rapport["test_lignes_finales"] = int(len(test_propre))

    parametres = _parametres_depuis_df(
        train_propre, bornes, encodages, moyennes, ecarts, rapport["moteur"], rapport
    )
    return {
        "train_propre": train_propre,
        "test_propre": test_propre,
        "train_transforme": train_transforme,
        "test_transforme": test_transforme,
        "parametres": parametres,
        "rapport": rapport,
    }


def main() -> None:
    for chemin in (TRAIN_BRUT, TEST_BRUT):
        if not chemin.exists():
            raise SystemExit(
                f"Fichier introuvable : {chemin}\n"
                "Lancez d'abord : python codes/00_generation_donnees.py"
            )
    RESULTATS_DIR.mkdir(parents=True, exist_ok=True)
    DONNEES_DIR.mkdir(parents=True, exist_ok=True)

    spark = demarrer_spark()
    try:
        sortie = pretraiter_spark(spark) if spark is not None else pretraiter_pandas()
    except Exception as exc:  # pragma: no cover - repli défensif
        print(f"[AVERTISSEMENT] Prétraitement PySpark échoué ({exc}) — repli sur pandas.")
        sortie = pretraiter_pandas()

    sortie["train_propre"].to_csv(TRAIN_NETTOYE, index=False)
    sortie["test_propre"].to_csv(TEST_NETTOYE, index=False)
    _exporter(sortie["train_transforme"], sortie["test_transforme"])

    joblib.dump(sortie["parametres"], PARAMETRES)
    joblib.dump(
        {
            "moyennes": sortie["parametres"]["moyennes"],
            "ecarts_types": sortie["parametres"]["ecarts_types"],
            "colonnes": COLONNES_NUMERIQUES,
        },
        STANDARDISEUR,
    )
    with open(RAPPORT_PRETRAITEMENT, "w", encoding="utf-8") as f:
        json.dump(sortie["rapport"], f, ensure_ascii=False, indent=2, default=str)

    rapport = sortie["rapport"]
    print(f"Moteur                     : {rapport['moteur']}")
    print(f"Train : {rapport['train_lignes_brutes']:,} -> {rapport['train_lignes_finales']:,} lignes")
    print(f"Test  : {rapport['test_lignes_brutes']:,} -> {rapport['test_lignes_finales']:,} lignes")
    print(f"Doublons supprimés (train) : {rapport['train_doublons_supprimes']:,}")
    print(f"Valeurs imputées           : {rapport['valeurs_manquantes_imputees']:,}")
    print(f"Paramètres                 : {PARAMETRES}")

    if spark is not None:
        spark.stop()


if __name__ == "__main__":
    main()
