#!/usr/bin/env python3
"""Analyse exploratoire des données (EDA) sous Apache PySpark.

Produit dans resultats/ :
  * eda_resume.json                      statistiques clés
  * figures/valeurs_manquantes.html      taux de valeurs manquantes par variable
  * figures/repartition_cible.html       répartition de la variable Default
  * figures/heatmap_correlation.html     matrice de corrélation
  * figures/distribution_credit_bureau.html  Credit_Bureau selon le statut

Usage :
    python codes/01_analyse_exploratoire.py [--fichier donnees/train.csv]

Si PySpark (ou la JVM) est indisponible, le script bascule automatiquement sur
pandas en conservant les mêmes calculs et les mêmes figures.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Spark 4 + JDK récent : évite l'appel Hadoop UserGroupInformation incompatible
os.environ.setdefault("SPARK_USER", getpass.getuser())

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.config import (  # noqa: E402
    CIBLE,
    COLONNES_CATEGORIELLES,
    COLONNES_NUMERIQUES,
    FIGURES_DIR,
    RESULTATS_DIR,
    TRAIN_BRUT,
)

COULEURS = {
    "primaire": "#0B1F3A",
    "accent": "#C9A227",
    "risque": "#C0392B",
    "sur": "#1E8449",
    "neutre": "#5D6D7E",
}


def demarrer_spark():
    """Démarre une session Spark locale, ou retourne None si indisponible."""
    try:
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.appName("EDA_Defaut_Paiement")
            .config("spark.driver.memory", "3g")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.execution.arrow.pyspark.enabled", "false")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        spark.range(1).count()  # déclenche réellement le moteur
        print("[INFO] Moteur : Apache PySpark", spark.version)
        return spark
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        print(f"[AVERTISSEMENT] PySpark indisponible ({exc}) — bascule sur pandas.")
        return None


def _fig_mesures(fig: go.Figure, titre: str) -> go.Figure:
    fig.update_layout(
        title=titre,
        template="plotly_white",
        font=dict(family="Inter, Arial", color="#1B2631"),
        margin=dict(l=60, r=30, t=70, b=50),
        height=460,
    )
    return fig


def analyse_spark(spark, chemin: Path) -> dict:
    from pyspark.sql import functions as F
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.stat import Correlation

    df = spark.read.csv(str(chemin), header=True, inferSchema=True)
    colonnes = df.columns
    nb_lignes = df.count()

    # Valeurs manquantes en un seul passage
    expr = [
        F.sum(
            F.when(F.col(c).isNull() | F.isnan(F.col(c).cast("double")), 1).otherwise(0)
        ).alias(c)
        for c in colonnes
    ]
    manquants = df.select(expr).first().asDict()

    cible = [r.asDict() for r in df.groupBy(CIBLE).count().orderBy(CIBLE).collect()]
    total_cible = sum(r["count"] for r in cible)

    num_presents = [c for c in COLONNES_NUMERIQUES if c in colonnes]
    agregats = df.select(
        *[F.mean(c).alias(f"mean_{c}") for c in num_presents],
        *[F.stddev(c).alias(f"std_{c}") for c in num_presents],
        *[F.min(c).alias(f"min_{c}") for c in num_presents],
        *[F.max(c).alias(f"max_{c}") for c in num_presents],
    ).first().asDict()
    medianes_liste = df.approxQuantile(num_presents, [0.5], 0.001)
    medianes = {c: (m[0] if m else None) for c, m in zip(num_presents, medianes_liste)}

    # Corrélations de Pearson
    colonnes_corr = [c for c in num_presents if c != CIBLE] + [CIBLE]
    assembler = VectorAssembler(inputCols=colonnes_corr, outputCol="features")
    vecteurs = assembler.transform(df.select(colonnes_corr).na.drop())
    matrice = Correlation.corr(vecteurs, "features", "pearson").first()[0].toArray()
    correlation = pd.DataFrame(matrice, index=colonnes_corr, columns=colonnes_corr)

    # Échantillon pour la boîte à moustaches
    echantillon = (
        df.select("Credit_Bureau", CIBLE)
        .na.drop()
        .sample(fraction=0.2, seed=42)
        .limit(20_000)
        .toPandas()
    )

    # Répartition du genre et de la situation professionnelle
    genre = {r["Gender"]: r["count"] for r in df.groupBy("Gender").count().collect()}
    emploi = {
        r["Employment_Status"]: r["count"]
        for r in df.groupBy("Employment_Status").count().collect()
    }

    return {
        "moteur": f"PySpark {spark.version}",
        "lignes": nb_lignes,
        "colonnes": len(colonnes),
        "manquants": manquants,
        "cible": cible,
        "total_cible": total_cible,
        "agregats": agregats,
        "medianes": medianes,
        "correlation": correlation,
        "echantillon": echantillon,
        "genre": genre,
        "emploi": emploi,
    }


def analyse_pandas(chemin: Path) -> dict:
    df = pd.read_csv(chemin)
    manquants = {c: int(df[c].isna().sum()) for c in df.columns}
    cible = [
        {CIBLE: int(v), "count": int(n)}
        for v, n in df[CIBLE].value_counts().sort_index().items()
    ]
    num_presents = [c for c in COLONNES_NUMERIQUES if c in df.columns]
    agregats = {}
    medianes = {}
    for c in num_presents:
        agregats[f"mean_{c}"] = float(df[c].mean())
        agregats[f"std_{c}"] = float(df[c].std())
        agregats[f"min_{c}"] = float(df[c].min())
        agregats[f"max_{c}"] = float(df[c].max())
        medianes[c] = float(df[c].median())
    correlation = df[num_presents + [CIBLE]].corr()
    echantillon = df[["Credit_Bureau", CIBLE]].dropna().sample(
        n=min(20_000, len(df)), random_state=42
    )
    genre = {str(k): int(v) for k, v in df["Gender"].value_counts().items()}
    emploi = {str(k): int(v) for k, v in df["Employment_Status"].value_counts().items()}
    return {
        "moteur": "pandas",
        "lignes": int(len(df)),
        "colonnes": int(df.shape[1]),
        "manquants": manquants,
        "cible": cible,
        "total_cible": int(df[CIBLE].notna().sum()),
        "agregats": agregats,
        "medianes": medianes,
        "correlation": correlation,
        "echantillon": echantillon,
        "genre": genre,
        "emploi": emploi,
    }


def produire_figures(resultat: dict) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    manquants = pd.Series(resultat["manquants"]).sort_values(ascending=False)
    taux = (manquants / resultat["lignes"] * 100).head(20).sort_values()
    fig = go.Figure(
        go.Bar(
            x=taux.values,
            y=taux.index,
            orientation="h",
            marker_color=COULEURS["risque"],
            text=[f"{v:.1f} %" for v in taux.values],
            textposition="outside",
        )
    )
    fig.update_layout(xaxis_title="Part de valeurs manquantes (%)")
    _fig_mesures(fig, "Valeurs manquantes par variable (avant nettoyage)").write_html(
        FIGURES_DIR / "valeurs_manquantes.html", include_plotlyjs="cdn"
    )

    cible = pd.DataFrame(resultat["cible"])
    cible["statut"] = cible[CIBLE].map({1: "Défaut de paiement", 0: "Bon payeur"})
    fig = px.pie(
        cible,
        names="statut",
        values="count",
        color="statut",
        color_discrete_map={"Défaut de paiement": COULEURS["risque"], "Bon payeur": COULEURS["sur"]},
        hole=0.45,
    )
    fig.update_traces(textinfo="percent+label")
    _fig_mesures(fig, "Répartition de la variable cible « Default »").write_html(
        FIGURES_DIR / "repartition_cible.html", include_plotlyjs="cdn"
    )

    corr = resultat["correlation"]
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="Pearson"),
        )
    )
    fig.update_layout(height=720)
    _fig_mesures(fig, "Heatmap de corrélation des variables").write_html(
        FIGURES_DIR / "heatmap_correlation.html", include_plotlyjs="cdn"
    )

    ech = resultat["echantillon"].copy()
    ech["statut"] = ech[CIBLE].map({1: "Défaut", 0: "Bon payeur"})
    fig = px.box(
        ech,
        x="statut",
        y="Credit_Bureau",
        color="statut",
        color_discrete_map={"Défaut": COULEURS["risque"], "Bon payeur": COULEURS["sur"]},
        points=False,
    )
    _fig_mesures(fig, "Distribution de Credit_Bureau selon le statut de paiement").write_html(
        FIGURES_DIR / "distribution_credit_bureau.html", include_plotlyjs="cdn"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse exploratoire des données")
    parser.add_argument("--fichier", default=str(TRAIN_BRUT), help="CSV à analyser")
    args = parser.parse_args()

    chemin = Path(args.fichier)
    if not chemin.exists():
        raise SystemExit(
            f"Fichier introuvable : {chemin}\n"
            "Lancez d'abord : python codes/00_generation_donnees.py"
        )

    RESULTATS_DIR.mkdir(parents=True, exist_ok=True)
    spark = demarrer_spark()
    try:
        resultat = analyse_spark(spark, chemin) if spark is not None else analyse_pandas(chemin)
    except Exception as exc:  # pragma: no cover - repli défensif
        print(f"[AVERTISSEMENT] Analyse PySpark échouée ({exc}) — repli sur pandas.")
        resultat = analyse_pandas(chemin)

    produire_figures(resultat)

    corr = resultat["correlation"][CIBLE].drop(labels=[CIBLE]).sort_values(ascending=False)
    resume = {
        "moteur": resultat["moteur"],
        "lignes": resultat["lignes"],
        "colonnes": resultat["colonnes"],
        "taux_defaut": next(
            (r["count"] / resultat["total_cible"] for r in resultat["cible"] if r[CIBLE] == 1),
            0.0,
        ),
        "total_valeurs_manquantes": int(sum(resultat["manquants"].values())),
        "top_valeurs_manquantes": {
            k: v / resultat["lignes"] for k, v in sorted(
                resultat["manquants"].items(), key=lambda kv: kv[1], reverse=True
            )[:5]
        },
        "correlations_cible": {k: float(v) for k, v in corr.head(10).items()},
        "repartition_genre": resultat["genre"],
        "repartition_emploi": resultat["emploi"],
    }
    with open(RESULTATS_DIR / "eda_resume.json", "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2, default=float)

    print(f"Lignes                : {resume['lignes']:,}")
    print(f"Colonnes              : {resume['colonnes']}")
    print(f"Taux de défaut        : {resume['taux_defaut']:.1%}")
    print(f"Valeurs manquantes    : {resume['total_valeurs_manquantes']:,}")
    print(f"Corrélation principale: {next(iter(resume['correlations_cible'].items()))}")
    print(f"Figures               : {FIGURES_DIR}")

    if spark is not None:
        spark.stop()


if __name__ == "__main__":
    main()
