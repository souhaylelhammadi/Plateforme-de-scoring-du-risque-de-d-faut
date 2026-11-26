#!/usr/bin/env python3
"""Modélisation : comparaison des 7 algorithmes et sélection du Gradient Boosting.

Protocole (chapitre IV du rapport) :
  * séparation stratifiée entraînement / validation (80 % / 20 %) ;
  * rééquilibrage SMOTE appliqué uniquement au jeu d'entraînement ;
  * évaluation sur le jeu de validation déséquilibré (F1, ROC-AUC) ;
  * optimisation légère des hyperparamètres du Gradient Boosting ;
  * export du modèle final et des figures d'analyse.

Usage :
    python codes/03_modelisation.py [--max-entrainement 40000] [--complet] [--optimiser]

Sorties : resultats/metriques_comparaison.csv, figures HTML, modèles .joblib.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.config import (  # noqa: E402
    CIBLE,
    FIGURES_DIR,
    METRIQUES,
    MODELE_GB,
    MODELES_MULTIPLES,
    OPTIMISATION,
    PARAMETRES,
    RAPPORT_MODELISATION,
    RESULTATS_DIR,
    TEST_TRANSFORME,
    TRAIN_TRANSFORME,
)

COULEURS = ["#0B1F3A", "#1E8449", "#C0392B", "#C9A227", "#5D6D7E", "#7D3C98", "#117A65"]


def construire_modeles(parametres_gb: dict | None = None) -> dict:
    gb = dict(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.10,
        subsample=0.90,
        random_state=42,
    )
    if parametres_gb:
        gb.update(parametres_gb)
    return {
        "Régression Logistique": LogisticRegression(
            max_iter=1000, C=0.5, random_state=42
        ),
        "Arbre de Décision": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Forêt Aléatoire": RandomForestClassifier(
            n_estimators=180, max_depth=14, n_jobs=-1, random_state=42
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=180, max_depth=14, n_jobs=-1, random_state=42
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(**gb),
    }


def sous_echantillonner(X, y, taille: int | None, graine: int = 42):
    if not taille or taille >= len(X):
        return X, y
    X_reduit, _, y_reduit, _ = train_test_split(
        X, y, train_size=taille, stratify=y, random_state=graine
    )
    return X_reduit, y_reduit


def evaluer(modele, X, y, seuil: float = 0.5) -> dict:
    probabilites = modele.predict_proba(X)[:, 1]
    predictions = (probabilites >= seuil).astype(int)
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "rappel": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilites),
        "_proba": probabilites,
        "_pred": predictions,
    }


def mettre_en_forme(fig: go.Figure, titre: str, hauteur: int = 460) -> go.Figure:
    fig.update_layout(
        title=titre,
        template="plotly_white",
        height=hauteur,
        font=dict(family="Inter, Arial", color="#1B2631"),
        margin=dict(l=60, r=30, t=70, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def slug(nom: str) -> str:
    return (
        nom.lower()
        .replace("é", "e").replace("è", "e").replace("ê", "e")
        .replace("ô", "o").replace(" ", "_").replace("'", "")
    )


def figure_matrice_confusion(nom: str, y, predictions, repertoire: Path) -> None:
    matrice = confusion_matrix(y, predictions)
    fig = go.Figure(
        go.Heatmap(
            z=matrice,
            x=["Prédit : bon payeur", "Prédit : défaut"],
            y=["Réel : bon payeur", "Réel : défaut"],
            colorscale="Blues",
            text=matrice,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    mettre_en_forme(fig, f"Matrice de confusion — {nom}", 420).write_html(
        repertoire / f"matrice_confusion_{slug(nom)}.html", include_plotlyjs="cdn"
    )


def figure_courbes_roc(resultats_validation: dict, y, repertoire: Path) -> None:
    fig = go.Figure()
    for i, (nom, metriques) in enumerate(resultats_validation.items()):
        fpr, tpr, _ = roc_curve(y, metriques["_proba"])
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{nom} (AUC = {metriques['roc_auc']:.3f})",
                line=dict(color=COULEURS[i % len(COULEURS)], width=2),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Hasard",
            line=dict(color="#AAB7B8", dash="dash"),
        )
    )
    fig.update_layout(
        xaxis_title="Taux de faux positifs",
        yaxis_title="Taux de vrais positifs",
    )
    mettre_en_forme(fig, "Courbes ROC comparées des sept modèles", 540).write_html(
        repertoire / "courbes_roc.html", include_plotlyjs="cdn"
    )


def figure_comparaison(metriques: pd.DataFrame, repertoire: Path) -> None:
    donnees = metriques.melt(
        id_vars="Modele", value_vars=["F1", "ROC_AUC"], var_name="Indicateur", value_name="Score"
    )
    donnees["Indicateur"] = donnees["Indicateur"].map({"F1": "F1-Score", "ROC_AUC": "ROC-AUC"})
    fig = px.bar(
        donnees,
        x="Modele",
        y="Score",
        color="Indicateur",
        barmode="group",
        color_discrete_sequence=["#0B1F3A", "#C9A227"],
        text_auto=".3f",
    )
    fig.update_layout(yaxis_range=[0, 1], xaxis_title="")
    mettre_en_forme(fig, "Comparaison des performances : F1-Score et ROC-AUC", 480).write_html(
        repertoire / "comparaison_modeles.html", include_plotlyjs="cdn"
    )


def figure_importance(modele, features, repertoire: Path) -> list:
    if not hasattr(modele, "feature_importances_"):
        return []
    importance = (
        pd.DataFrame({"Variable": features, "Importance": modele.feature_importances_})
        .sort_values("Importance", ascending=True)
        .tail(15)
    )
    fig = go.Figure(
        go.Bar(
            x=importance["Importance"],
            y=importance["Variable"],
            orientation="h",
            marker_color="#0B1F3A",
        )
    )
    fig.update_layout(xaxis_title="Importance relative")
    mettre_en_forme(fig, "Importance des variables — Gradient Boosting", 520).write_html(
        repertoire / "importance_variables.html", include_plotlyjs="cdn"
    )
    return importance.sort_values("Importance", ascending=False).to_dict("records")


def figure_courbe_apprentissage(modele, X_val, y_val, repertoire: Path) -> list:
    historique = []
    for i, proba in enumerate(modele.staged_predict_proba(X_val)):
        if (i + 1) % 10 != 0:
            continue
        predictions = (proba[:, 1] >= 0.5).astype(int)
        historique.append(
            {
                "iterations": i + 1,
                "f1": f1_score(y_val, predictions, zero_division=0),
            }
        )
    if not historique:
        return []
    donnees = pd.DataFrame(historique)
    fig = px.line(
        donnees, x="iterations", y="f1", markers=True,
        color_discrete_sequence=["#1E8449"],
    )
    fig.update_layout(xaxis_title="Nombre d'itérations", yaxis_title="F1-Score (validation)")
    mettre_en_forme(fig, "Courbe d'apprentissage du modèle Gradient Boosting", 460).write_html(
        repertoire / "courbe_apprentissage_gb.html", include_plotlyjs="cdn"
    )
    return historique


def figure_ecart_generalisation(ecarts: pd.DataFrame, repertoire: Path) -> None:
    donnees = ecarts.melt(
        id_vars="Modele", value_vars=["f1_train", "f1_validation"],
        var_name="Jeu", value_name="F1",
    )
    donnees["Jeu"] = donnees["Jeu"].map(
        {"f1_train": "Entraînement", "f1_validation": "Validation"}
    )
    fig = px.bar(
        donnees, x="Modele", y="F1", color="Jeu", barmode="group",
        color_discrete_sequence=["#5D6D7E", "#C9A227"], text_auto=".3f",
    )
    fig.update_layout(yaxis_range=[0, 1], xaxis_title="")
    mettre_en_forme(fig, "Écart de généralisation (entraînement vs validation)").write_html(
        repertoire / "ecart_generalisation.html", include_plotlyjs="cdn"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement et comparaison des modèles")
    parser.add_argument(
        "--max-entrainement", type=int, default=40_000,
        help="Taille maximale du jeu d'entraînement (0 = toutes les lignes)",
    )
    parser.add_argument("--complet", action="store_true", help="Utiliser toutes les lignes")
    parser.add_argument("--optimiser", action="store_true", help="Optimiser le Gradient Boosting")
    args = parser.parse_args()

    if not TRAIN_TRANSFORME.exists():
        raise SystemExit(
            f"Fichier introuvable : {TRAIN_TRANSFORME}\n"
            "Lancez d'abord : python codes/02_pretraitement.py"
        )
    RESULTATS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    parametres = joblib.load(PARAMETRES)
    features = parametres["features"]
    train = pd.read_csv(TRAIN_TRANSFORME)
    test = pd.read_csv(TEST_TRANSFORME)
    X = train[features]
    y = train[CIBLE].astype(int)
    X_test = test[features]
    y_test = test[CIBLE].astype(int) if CIBLE in test.columns else None

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, y_train = sous_echantillonner(
        X_train, y_train, None if args.complet else args.max_entrainement
    )
    print(f"Entraînement : {len(X_train):,} lignes | Validation : {len(X_val):,} lignes")
    print(f"Défauts (entraînement avant SMOTE) : {y_train.mean():.1%}")

    debut = time.time()
    X_resample, y_resample = SMOTE(random_state=42, n_jobs=-1).fit_resample(X_train, y_train)
    print(
        f"SMOTE : {len(X_train):,} -> {len(X_resample):,} lignes "
        f"({y_resample.mean():.1%} de défauts) en {time.time() - debut:.1f}s"
    )

    parametres_gb = None
    optimisation = {}
    if args.optimiser:
        print("Optimisation des hyperparamètres du Gradient Boosting...")
        X_opt, y_opt = sous_echantillonner(X_train, y_train, 12_000, graine=7)
        X_opt, y_opt = SMOTE(random_state=42, n_jobs=-1).fit_resample(X_opt, y_opt)
        recherche = GridSearchCV(
            GradientBoostingClassifier(
                n_estimators=100, subsample=0.9, random_state=42
            ),
            {"max_depth": [2, 3], "learning_rate": [0.08, 0.15]},
            scoring="f1",
            cv=3,
            n_jobs=-1,
        )
        recherche.fit(X_opt, y_opt)
        parametres_gb = dict(recherche.best_params_, n_estimators=150)
        optimisation = {
            "meilleurs_parametres": recherche.best_params_,
            "meilleur_score_f1": float(recherche.best_score_),
            "grille": recherche.param_grid,
        }
        with open(OPTIMISATION, "w", encoding="utf-8") as f:
            json.dump(optimisation, f, ensure_ascii=False, indent=2)
        print(f"Meilleurs paramètres : {recherche.best_params_}")

    modeles = construire_modeles(parametres_gb)
    metriques_validation = {}
    lignes = []
    ecarts = []
    modeles_entraines = {}

    for nom, modele in modeles.items():
        debut = time.time()
        modele.fit(X_resample, y_resample)
        resultat = evaluer(modele, X_val, y_val)
        duree = time.time() - debut
        resultat_train = evaluer(modele, X_train, y_train)
        modeles_entraines[nom] = modele
        metriques_validation[nom] = resultat
        lignes.append(
            {
                "Modele": nom,
                "Accuracy": resultat["accuracy"],
                "Precision": resultat["precision"],
                "Rappel": resultat["rappel"],
                "F1": resultat["f1"],
                "ROC_AUC": resultat["roc_auc"],
                "Duree_s": round(duree, 1),
            }
        )
        ecarts.append(
            {
                "Modele": nom,
                "f1_train": resultat_train["f1"],
                "f1_validation": resultat["f1"],
            }
        )
        print(
            f"  {nom:<22} F1={resultat['f1']:.3f}  AUC={resultat['roc_auc']:.3f}  "
            f"({duree:.0f}s)"
        )
        figure_matrice_confusion(nom, y_val, resultat["_pred"], FIGURES_DIR)

    metriques = pd.DataFrame(lignes).sort_values("F1", ascending=False).reset_index(drop=True)
    metriques.to_csv(METRIQUES, index=False)
    figure_comparaison(metriques, FIGURES_DIR)
    figure_courbes_roc(metriques_validation, y_val, FIGURES_DIR)
    ecarts_df = pd.DataFrame(ecarts)
    figure_ecart_generalisation(ecarts_df, FIGURES_DIR)

    meilleur_nom = metriques.iloc[0]["Modele"]
    modele_gb = modeles_entraines["Gradient Boosting"]
    importances = figure_importance(modele_gb, features, FIGURES_DIR)
    historique = figure_courbe_apprentissage(modele_gb, X_val, y_val, FIGURES_DIR)

    metrics_test = evaluer(modele_gb, X_test, y_test) if y_test is not None else None
    metrics_val_gb = metriques_validation["Gradient Boosting"]

    MODELES_MULTIPLES.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modeles_entraines, MODELES_MULTIPLES)
    joblib.dump(modele_gb, MODELE_GB)

    rapport = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "features": features,
        "lignes_entrainement": int(len(X_train)),
        "lignes_validation": int(len(X_val)),
        "lignes_apres_smote": int(len(X_resample)),
        "meilleur_modele": meilleur_nom,
        "modele_retenu": "Gradient Boosting",
        "optimisation": optimisation,
        "metriques_validation_gradient_boosting": {
            k: float(v) for k, v in metrics_val_gb.items() if not k.startswith("_")
        },
        "metriques_test_gradient_boosting": (
            {k: float(v) for k, v in metrics_test.items() if not k.startswith("_")}
            if metrics_test
            else None
        ),
        "ecart_generalisation": ecarts_df.to_dict("records"),
        "importance_variables": importances[:10],
        "courbe_apprentissage": historique,
        "classement": metriques.to_dict("records"),
    }
    with open(RAPPORT_MODELISATION, "w", encoding="utf-8") as f:
        json.dump(rapport, f, ensure_ascii=False, indent=2, default=float)

    print("\nClassement (validation) :")
    print(metriques[["Modele", "F1", "ROC_AUC"]].to_string(index=False))
    if metrics_test:
        print(
            f"\nGradient Boosting sur le jeu de test : "
            f"F1={metrics_test['f1']:.3f}  ROC-AUC={metrics_test['roc_auc']:.3f}"
        )
    print(f"\nModèles exportés : {MODELES_MULTIPLES}")


if __name__ == "__main__":
    main()
