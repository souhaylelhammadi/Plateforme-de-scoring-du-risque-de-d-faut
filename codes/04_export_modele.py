#!/usr/bin/env python3
"""Export et vérification des artefacts de production.

Contrôle que le modèle retenu (Gradient Boosting), les sept modèles du vote,
le standardiseur et les paramètres de transformation sont chargeables par
l'application Streamlit, puis écrit un manifeste de traçabilité.

Usage :
    python codes/04_export_modele.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.config import (  # noqa: E402
    CIBLE,
    FEATURES,
    METRIQUES,
    MODELE_GB,
    MODELES_MULTIPLES,
    PARAMETRES,
    RAPPORT_MODELISATION,
    RESULTATS_DIR,
    STANDARDISEUR,
)

MANIFESTE = RESULTATS_DIR / "manifeste_production.json"


def main() -> None:
    manquants = [
        str(chemin)
        for chemin in (MODELE_GB, MODELES_MULTIPLES, PARAMETRES, STANDARDISEUR)
        if not chemin.exists()
    ]
    if manquants:
        raise SystemExit(
            "Artefacts manquants :\n  "
            + "\n  ".join(manquants)
            + "\nLancez d'abord : python codes/02_pretraitement.py puis python codes/03_modelisation.py"
        )

    parametres = joblib.load(PARAMETRES)
    standardiseur = joblib.load(STANDARDISEUR)
    modele_gb = joblib.load(MODELE_GB)
    modeles = joblib.load(MODELES_MULTIPLES)

    assert parametres["features"] == FEATURES, "Ordre des variables incohérent"
    assert set(standardiseur["colonnes"]) == set(parametres["colonnes_numeriques"])
    assert hasattr(modele_gb, "predict_proba")
    for nom, modele in modeles.items():
        assert hasattr(modele, "predict_proba"), f"{nom} ne fournit pas de probabilités"

    rapport = {}
    if RAPPORT_MODELISATION.exists():
        with open(RAPPORT_MODELISATION, "r", encoding="utf-8") as f:
            rapport = json.load(f)

    importances = getattr(modele_gb, "feature_importances_", None)
    manifeste = {
        "date_export": datetime.now().isoformat(timespec="seconds"),
        "modele_retenu": "Gradient Boosting",
        "nombre_modeles": len(modeles),
        "modeles": sorted(modeles),
        "features": len(parametres["features"]),
        "colonnes_numeriques": len(parametres["colonnes_numeriques"]),
        "colonnes_categorielle": len(parametres["colonnes_categorielle"]),
        "methode_imputation": parametres.get("methode_imputation"),
        "moteur_pretraitement": parametres.get("moteur"),
        "metriques_validation": rapport.get("metriques_validation_gradient_boosting"),
        "top_variables": (
            sorted(
                [
                    {"variable": f, "importance": float(i)}
                    for f, i in zip(parametres["features"], importances)
                ],
                key=lambda x: x["importance"],
                reverse=True,
            )[:10]
            if importances is not None
            else [],
        ),
        "fichiers": {
            "modele": str(MODELE_GB.relative_to(RESULTATS_DIR.parent)),
            "modeles_multiples": str(MODELES_MULTIPLES.relative_to(RESULTATS_DIR.parent)),
            "parametres": str(PARAMETRES.relative_to(RESULTATS_DIR.parent)),
            "standardiseur": str(STANDARDISEUR.relative_to(RESULTATS_DIR.parent)),
        },
    }
    with open(MANIFESTE, "w", encoding="utf-8") as f:
        json.dump(manifeste, f, ensure_ascii=False, indent=2, default=float)

    print(f"Modèle retenu        : {manifeste['modele_retenu']}")
    print(f"Modèles du vote      : {', '.join(manifeste['modeles'])}")
    print(f"Variables            : {manifeste['features']}")
    if manifeste["metriques_validation"]:
        metriques = manifeste["metriques_validation"]
        print(f"F1 (validation)      : {metriques['f1']:.3f}")
        print(f"ROC-AUC (validation) : {metriques['roc_auc']:.3f}")
    print(f"Manifeste            : {MANIFESTE}")


if __name__ == "__main__":
    main()
