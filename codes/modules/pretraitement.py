"""Reproduction, côté application, des transformations du pipeline PySpark.

Le module applique exactement les paramètres exportés par `02_pretraitement.py`
(médianes, encodages StringIndexer, moyennes/écarts-types du StandardScaler)
afin que la saisie utilisateur produise le même vecteur de 37 colonnes que
celui utilisé à l'entraînement.
"""

from __future__ import annotations

from typing import Dict

import joblib
import numpy as np
import pandas as pd

from .config import PARAMETRES


def charger_parametres(chemin=PARAMETRES) -> Dict:
    return joblib.load(chemin)


def construire_vecteur(saisie: Dict, parametres: Dict) -> pd.DataFrame:
    """Construit une ligne de 37 variables encodées et standardisées."""
    valeurs = dict(parametres.get("valeurs_reference", {}))
    valeurs.update({k: v for k, v in saisie.items() if v is not None})

    ligne = []
    for colonne in parametres["features"]:
        valeur = valeurs.get(colonne)
        if colonne in parametres["colonnes_numeriques"]:
            if valeur is None or (isinstance(valeur, float) and np.isnan(valeur)):
                valeur = parametres["medianes"][colonne]
            moyenne = parametres["moyennes"][colonne]
            ecart = parametres["ecarts_types"][colonne] or 1.0
            ligne.append((float(valeur) - float(moyenne)) / float(ecart))
        else:
            mapping = parametres["encodages"].get(colonne, {})
            cle = "MANQUANT" if valeur is None or str(valeur).strip() == "" else str(valeur)
            index = mapping.get(cle, mapping.get("MANQUANT", len(mapping)))
            ligne.append(float(index))

    return pd.DataFrame([ligne], columns=parametres["features"])


def constituer_dossier_client(saisie, parametres) -> Dict:
    """Assemble les 21 champs du formulaire et les 16 valeurs de référence."""
    dossier = dict(parametres.get("valeurs_reference", {}))
    dossier.update(saisie)
    # Conversion de l'âge en jours, comme dans le jeu de données d'origine
    if "age_annees" in saisie:
        dossier["Age_Days"] = int(round(float(saisie["age_annees"]) * 365.25))
    dossier.pop("age_annees", None)
    return dossier
