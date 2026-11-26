"""Persistance sécurisée et Replication Set.

Chaque dossier analysé est écrit :
  1. dans temp/ (fichier temporaire complet et vérifié),
  2. puis déplacé de façon atomique vers le Replication Set
     stockage/principale, stockage/n1 et stockage/n2,
  3. avec une entrée dans logs/journal_systeme.log.

La fonction `verifier_et_restaurer_donnees()` compare les trois emplacements
et recopie tout fichier manquant ou corrompu.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .config import (
    DOSSIERS_STOCKAGE,
    JOURNAL_SYSTEME,
    LOGS_DIR,
    SITES_REPLICATION,
    STOCKAGE_DIR,
    TEMP_DIR,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)

_logger = logging.getLogger("credit_score")
_logger.setLevel(logging.INFO)
if not _logger.handlers:
    _handler = logging.FileHandler(JOURNAL_SYSTEME, encoding="utf-8")
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    _logger.addHandler(_handler)


def journaliser(message: str, niveau: str = "INFO") -> None:
    """Écrit un événement horodaté dans logs/journal_systeme.log."""
    niveau = niveau.upper()
    getattr(_logger, niveau.lower(), _logger.info)(message)


def _assurer_arborescence() -> None:
    for site in SITES_REPLICATION:
        for dossier in DOSSIERS_STOCKAGE.values():
            (STOCKAGE_DIR / site / dossier).mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)


def _empreinte(chemin: Path) -> str:
    """SHA-256 d'un fichier, utilisé pour vérifier l'intégrité."""
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(65536), b""):
            h.update(bloc)
    return h.hexdigest()


def _ecrire_temp(contenu: dict, nom_fichier: str) -> Path:
    """Écriture complète dans temp/ avant tout déplacement atomique."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temporaire = TEMP_DIR / f".{nom_fichier}.part"
    with open(temporaire, "w", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if temporaire.stat().st_size == 0:
        raise IOError("Fichier temporaire vide, écriture interrompue")
    return temporaire


def sauvegarder_dossier(donnees: Dict, statut: str) -> Dict:
    """Enregistre un dossier client sur les trois emplacements du Replication Set.

    `statut` vaut "accepte" ou "refuse" et détermine le sous-dossier cible.
    Retourne un rapport de sauvegarde exploité par l'interface Streamlit.
    """
    _assurer_arborescence()
    statut = statut.lower()
    if statut not in DOSSIERS_STOCKAGE:
        raise ValueError(f"Statut inconnu : {statut}")

    identifiant = donnees.get("id_dossier") or datetime.now().strftime("%Y%m%d%H%M%S%f")
    # Nomenclature du rapport : YYYYMMDDHHMMSS_<id>.json
    nom_fichier = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{identifiant}.json"
    sous_dossier = DOSSIERS_STOCKAGE[statut]

    try:
        temporaire = _ecrire_temp(donnees, nom_fichier)
    except Exception as exc:  # pragma: no cover - disque indisponible
        journaliser(f"Échec écriture temporaire {nom_fichier} : {exc}", "ERROR")
        return {
            "succes": False,
            "nom_fichier": nom_fichier,
            "statut": statut,
            "sites_ok": [],
            "echecs": [f"temp : {exc}"],
            "message": "Échec de l'écriture temporaire",
        }

    sites_ok: List[str] = []
    echecs: List[str] = []
    for site in SITES_REPLICATION:
        cible = STOCKAGE_DIR / site / sous_dossier / nom_fichier
        try:
            cible.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(temporaire), str(cible))
            if cible.stat().st_size == 0:
                raise IOError("fichier vide")
            sites_ok.append(site)
            if site != SITES_REPLICATION[-1]:
                # le fichier est recopié vers l'emplacement suivant
                shutil.copy2(str(cible), str(TEMP_DIR / nom_fichier))
                temporaire = TEMP_DIR / nom_fichier
        except Exception as exc:  # pragma: no cover - site indisponible
            echecs.append(f"{site} : {exc}")
            journaliser(f"Site {site} inaccessible pour {nom_fichier} : {exc}", "WARNING")

    # nettoyage du temporaire résiduel
    for residuel in (TEMP_DIR / nom_fichier, TEMP_DIR / f".{nom_fichier}.part"):
        if residuel.exists():
            try:
                residuel.unlink()
            except OSError:
                pass

    succes = len(sites_ok) == len(SITES_REPLICATION)
    niveau = "INFO" if succes else "WARNING"
    journaliser(
        f"Dossier {identifiant} enregistré ({statut}) sur {len(sites_ok)}/{len(SITES_REPLICATION)} sites — {nom_fichier}",
        niveau,
    )
    return {
        "succes": succes,
        "nom_fichier": nom_fichier,
        "statut": statut,
        "sites_ok": sites_ok,
        "echecs": echecs,
        "message": (
            "Opération réussie sur TOUS les emplacements du Replication Set"
            if succes
            else "Sauvegarde partielle : un emplacement est indisponible"
        ),
    }


def verifier_et_restaurer_donnees() -> Dict:
    """Compare les trois emplacements, restaure les fichiers absents/corrompus.

    Fonction exécutée après chaque analyse et depuis l'interface (journal).
    """
    _assurer_arborescence()
    rapport = {
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "fichiers_controles": 0,
        "fichiers_restaures": 0,
        "fichiers_corrompus": 0,
        "details": [],
    }

    for dossier in DOSSIERS_STOCKAGE.values():
        reference = STOCKAGE_DIR / SITES_REPLICATION[0] / dossier
        if not reference.exists():
            continue
        noms = {p.name for p in reference.glob("*.json")}
        for site in SITES_REPLICATION[1:]:
            dossier_site = STOCKAGE_DIR / site / dossier
            noms |= {p.name for p in dossier_site.glob("*.json")}

        for nom in sorted(noms):
            rapport["fichiers_controles"] += 1
            empreintes = {}
            for site in SITES_REPLICATION:
                chemin = STOCKAGE_DIR / site / dossier / nom
                if chemin.exists() and chemin.stat().st_size > 0:
                    empreintes[site] = _empreinte(chemin)

            if not empreintes:
                rapport["details"].append(f"{nom} : aucune copie valide")
                continue

            site_source = next(iter(empreintes))
            empreinte_ref = empreintes[site_source]
            for site in SITES_REPLICATION:
                if empreintes.get(site) == empreinte_ref:
                    continue
                cible = STOCKAGE_DIR / site / dossier / nom
                try:
                    if site in empreintes:
                        rapport["fichiers_corrompus"] += 1
                    shutil.copy2(
                        str(STOCKAGE_DIR / site_source / dossier / nom), str(cible)
                    )
                    rapport["fichiers_restaures"] += 1
                    rapport["details"].append(
                        f"{nom} : restauré sur {site} depuis {site_source}"
                    )
                except Exception as exc:  # pragma: no cover
                    rapport["details"].append(f"{nom} : échec restauration {site} ({exc})")

    journaliser(
        "Vérification Replication Set : "
        f"{rapport['fichiers_controles']} fichier(s) contrôlé(s), "
        f"{rapport['fichiers_restaures']} restauré(s), "
        f"{rapport['fichiers_corrompus']} corrompu(s)",
        "INFO" if rapport["fichiers_restaures"] == 0 else "WARNING",
    )
    return rapport


def lire_journal(limite: int = 300) -> List[str]:
    """Retourne les dernières lignes du journal système."""
    if not JOURNAL_SYSTEME.exists():
        return ["Aucun événement enregistré pour le moment."]
    with open(JOURNAL_SYSTEME, "r", encoding="utf-8", errors="replace") as f:
        lignes = f.readlines()
    return [ligne.rstrip("\n") for ligne in lignes[-limite:]]
