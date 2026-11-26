#!/usr/bin/env python3
"""Plateforme web de scoring du risque de défaut — Streamlit.

Deux modules (chapitre V du rapport) :
  * Prédiction du défaut : formulaire de 21 champs, règle métier prioritaire,
    inférence des sept modèles, vote majoritaire pondéré, sauvegarde répliquée ;
  * Tableau de bord & statistiques : indicateurs du portefeuille, facteurs
    d'influence et distribution du risque.

Lancement :
    streamlit run codes/app.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.config import (  # noqa: E402
    CIBLE,
    COLONNES_NUMERIQUES,
    JOURNAL_SYSTEME,
    METRIQUES,
    MODELES_MULTIPLES,
    NOM_APPLICATION,
    PARAMETRES,
    POIDS_MODELES,
    PROBABILITE_REFUS_REGLE,
    RAPPORT_MODELISATION,
    SEUIL_DECISION,
    SEUIL_RATIO_ANNUITE,
    SITES_REPLICATION,
    SEUIL_REVENU_MIN,
    SOUS_TITRE_APPLICATION,
    STOCKAGE_DIR,
    TEST_NETTOYE,
    TRAIN_NETTOYE,
)
from modules.pretraitement import constituer_dossier_client, construire_vecteur  # noqa: E402
from modules.replication import (  # noqa: E402
    journaliser,
    lire_journal,
    sauvegarder_dossier,
    verifier_et_restaurer_donnees,
)

st.set_page_config(
    page_title=f"{NOM_APPLICATION} — Prédiction du défaut",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

COULEURS = {
    "primaire": "#0B1F3A",
    "accent": "#C9A227",
    "risque": "#C0392B",
    "sur": "#1E8449",
    "neutre": "#5D6D7E",
    "fond": "#F4F6F8",
}

LABELS_VARIABLES = {
    "Credit_Bureau": "Score Credit_Bureau",
    "Score_Source_2": "Score Source 2",
    "Monthly_Income": "Revenu mensuel",
    "Annuity_Amount": "Annuité du crédit",
    "Loan_Amount": "Montant du crédit",
    "Employment_Tenure_Years": "Ancienneté professionnelle",
    "Housing_Tenure_Years": "Ancienneté dans le logement",
    "Age_Days": "Âge",
    "Active_Loan": "Crédits en cours",
    "Overdue_Loan": "Retards de paiement",
    "Existing_Loan_Balance": "Encours bancaire",
    "Credit_History_Years": "Historique de crédit",
    "Interest_Rate": "Taux d'intérêt",
    "Loan_Term_Months": "Durée du prêt",
    "Asset_Value": "Valeur du bien",
    "Closed_Loan": "Crédits clôturés",
    "Num_Children": "Nombre d'enfants",
    "Phone_Change": "Changement de téléphone",
    "Application_Process_Hour": "Heure de la demande",
}

CSS = """
<style>
  .stApp { background: #F4F6F8; }
  section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #08182E 0%, #0B1F3A 55%, #122C4F 100%);
  }
  section[data-testid="stSidebar"] * { color: #E8EEF5 !important; }
  section[data-testid="stSidebar"] .stRadio label { padding: 6px 0; }
  .bloc-logo { display:flex; align-items:center; gap:12px; margin: 4px 0 18px 0; }
  .logo-carre {
      width:46px; height:46px; border-radius:12px; background:#C9A227;
      color:#0B1F3A; font-weight:800; font-size:19px;
      display:flex; align-items:center; justify-content:center;
  }
  .logo-titre { font-size:15px; font-weight:800; letter-spacing:.06em; color:#fff; }
  .logo-sous { font-size:11px; color:#9FB3C8 !important; }
  .hero {
      background: linear-gradient(120deg, #0B1F3A 0%, #14365E 70%, #1B4270 100%);
      border-radius: 18px; padding: 30px 34px; margin-bottom: 22px;
      border-bottom: 4px solid #C9A227;
  }
  .hero .kicker { color:#C9A227; font-size:12px; letter-spacing:.18em; font-weight:700; }
  .hero h1 { color:#FFFFFF; font-size:31px; margin:8px 0 6px 0; }
  .hero p { color:#C5D3E2; margin:0; font-size:15px; }
  div[data-testid="stMetric"] {
      background:#FFFFFF; border-radius:14px; padding:16px 18px;
      box-shadow: 0 2px 10px rgba(11,31,58,.08);
      border-left: 4px solid #C9A227;
  }
  div[data-testid="stMetricLabel"] p { color:#5D6D7E; font-size:13px; }
  div[data-testid="stMetricValue"] { color:#0B1F3A; }
  .resultat { border-radius:16px; padding:22px 26px; margin: 8px 0 18px 0; }
  .resultat .titre { font-size:23px; font-weight:800; letter-spacing:.02em; }
  .resultat .detail { font-size:15px; margin-top:6px; }
  .resultat-accepte { background:#EAF7EF; border:2px solid #1E8449; color:#145A32; }
  .resultat-refuse  { background:#FDECEA; border:2px solid #C0392B; color:#7B241C; }
  .carte {
      background:#FFFFFF; border-radius:14px; padding:18px 20px;
      box-shadow:0 2px 10px rgba(11,31,58,.07); margin-bottom:14px;
  }
  .carte h4 { margin:0 0 6px 0; color:#0B1F3A; }
  .carte p { margin:0; color:#5D6D7E; font-size:13px; }
  .badge {
      display:inline-block; background:#EAF0F6; color:#0B1F3A;
      border-radius:20px; padding:4px 12px; font-size:12px; font-weight:600;
      margin-right:6px;
  }
  .stButton>button, .stFormSubmitButton>button {
      background:#0B1F3A; color:#FFFFFF; border:0; border-radius:10px;
      padding:10px 18px; font-weight:700;
  }
  .stButton>button:hover, .stFormSubmitButton>button:hover {
      background:#14365E; color:#FFFFFF;
  }
  h2, h3, h4 { color:#0B1F3A; }
  footer { visibility:hidden; }
</style>
"""


# --------------------------------------------------------------------------
# Chargement des ressources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def charger_artefacts():
    parametres = joblib.load(PARAMETRES)
    modeles = joblib.load(MODELES_MULTIPLES)
    return parametres, modeles


@st.cache_data(show_spinner=False)
def charger_donnees(jeu: str) -> pd.DataFrame:
    chemin = TRAIN_NETTOYE if jeu == "Entraînement" else TEST_NETTOYE
    return pd.read_csv(chemin)


@st.cache_data(show_spinner=False)
def charger_rapport() -> dict:
    if not RAPPORT_MODELISATION.exists():
        return {}
    with open(RAPPORT_MODELISATION, "r", encoding="utf-8") as f:
        return json.load(f)


def pct(valeur: float) -> str:
    return f"{valeur * 100:.1f} %".replace(".", ",")


def euros(valeur: float) -> str:
    return f"{valeur:,.0f} €".replace(",", " ")


def mettre_en_forme(fig: go.Figure, titre: str, hauteur: int = 380) -> go.Figure:
    fig.update_layout(
        title=titre,
        template="plotly_white",
        height=hauteur,
        margin=dict(l=20, r=20, t=60, b=20),
        font=dict(family="Inter, Arial", color="#1B2631"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def banniere(titre: str, sous_titre: str, kicker: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="kicker">{kicker}</div>
            <h1>{titre}</h1>
            <p>{sous_titre}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def barre_laterale() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="bloc-logo">
                <div class="logo-carre">CS</div>
                <div>
                    <div class="logo-titre">CREDIT SCORE IA</div>
                    <div class="logo-sous">Scoring du risque de défaut</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        module = st.radio(
            "Navigation",
            [
                "Prédiction du défaut",
                "Tableau de Bord & Statistiques",
                "Journal des événements",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:12px; color:#9FB3C8;">
              <span class="badge" style="background:#14365E;color:#E8EEF5;">7 modèles</span>
              <span class="badge" style="background:#14365E;color:#E8EEF5;">Replication Set 3/3</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("EST Oujda — Projet de fin d'études")
        st.caption("Gradient Boosting · SMOTE · PySpark")
    return module


# --------------------------------------------------------------------------
# Module de prédiction
# --------------------------------------------------------------------------
def formulaire_prediction(parametres: dict) -> dict | None:
    modalites = parametres["modalites"]
    medianes = parametres["medianes"]

    def choix(colonne, defaut):
        """Modalités de la colonne et indice de la valeur proposée par défaut."""
        liste = modalites.get(colonne) or [defaut]
        return liste, (liste.index(defaut) if defaut in liste else 0)

    with st.form("formulaire_prediction", clear_on_submit=False):
        st.markdown("#### Informations générales")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input(
                "Âge (années)", min_value=18, max_value=75,
                value=int(round(medianes.get("Age_Days", 40 * 365.25) / 365.25)),
            )
        with c2:
            genre = st.selectbox("Genre", *choix("Gender", "Femme"))
        with c3:
            situation = st.selectbox(
                "Situation familiale", *choix("Marital_Status", "Marié(e)")
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            enfants = st.number_input(
                "Nombre d'enfants", min_value=0, max_value=7,
                value=int(medianes.get("Num_Children", 1)),
            )
        with c2:
            education = st.selectbox(
                "Niveau d'études", *choix("Education_Level", "Lycée")
            )
        with c3:
            anciennete_logement = st.number_input(
                "Ancienneté dans le logement (années)", min_value=0.0, max_value=40.0,
                value=float(round(medianes.get("Housing_Tenure_Years", 5), 1)), step=0.5,
            )

        st.markdown("#### Situation professionnelle")
        c1, c2, c3 = st.columns(3)
        with c1:
            revenu = st.number_input(
                "Revenu mensuel (€)", min_value=0, max_value=30_000,
                value=int(medianes.get("Monthly_Income", 1800)), step=100,
            )
        with c2:
            statut_emploi = st.selectbox(
                "Statut d'emploi", *choix("Employment_Status", "Salarié")
            )
        with c3:
            anciennete = st.number_input(
                "Ancienneté professionnelle (années)", min_value=0.0, max_value=42.0,
                value=float(round(medianes.get("Employment_Tenure_Years", 5), 1)), step=0.5,
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            profession = st.selectbox(
                "Catégorie professionnelle", *choix("Profession_Category", "Employé")
            )
        with c2:
            changement_tel = st.selectbox(
                "Changement de téléphone récent", ["Non", "Oui"], index=0
            )
        with c3:
            equipement = st.selectbox(
                "Équipement en communication",
                *choix("Communication_Equipment", "Smartphone"),
            )

        st.markdown("#### Informations crédit et logement")
        c1, c2, c3 = st.columns(3)
        with c1:
            montant = st.number_input(
                "Montant du crédit (€)", min_value=1_000, max_value=120_000,
                value=int(medianes.get("Loan_Amount", 18_000)), step=500,
            )
        with c2:
            annuite = st.number_input(
                "Annuité mensuelle (€)", min_value=0, max_value=6_000,
                value=int(medianes.get("Annuity_Amount", 400)), step=10,
            )
        with c3:
            valeur_bien = st.number_input(
                "Valeur du bien (€)", min_value=1_000, max_value=180_000,
                value=int(medianes.get("Asset_Value", 25_000)), step=500,
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            type_credit = st.selectbox(
                "Type de crédit", *choix("Loan_Type", "Crédit auto neuf")
            )
        with c2:
            statut_propriete = st.selectbox(
                "Statut de propriété", *choix("Property_Status", "Locataire")
            )
        with c3:
            type_logement = st.selectbox(
                "Type de logement", *choix("Housing_Type", "Appartement")
            )

        st.markdown("#### Historique bancaire et stabilité")
        c1, c2, c3 = st.columns(3)
        with c1:
            credit_bureau = st.number_input(
                "Score Credit_Bureau (points de risque)", min_value=0.0, max_value=20.0,
                value=float(round(medianes.get("Credit_Bureau", 3), 1)), step=0.5,
            )
        with c2:
            score_source2 = st.number_input(
                "Score Source 2 (0 à 100)", min_value=0.0, max_value=100.0,
                value=float(round(medianes.get("Score_Source_2", 30), 1)), step=1.0,
            )
        with c3:
            credits_en_cours = st.number_input(
                "Crédits en cours", min_value=0, max_value=10,
                value=int(medianes.get("Active_Loan", 1)),
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            retards = st.number_input(
                "Retards de paiement", min_value=0, max_value=6,
                value=int(medianes.get("Overdue_Loan", 0)),
            )
        with c2:
            cercle_social = st.selectbox(
                "Cercle social en défaut", ["Non", "Oui"], index=0
            )
        with c3:
            st.markdown(
                "<div style='padding-top:32px;color:#5D6D7E;font-size:13px;'>"
                "Les 21 champs sont combinés aux valeurs de référence du modèle "
                "pour reconstituer les 37 variables.</div>",
                unsafe_allow_html=True,
            )

        soumission = st.form_submit_button(
            "Lancer l'analyse et la sauvegarde", use_container_width=True
        )

    if not soumission:
        return None

    return {
        "age_annees": float(age),
        "Gender": genre,
        "Marital_Status": situation,
        "Num_Children": int(enfants),
        "Education_Level": education,
        "Housing_Tenure_Years": float(anciennete_logement),
        "Monthly_Income": float(revenu),
        "Employment_Status": statut_emploi,
        "Employment_Tenure_Years": float(anciennete),
        "Profession_Category": profession,
        "Phone_Change": 1 if changement_tel == "Oui" else 0,
        "Communication_Equipment": equipement,
        "Loan_Amount": float(montant),
        "Annuity_Amount": float(annuite),
        "Asset_Value": float(valeur_bien),
        "Loan_Type": type_credit,
        "Property_Status": statut_propriete,
        "Housing_Type": type_logement,
        "Credit_Bureau": float(credit_bureau),
        "Score_Source_2": float(score_source2),
        "Active_Loan": int(credits_en_cours),
        "Overdue_Loan": int(retards),
        "Social_Circle_Default": cercle_social,
    }


def regle_metier(saisie: dict) -> list:
    motifs = []
    revenu = saisie["Monthly_Income"]
    annuite = saisie["Annuity_Amount"]
    if revenu < SEUIL_REVENU_MIN:
        motifs.append(f"revenu mensuel inférieur à {SEUIL_REVENU_MIN:.0f} €")
    if revenu > 0 and annuite > SEUIL_RATIO_ANNUITE * revenu:
        motifs.append("annuité supérieure à 40 % du revenu")
    if saisie["Employment_Status"] == "Sans emploi":
        motifs.append("absence d'emploi")
    return motifs


def afficher_resultat(saisie, parametres, modeles) -> None:
    dossier = constituer_dossier_client(saisie, parametres)
    vecteur = construire_vecteur(dossier, parametres)

    probabilites = {
        nom: float(modele.predict_proba(vecteur)[0, 1])
        for nom, modele in modeles.items()
    }
    poids_total = sum(POIDS_MODELES.get(nom, 1.0) for nom in probabilites)
    proba_ponderee = sum(
        probabilites[nom] * POIDS_MODELES.get(nom, 1.0) for nom in probabilites
    ) / poids_total

    motifs = regle_metier(saisie)
    if motifs:
        proba_finale = PROBABILITE_REFUS_REGLE
        refuse = True
    else:
        proba_finale = proba_ponderee
        refuse = proba_finale >= SEUIL_DECISION

    statut = "refuse" if refuse else "accepte"
    libelle = "REFUSÉ — RISQUE ÉLEVÉ" if refuse else "ACCEPTÉ — RISQUE FAIBLE"
    classe = "resultat-refuse" if refuse else "resultat-accepte"

    st.markdown(
        f"""
        <div class="resultat {classe}">
            <div class="titre">CLIENT {libelle}</div>
            <div class="detail">Probabilité moyenne de défaut :
                <b>{pct(proba_finale)}</b> · Seuil de décision : {pct(SEUIL_DECISION)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1.1, 1, 1])
    with c1:
        jauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=proba_finale * 100,
                number={"suffix": " %", "font": {"size": 34}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": COULEURS["risque"] if refuse else COULEURS["sur"]},
                    "steps": [
                        {"range": [0, 25], "color": "#E9F7EF"},
                        {"range": [25, 50], "color": "#FCF3CF"},
                        {"range": [50, 100], "color": "#FDEDEC"},
                    ],
                    "threshold": {
                        "line": {"color": COULEURS["primaire"], "width": 3},
                        "thickness": 0.8,
                        "value": SEUIL_DECISION * 100,
                    },
                },
                title={"text": "Probabilité de défaut"},
            )
        )
        jauge.update_layout(
            height=280, margin=dict(l=20, r=20, t=50, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(jauge, use_container_width=True)
    with c2:
        st.metric("Règle métier prioritaire", "Activée" if motifs else "Désactivée")
        st.metric(
            "Vote pondéré",
            "Refus" if proba_ponderee >= SEUIL_DECISION else "Acceptation",
            delta=f"{pct(proba_ponderee)} de défaut",
            delta_color="inverse",
        )
    with c3:
        st.metric("Modèles consultés", len(probabilites))
        st.metric(
            "Convergence",
            f"{sum(1 for p in probabilites.values() if (p >= SEUIL_DECISION) == refuse)}/{len(probabilites)}",
            delta="unanimité" if all((p >= SEUIL_DECISION) == refuse for p in probabilites.values()) else "avis partagés",
            delta_color="off",
        )

    if motifs:
        st.warning(
            "Règle métier déclenchée : " + " ; ".join(motifs)
            + ". Le refus est prononcé sans tenir compte du score des modèles."
        )

    st.markdown("##### Détail des prédictions par modèle")
    lignes = []
    for nom, proba in sorted(probabilites.items(), key=lambda kv: kv[1], reverse=True):
        lignes.append(
            {
                "Modèle": nom,
                "Poids": POIDS_MODELES.get(nom, 1.0),
                "Prédiction": "Défaut" if proba >= SEUIL_DECISION else "Bon payeur",
                "Probabilité de défaut": pct(proba),
                "Statut": "Risque élevé" if proba >= SEUIL_DECISION else "Risque faible",
            }
        )
    st.dataframe(
        pd.DataFrame(lignes),
        hide_index=True,
        use_container_width=True,
    )

    # ---------------------------------------------------------------- sauvegarde
    identifiant = datetime.now().strftime("%Y%m%d%H%M%S%f")
    dossier_lisible = {
        cle: (valeur.item() if isinstance(valeur, np.generic) else valeur)
        for cle, valeur in dossier.items()
    }
    payload = {
        "id_dossier": identifiant,
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "donnees_client": dossier_lisible,
        "resultats_modeles": {
            nom: {
                "probabilite_defaut": round(proba, 6),
                "prediction": "defaut" if proba >= SEUIL_DECISION else "bon_payeur",
                "poids_vote": POIDS_MODELES.get(nom, 1.0),
            }
            for nom, proba in probabilites.items()
        },
        "probabilite_moyenne": round(proba_ponderee, 6),
        "probabilite_finale": round(proba_finale, 6),
        "seuil_decision": SEUIL_DECISION,
        "regle_metier": {"activee": bool(motifs), "motifs": motifs},
        "decision": "refuse" if refuse else "accepte",
        "statut": "REFUSÉ - RISQUE ÉLEVÉ" if refuse else "ACCEPTÉ - RISQUE FAIBLE",
        "modele_reference": "Gradient Boosting",
    }

    rapport = sauvegarder_dossier(payload, statut)
    verification = verifier_et_restaurer_donnees()

    st.markdown("##### Rapport de sauvegarde et réplication")
    if rapport["succes"]:
        st.success(
            f"{rapport['message']} — {len(rapport['sites_ok'])}/3 emplacements "
            f"(principale, n1, n2)"
        )
    else:
        st.warning(
            f"{rapport['message']} — sites OK : {', '.join(rapport['sites_ok']) or 'aucun'}"
        )
    st.caption(
        f"Fichier : {rapport['nom_fichier']} · Intégrité vérifiée sur "
        f"{verification['fichiers_controles']} fichier(s)."
    )
    with st.expander("Fichier JSON généré"):
        st.json(payload)


def page_prediction(parametres: dict, modeles: dict) -> None:
    banniere(
        "Prédiction du défaut de paiement",
        "Évaluation individuelle d'une demande de crédit automobile par sept modèles "
        "de Machine Learning et une règle métier prioritaire.",
        "MODULE OPÉRATIONNEL",
    )
    saisie = formulaire_prediction(parametres)
    if saisie is None:
        st.info(
            "Renseignez les 21 caractéristiques du demandeur puis lancez l'analyse. "
            "Le dossier est enregistré en JSON sur les trois emplacements du Replication Set."
        )
        return
    afficher_resultat(saisie, parametres, modeles)


# --------------------------------------------------------------------------
# Tableau de bord
# --------------------------------------------------------------------------
def page_tableau_de_bord() -> None:
    banniere(
        "Tableau de bord analytique",
        "Supervision du portefeuille, structure des dossiers et facteurs "
        "d'influence sur le risque de défaut.",
        "PILOTAGE & STATISTIQUES",
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        jeu = st.radio(
            "Jeu de données analysé", ["Entraînement", "Test"],
            horizontal=True, label_visibility="collapsed",
        )
    with c2:
        rapport = charger_rapport()
        metriques = rapport.get("metriques_validation_gradient_boosting")
        if metriques:
            st.caption(
                f"Modèle Gradient Boosting · F1 = {metriques['f1']:.3f} · "
                f"ROC-AUC = {metriques['roc_auc']:.3f}"
            )

    try:
        donnees = charger_donnees(jeu)
    except FileNotFoundError:
        st.error(
            "Données nettoyées introuvables. Lancez `python codes/02_pretraitement.py`."
        )
        return

    a_cible = CIBLE in donnees.columns

    st.markdown("#### Indicateurs globaux")
    k1, k2, k3 = st.columns(3)
    k4, k5, k6 = st.columns(3)
    k1.metric("Dossiers analysés", f"{len(donnees):,}".replace(",", " "))
    k2.metric(
        "Taux de défaut",
        pct(donnees[CIBLE].mean()) if a_cible else "—",
        help="Part des dossiers en défaut de paiement observé",
    )
    k3.metric("Revenu médian", euros(donnees["Monthly_Income"].median()))
    k4.metric("Crédits en cours (moy.)", f"{donnees['Active_Loan'].mean():.1f}")
    proprietaires = donnees["Property_Status"].isin(
        ["Propriétaire", "Propriétaire avec crédit"]
    ).mean()
    k5.metric("Taux de propriété", pct(proprietaires))
    k6.metric("Valeurs manquantes", f"{int(donnees.isna().sum().sum()):,}".replace(",", " "))

    st.markdown("#### Structure du portefeuille")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        repartition = donnees["Gender"].value_counts().reset_index()
        repartition.columns = ["Genre", "Dossiers"]
        fig = px.pie(
            repartition, names="Genre", values="Dossiers", hole=0.5,
            color="Genre",
            color_discrete_sequence=[COULEURS["accent"], COULEURS["primaire"]],
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(showlegend=False)
        st.plotly_chart(
            mettre_en_forme(fig, "Répartition par genre", 340),
            use_container_width=True,
        )

    with c2:
        emploi = donnees["Employment_Status"].value_counts().reset_index()
        emploi.columns = ["Statut", "Dossiers"]
        fig = px.bar(
            emploi, x="Statut", y="Dossiers", color="Statut",
            color_discrete_sequence=[COULEURS["primaire"], COULEURS["neutre"],
                                     COULEURS["accent"], COULEURS["risque"]],
            text="Dossiers",
        )
        fig.update_traces(texttemplate="%{text:,}")
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(
            mettre_en_forme(fig, "Situation professionnelle", 340),
            use_container_width=True,
        )

    with c3:
        if a_cible:
            cible = donnees[CIBLE].map({1: "Défaut", 0: "Bon payeur"}).value_counts().reset_index()
            cible.columns = ["Statut", "Dossiers"]
            fig = px.pie(
                cible, names="Statut", values="Dossiers", hole=0.5,
                color="Statut",
                color_discrete_map={"Défaut": COULEURS["risque"], "Bon payeur": COULEURS["sur"]},
            )
            fig.update_traces(textinfo="percent+label")
            fig.update_layout(showlegend=False)
            st.plotly_chart(
                mettre_en_forme(fig, "État des dossiers", 340),
                use_container_width=True,
            )
        else:
            st.info("Le jeu de test ne contient pas la variable cible Default.")

    with c4:
        propriete = donnees["Property_Status"].value_counts().reset_index()
        propriete.columns = ["Statut", "Dossiers"]
        fig = px.pie(
            propriete, names="Statut", values="Dossiers", hole=0.5,
            color_discrete_sequence=[
                COULEURS["primaire"], COULEURS["accent"], COULEURS["neutre"], COULEURS["sur"]
            ],
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(showlegend=False)
        st.plotly_chart(
            mettre_en_forme(fig, "Statut de propriété", 340),
            use_container_width=True,
        )

    st.markdown("#### Corrélations et facteurs d'influence")
    colonnes_numeriques = [
        c for c in COLONNES_NUMERIQUES if c in donnees.columns
    ]
    if a_cible:
        colonnes_corr = colonnes_numeriques + [CIBLE]
    else:
        colonnes_corr = colonnes_numeriques

    c1, c2 = st.columns([1.15, 1])
    with c1:
        correlation = donnees[colonnes_corr].corr(numeric_only=True)
        fig = go.Figure(
            go.Heatmap(
                z=correlation.values,
                x=correlation.columns,
                y=correlation.index,
                colorscale="RdBu",
                zmid=0,
                colorbar=dict(title="Pearson"),
            )
        )
        st.plotly_chart(
            mettre_en_forme(fig, "Matrice de corrélation des variables", 520),
            use_container_width=True,
        )

    with c2:
        if a_cible:
            liens = (
                donnees[colonnes_numeriques + [CIBLE]]
                .corr(numeric_only=True)[CIBLE]
                .drop(labels=[CIBLE])
                .sort_values(key=lambda s: s.abs(), ascending=True)
                .tail(12)
            )
            liens.index = [LABELS_VARIABLES.get(i, i) for i in liens.index]
            couleurs = [
                COULEURS["risque"] if v > 0 else COULEURS["sur"] for v in liens.values
            ]
            fig = go.Figure(
                go.Bar(
                    x=liens.values,
                    y=liens.index,
                    orientation="h",
                    marker_color=couleurs,
                    text=[f"{v:+.2f}" for v in liens.values],
                    textposition="outside",
                )
            )
            fig.update_layout(xaxis_title="Corrélation avec le défaut")
            st.plotly_chart(
                mettre_en_forme(
                    fig, "Facteurs d'influence sur le risque de défaut", 520
                ),
                use_container_width=True,
            )
            st.caption(
                "Rouge : facteur qui augmente le risque · Vert : facteur qui réduit le risque."
            )
        else:
            st.info("Les facteurs d'influence nécessitent la variable cible Default.")

    if a_cible:
        st.markdown("#### Distribution du score Credit_Bureau")
        fig = px.box(
            donnees.assign(
                Statut=donnees[CIBLE].map({1: "Défaut de paiement", 0: "Bon payeur"})
            ),
            x="Statut",
            y="Credit_Bureau",
            color="Statut",
            points=False,
            color_discrete_map={
                "Défaut de paiement": COULEURS["risque"],
                "Bon payeur": COULEURS["sur"],
            },
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Credit_Bureau")
        st.plotly_chart(
            mettre_en_forme(fig, "Credit_Bureau selon le statut de paiement", 380),
            use_container_width=True,
        )

    with st.expander("Aperçu des données"):
        st.dataframe(donnees.head(200), hide_index=True, use_container_width=True)

    st.caption(
        "Les statistiques sont calculées sur les données nettoyées "
        "(imputation médiane, écrêtage IQR × 3, encodage et standardisation)."
    )


# --------------------------------------------------------------------------
# Journal et restauration
# --------------------------------------------------------------------------
def page_journal() -> None:
    banniere(
        "Journal des événements",
        "Traçabilité des analyses, état du Replication Set et restauration "
        "automatique des fichiers manquants ou corrompus.",
        "AUDIT & FIABILITÉ",
    )

    compteurs = []
    for site in SITES_REPLICATION:
        dossier_site = STOCKAGE_DIR / site
        total = len(list(dossier_site.rglob("*.json"))) if dossier_site.exists() else 0
        compteurs.append((site, total))
    colonnes = st.columns(len(SITES_REPLICATION) + 1)
    for colonne, (site, total) in zip(colonnes, compteurs):
        colonne.metric(f"Site {site}", total, help="Dossiers JSON enregistrés")
    colonnes[-1].metric("Lignes de journal", len(lire_journal(1000)))

    c1, c2 = st.columns([1.1, 2])
    with c1:
        if st.button("Vérifier et restaurer les données", use_container_width=True):
            rapport = verifier_et_restaurer_donnees()
            st.session_state["rapport_restauration"] = rapport
        rapport = st.session_state.get("rapport_restauration")
        if rapport:
            st.success(
                f"{rapport['fichiers_controles']} fichier(s) contrôlé(s) · "
                f"{rapport['fichiers_restaures']} restauré(s) · "
                f"{rapport['fichiers_corrompus']} corrompu(s)"
            )
            if rapport["details"]:
                st.caption(" · ".join(rapport["details"][:8]))
    with c2:
        st.caption(f"Fichier de journal : {JOURNAL_SYSTEME}")

    # Lignes reformatées pour tenir dans la largeur de la page
    lignes = []
    for ligne in lire_journal(40):
        parties = [partie.strip() for partie in ligne.split("|")]
        if len(parties) >= 3:
            message = parties[2]
            if len(message) > 62:
                message = message[:61].rstrip() + "…"
            lignes.append(f"{parties[0]} | {parties[1]:<7} | {message}")
        else:
            lignes.append(ligne[:110])
    st.code("\n".join(lignes), language="log")

    journaliser("Consultation du journal depuis l'interface", "INFO")


# --------------------------------------------------------------------------
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

    if not PARAMETRES.exists() or not MODELES_MULTIPLES.exists():
        st.error(
            "Artefacts du modèle introuvables.\n\n"
            "Exécutez dans l'ordre :\n"
            "1. `python codes/00_generation_donnees.py`\n"
            "2. `python codes/01_analyse_exploratoire.py`\n"
            "3. `python codes/02_pretraitement.py`\n"
            "4. `python codes/03_modelisation.py`"
        )
        st.stop()

    parametres, modeles = charger_artefacts()
    module = barre_laterale()

    if module == "Prédiction du défaut":
        page_prediction(parametres, modeles)
    elif module == "Tableau de Bord & Statistiques":
        page_tableau_de_bord()
    else:
        page_journal()


if __name__ == "__main__":
    main()
