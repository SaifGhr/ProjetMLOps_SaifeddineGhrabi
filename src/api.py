"""Service REST expérimental : modèle de confiance chargé au démarrage uniquement."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import psutil
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, StrictInt, field_validator
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from . import prevision
from .commun import FEATURES, FUSEAU, RACINE, VILLES, nombres, ville_canonique


REQUETES = Counter("municipal_requetes", "Requêtes HTTP traitées", ["methode", "route", "statut"])
ERREURS = Counter("municipal_erreurs", "Réponses HTTP en erreur", ["route", "classe"])
LATENCE = Histogram("municipal_latence_secondes", "Durée des requêtes", ["route"])
TEMPERATURE = Histogram("municipal_temperature_celsius", "Températures reçues lors des prévisions", ["ville"],
                        buckets=(-70, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60))
SORTIE = Histogram("municipal_prevision_mw", "Demandes horaires synthétiques prévues", ["ville"],
                   buckets=(0, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400))
CPU = Gauge("municipal_processus_cpu_pourcent", "CPU du processus depuis la mesure précédente")
MEMOIRE = Gauge("municipal_processus_memoire_octets", "Mémoire résidente du processus")
MODELE_INFO = Gauge("municipal_modele_info", "Version du service et du modèle chargé", ["service", "version", "nom"])
PROCESSUS = psutil.Process()
PROCESSUS.cpu_percent(interval=None)

ETAT = {"paquet": None, "version": None, "sha256": None}
ROUTES = {"/health", "/modele", "/prevoir", "/metrics", "/docs", "/redoc", "/openapi.json"}
VERSION_SERVICE = os.getenv("VERSION_SERVICE", "1.0.0")[:64]


class FormatServeurSansSecrets(logging.Formatter):
    """Les messages techniques du serveur ne contiennent ni URL ni exception brute."""

    def format(self, record):
        return json.dumps({"horodatage_utc": datetime.now(ZoneInfo("UTC")).isoformat(),
                           "evenement": "serveur", "niveau": record.levelname}, ensure_ascii=False)


for nom_logger in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    for gestionnaire in logging.getLogger(nom_logger).handlers:
        gestionnaire.setFormatter(FormatServeurSansSecrets())


def journal(evenement: str, **champs) -> None:
    """Jamais de corps, URL complète, paramètres, identifiant, secret ou exception brute."""
    print(json.dumps({"horodatage_utc": datetime.now(ZoneInfo("UTC")).isoformat(),
                      "evenement": evenement, **champs}, ensure_ascii=False), flush=True)


def charger_modele():
    """Courante ou emplacement de version prédéfini, jamais un chemin arbitraire.

    Joblib peut exécuter du code : ne déposer que des artefacts dont la provenance est fiable.
    """
    version = os.getenv("VERSION_MODELE", "courante")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version):
        raise ValueError("Version du modèle invalide.")
    racine = (Path(RACINE) / "artefacts").resolve()
    chemin = racine / "modele.joblib" if version == "courante" else racine / "versions" / version / "modele.joblib"
    chemin = chemin.resolve()
    if not chemin.is_relative_to(racine) or not chemin.is_file():
        raise ValueError("Artefact de confiance introuvable.")
    octets = chemin.read_bytes()
    empreinte = hashlib.sha256(octets).hexdigest()
    paquet = joblib.load(io.BytesIO(octets))
    requis = {"modele", "nom", "features", "cities", "thresholds_mw", "description"}
    if not isinstance(paquet, dict) or not requis.issubset(paquet):
        raise ValueError("Contrat du modèle invalide.")
    if paquet["features"] != FEATURES or paquet["cities"] != list(VILLES):
        raise ValueError("Variables ou villes incompatibles.")
    if paquet.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("Version scikit-learn incompatible.")
    if not callable(getattr(paquet["modele"], "predict", None)):
        raise ValueError("Prédicteur invalide.")
    if not isinstance(paquet["nom"], str) or not paquet["nom"] or len(paquet["nom"]) > 100:
        raise ValueError("Nom du modèle invalide.")
    if not isinstance(paquet["description"], str):
        raise ValueError("Description du modèle invalide.")
    for ville in VILLES:
        seuil = float(paquet["thresholds_mw"][ville])
        if not np.isfinite(seuil) or seuil <= 0:
            raise ValueError("Seuil du modèle invalide.")
    return paquet, version, empreinte


@asynccontextmanager
async def duree_vie(_app: FastAPI):
    ETAT.update(paquet=None, version=None, sha256=None)
    MODELE_INFO.clear()
    try:
        paquet, version, empreinte = charger_modele()
        ETAT.update(paquet=paquet, version=version, sha256=empreinte)
        MODELE_INFO.labels(VERSION_SERVICE, version, paquet["nom"]).set(1)
        journal("modele_charge", version=version)
    except Exception:
        # Ne jamais journaliser le chemin ni le contenu d'une exception non fiable.
        journal("modele_indisponible")
    try:
        yield
    finally:
        ETAT.update(paquet=None, version=None, sha256=None)


app = FastAPI(title="Prévisions municipales expérimentales", version=VERSION_SERVICE, lifespan=duree_vie)


@app.middleware("http")
async def mesurer(request: Request, call_next):
    route = request.url.path if request.url.path in ROUTES else "autre"
    debut = time.perf_counter()
    statut = 500
    try:
        reponse = await call_next(request)
        statut = reponse.status_code
        return reponse
    except Exception:
        journal("erreur_interne", route=route)
        return JSONResponse({"detail": "Erreur interne du service."}, status_code=500)
    finally:
        duree = time.perf_counter() - debut
        REQUETES.labels(request.method if request.method in {"GET", "POST", "HEAD"} else "AUTRE", route, str(statut)).inc()
        LATENCE.labels(route).observe(duree)
        if statut >= 400:
            ERREURS.labels(route, f"{statut // 100}xx").inc()
        journal("requete", route=route, statut=statut, duree_ms=round(duree * 1000, 2))


class Demande(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ville: str
    jours: StrictInt

    @field_validator("ville")
    @classmethod
    def verifier_ville(cls, valeur):
        return ville_canonique(valeur)

    @field_validator("jours")
    @classmethod
    def verifier_jours(cls, valeur):
        if valeur not in (1, 7):
            raise ValueError("La durée doit être 1 ou 7 jours.")
        return valeur


def paquet_actif():
    if ETAT["paquet"] is None:
        raise HTTPException(status_code=503, detail="Modèle indisponible. Vérifiez l'artefact de confiance et redémarrez le service.")
    return ETAT["paquet"]


@app.get("/health")
def health():
    if ETAT["paquet"] is None:
        return JSONResponse({"etat": "indisponible", "modele": "non chargé"}, status_code=503)
    return {"etat": "pret", "modele": "chargé", "version_modele": ETAT["version"]}


@app.get("/modele")
def modele():
    paquet = paquet_actif()
    return {"nom": paquet["nom"], "version": ETAT["version"], "sha256_modele": ETAT["sha256"],
            "version_service": VERSION_SERVICE,
            "variables": paquet["features"], "villes": paquet["cities"],
            "seuils_mw": paquet["thresholds_mw"], "description": paquet["description"],
            "scikit_learn": sklearn.__version__,
            "avertissement": "Cible synthétique non mesurée, prévision expérimentale sans garantie ; ne pas utiliser pour une décision opérationnelle."}


@app.post("/prevoir")
def prevoir(demande: Demande):
    paquet = paquet_actif()
    demain = datetime.now(ZoneInfo(FUSEAU)).date() + timedelta(days=1)
    try:
        heures, temperatures = prevision.demander_meteo(demande.ville, demain, demande.jours)
    except (RuntimeError, ValueError):
        raise HTTPException(status_code=502, detail="Météo indisponible ou invalide ; aucune heure n'a été inventée.") from None
    try:
        matrice = prevision.construire_variables([demande.ville] * len(heures), heures, temperatures)
        valeurs = nombres(paquet["modele"].predict(matrice), "prévisions", positif=True)
        if len(valeurs) != len(heures) or not len(valeurs):
            raise ValueError("Nombre de prévisions invalide.")
        seuil = float(paquet["thresholds_mw"][demande.ville])
    except Exception:
        journal("prevision_invalide")
        raise HTTPException(status_code=500, detail="Impossible de calculer une prévision valide.") from None
    for temperature, valeur in zip(temperatures, valeurs):
        TEMPERATURE.labels(demande.ville).observe(float(temperature))
        SORTIE.labels(demande.ville).observe(float(valeur))
    pointe = int(np.argmax(valeurs))
    lignes = [{"heure_utc": heure.isoformat(), "heure_locale": heure.tz_convert(FUSEAU).isoformat(),
               "temperature_c": float(temperature), "demande_synthetique_mw": float(valeur)}
              for heure, temperature, valeur in zip(heures, temperatures, valeurs)]
    return {"ville": demande.ville, "jours": demande.jours, "debut_local": demain.isoformat(),
            "fuseau": FUSEAU, "version_modele": ETAT["version"], "nombre_heures": len(lignes),
            "heures": lignes, "pointe_mw": float(valeurs[pointe]),
            "heure_pointe_locale": lignes[pointe]["heure_locale"], "seuil_mw": seuil,
            "alerte_experimentale": bool(valeurs[pointe] >= seuil),
            "meteo": "Open-Meteo, GFS NOAA/NCEP ; température en °C, licence CC BY 4.0",
            "avertissement": "Cible synthétique non mesurée ; prévision expérimentale sans garantie, impropre aux décisions opérationnelles."}


@app.get("/metrics", include_in_schema=False)
def metrics():
    CPU.set(PROCESSUS.cpu_percent(interval=None))
    MEMOIRE.set(PROCESSUS.memory_info().rss)
    return Response(content=generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})
