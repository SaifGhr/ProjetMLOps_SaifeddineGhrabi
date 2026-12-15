"""Demander la météo actuelle et prévoir chaque heure indépendamment."""
import argparse
from datetime import datetime, timedelta
import sys
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn

from .commun import RACINE, FUSEAU, VILLES, FEATURES, construire_variables, nombres, ville_canonique

URL = "https://api.open-meteo.com/v1/forecast"


def grille_locale(debut, jours):
    """Construire les heures UTC entre deux minuits locaux, y compris changements d'heure."""
    a = pd.Timestamp(debut, tz=FUSEAU).tz_convert("UTC")
    b = pd.Timestamp(debut + timedelta(days=jours), tz=FUSEAU).tz_convert("UTC")
    return pd.date_range(a, b, freq="h", inclusive="left")


def demander_meteo(ville, debut, jours):
    """Open-Meteo en UTC, puis sélection exacte des jours locaux ; aucune interpolation."""
    latitude, longitude = VILLES[ville]
    grille = grille_locale(debut, jours)
    params = {"latitude": latitude, "longitude": longitude, "hourly": "temperature_2m",
              "models": "gfs_seamless", "temperature_unit": "celsius", "timezone": "GMT",
              "timeformat": "unixtime", "start_date": debut.isoformat(),
              "end_date": (debut + timedelta(days=jours)).isoformat()}
    try:
        reponse = requests.get(URL, params=params, timeout=30)
        reponse.raise_for_status()
        contenu = reponse.json()
    except requests.exceptions.Timeout as exc:
        raise RuntimeError("Open-Meteo ne répond pas dans les 30 secondes. Vérifiez la connexion et réessayez.") from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Impossible d'obtenir la météo Open-Meteo : {exc}. Vérifiez connexion et service.") from exc
    except ValueError as exc:
        raise RuntimeError("Réponse Open-Meteo illisible (JSON invalide).") from exc
    try:
        horaire = contenu["hourly"]
        if contenu["hourly_units"]["temperature_2m"] != "°C":
            raise ValueError("unité de température incorrecte")
        dates_raw = horaire["time"]
        temperatures = horaire["temperature_2m"]
        if not isinstance(dates_raw, list) or not isinstance(temperatures, list) or len(dates_raw) != len(temperatures):
            raise ValueError("tableaux horaires incohérents")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in dates_raw):
            raise ValueError("horodatages Unix invalides")
        dates = pd.to_datetime(dates_raw, unit="s", utc=True, errors="raise")
        if dates.has_duplicates or (dates != dates.floor("h")).any():
            raise ValueError("horodatages dupliqués ou non horaires")
        nombres(temperatures, "météo Open-Meteo", manquants=True, meteo=True)
        valeurs = pd.Series(temperatures, index=dates).reindex(grille)
        temperature = nombres(valeurs, "météo demandée", meteo=True)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"Météo Open-Meteo incomplète ou invalide : {exc}. Aucune heure n'a été inventée.") from exc
    return grille, temperature


def prevoir(ville, jours, maintenant=None):
    """Retourner un dictionnaire JSON-sérialisable sans affichage.

    Contrat : heures contient un instant UTC et un instant local ISO 8601 avec
    décalage, température_c, prediction_mw et alerte ; resume_par_jour contient
    la pointe et le seuil pour chaque date civile. Une météo incomplète échoue.
    """
    ville = ville_canonique(ville)
    if not isinstance(jours, int) or isinstance(jours, bool) or jours not in (1, 7):
        raise ValueError("jours doit valoir 1 ou 7.")
    chemin = RACINE / "artefacts" / "modele.joblib"
    if not chemin.is_file():
        raise RuntimeError("Modèle absent : lancez d'abord python -m src.entrainement.")
    # Joblib exécute du code à la lecture : n'utiliser qu'un artefact de confiance.
    try:
        paquet = joblib.load(chemin)
    except Exception as exc:
        raise RuntimeError(f"Impossible de lire le modèle de confiance {chemin} : {exc}") from exc
    if not isinstance(paquet, dict) or set(("modele", "nom", "features", "cities", "thresholds_mw", "description")) - set(paquet):
        raise RuntimeError("Le fichier modèle ne respecte pas le contrat attendu.")
    if paquet["features"] != FEATURES or paquet["cities"] != list(VILLES):
        raise RuntimeError("Le fichier modèle et le code n'ont pas les mêmes variables ou villes.")
    if paquet.get("scikit_learn_version") != sklearn.__version__:
        raise RuntimeError("Version scikit-learn incompatible avec le modèle : installez requirements.txt.")
    try:
        seuil = float(paquet["thresholds_mw"][ville])
        if not np.isfinite(seuil) or seuil <= 0:
            raise ValueError("seuil invalide")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Seuil hivernal invalide pour {ville}.") from exc
    maintenant = maintenant or datetime.now(ZoneInfo(FUSEAU))
    if not isinstance(maintenant, datetime) or maintenant.tzinfo is None or maintenant.utcoffset() is None:
        raise ValueError("maintenant doit être un datetime muni d'un fuseau.")
    demain = maintenant.astimezone(ZoneInfo(FUSEAU)).date() + timedelta(days=1)
    heures, temperatures = demander_meteo(ville, demain, jours)
    X = construire_variables([ville] * len(heures), heures, temperatures)
    try:
        valeurs = paquet["modele"].predict(X)
        nombres(valeurs, "prévisions", positif=True)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"Prévisions invalides : {exc}") from exc

    locales = heures.tz_convert(FUSEAU)
    donnees = []
    for utc, local, temp, valeur in zip(heures, locales, temperatures, valeurs):
        donnees.append({"timestamp_utc": utc.isoformat(), "timestamp_local": local.isoformat(),
                        "temperature_c": float(temp), "prediction_mw": float(valeur),
                        "alerte": bool(valeur >= seuil)})
    resume = []
    for jour in range(jours):
        date_locale = (demain + timedelta(days=jour)).isoformat()
        lignes = [ligne for ligne in donnees if ligne["timestamp_local"][:10] == date_locale]
        if not lignes:
            raise RuntimeError(f"Aucune heure pour la date locale {date_locale}.")
        pointe = max(lignes, key=lambda ligne: ligne["prediction_mw"])
        resume.append({"date_locale": date_locale, "nb_heures": len(lignes),
                       "pointe_mw": pointe["prediction_mw"],
                       "timestamp_pointe_utc": pointe["timestamp_utc"],
                       "timestamp_pointe_local": pointe["timestamp_local"],
                       "seuil_mw": seuil, "alerte": pointe["alerte"]})
    mois_appris = paquet.get("months_train_by_city", {}).get(ville, [])
    inconnus = sorted(set(map(int, locales.month)) - set(mois_appris))
    return {"ville": ville, "fuseau": FUSEAU, "modele": paquet["nom"],
            "avertissement": "Demande synthétique, non mesurée ; prévisions expérimentales sans garantie, impropres aux décisions opérationnelles.",
            "origine_meteo": {"fournisseur": "Open-Meteo", "url": "https://open-meteo.com/",
                              "modele": "GFS NOAA/NCEP", "licence": "CC BY 4.0"},
            "debut_local": demain.isoformat(),
            "fin_local": (demain + timedelta(days=jours-1)).isoformat(),
            "mois_non_representes": inconnus,
            "seuil_mw": seuil, "heures": donnees, "resume_par_jour": resume}


def afficher(resultat):
    """Afficher le tableau complet et les pointes de l'objet renvoyé par prevoir."""
    print("ATTENTION : " + resultat["avertissement"])
    print(f"Ville : {resultat['ville']} | Modèle : {resultat['modele']} | Fuseau : {resultat['fuseau']}")
    print(f"Période : {resultat['debut_local']} à {resultat['fin_local']} inclus ; {len(resultat['heures'])} heures.")
    if resultat["mois_non_representes"]:
        print(f"ATTENTION : mois {resultat['mois_non_representes']} non représentés pour cette ville à l'entraînement ; fiabilité particulièrement incertaine.")
    print("Météo : Open-Meteo (https://open-meteo.com/), GFS NOAA/NCEP, °C ; licence CC BY 4.0.")
    print("Heure locale (début, offset UTC)        Temp. °C    Demande synth. MW")
    for ligne in resultat["heures"]:
        instant = datetime.fromisoformat(ligne["timestamp_local"]).strftime("%Y-%m-%d %H:%M %z")
        print(f"{instant:35s} {ligne['temperature_c']:9.1f} {ligne['prediction_mw']:19.2f}")
    print(f"Seuil expérimental : {resultat['seuil_mw']:.2f} MW (95e percentile des heures hivernales de l'entraînement).")
    for jour in resultat["resume_par_jour"]:
        instant = datetime.fromisoformat(jour["timestamp_pointe_local"]).strftime("%Y-%m-%d %H:%M %z")
        alerte = "ALERTE EXPÉRIMENTALE" if jour["alerte"] else "aucune alerte expérimentale"
        print(f"{jour['date_locale']} : pointe {jour['pointe_mw']:.2f} MW à {instant} ; {alerte}.")
    print("Ne pas utiliser pour la conduite du réseau ou une décision opérationnelle.")


def main():
    parser = argparse.ArgumentParser(description="Prévision horaire synthétique pour demain ou les sept jours à partir de demain.")
    parser.add_argument("--ville", required=True, help="Québec, Montréal, Laval, Gatineau ou Lévis ; accents facultatifs.")
    parser.add_argument("--jours", required=True, type=int, choices=[1, 7], help="1 ou 7 jours civils locaux, à partir de demain.")
    args = parser.parse_args()
    try:
        afficher(prevoir(args.ville, args.jours))
    except (RuntimeError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
