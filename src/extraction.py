from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from .commun import FUSEAU, RACINE, VILLES

BASE_HQ = "https://donnees.hydroquebec.com/api/explore/v2.1/catalog/datasets/"
PROVINCE = BASE_HQ + "historique-demande-electricite-quebec/exports/csv"
MENSUEL = BASE_HQ + "historique-consommation-secteur-activite-mun-mois/records"
METEO = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLE = "temperature_2m_previous_day1"
SECTEURS = {"AGRICOLE", "COMMERCIAL", "INDUSTRIEL", "INSTITUTIONNEL", "RÉSIDENTIEL"}
TIMEOUT = (5, 30)
PAGE = 100
UTC = timezone.utc


def maintenant():
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def mois(texte):
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", texte or ""):
        raise ValueError("Un mois doit être au format AAAA-MM.")
    annee, nombre = map(int, texte.split("-"))
    if not 1902 <= annee <= 9998:
        raise ValueError("Année hors plage acceptée : 1902 à 9998.")
    return date(annee, nombre, 1)


def ajouter_mois(valeur, nombre):
    indice = valeur.year * 12 + valeur.month - 1 + nombre
    return date(indice // 12, indice % 12 + 1, 1)


def bornes(debut, fin):
    """Mois locaux inclus ; intervalle horaire UTC [début, fin)."""
    premier, dernier = mois(debut), mois(fin)
    if premier > dernier:
        raise ValueError("Le premier mois doit précéder ou égaler le dernier.")
    zone = ZoneInfo(FUSEAU)
    def utc(jour):
        return datetime(jour.year, jour.month, 1, tzinfo=zone).astimezone(UTC)
    return premier, dernier, utc(premier), utc(ajouter_mois(dernier, 1))


def destination(nom):
    """Réserver un enfant direct et nouveau de data, jamais un chemin libre."""
    if not isinstance(nom, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", nom):
        raise ValueError("--dossier doit être un nom simple : lettres, chiffres, tirets ou soulignés.")
    racine = Path(RACINE).resolve(strict=True)
    data = racine / "data"
    if data.is_symlink() or not data.is_dir() or data.resolve() != racine / "data":
        raise ValueError("Le dossier data doit être un dossier réel dans le projet.")
    chemin = data / nom
    # mkdir est exclusif : un dossier, fichier ou lien existant n'est jamais réutilisé.
    chemin.mkdir(exist_ok=False)
    return chemin


class Client:
    """Requêtes publiques bornées ; traces sans données d'authentification."""
    def __init__(self, session, attente=time.sleep):
        self.session = session
        self.attente = attente
        self.traces = []

    def obtenir(self, url, params):
        # URL reconstruite uniquement à partir des constantes et paramètres publics.
        url_trace = requests.Request("GET", url, params=params).prepare().url
        for essai in range(4):
            try:
                reponse = self.session.get(url, params=params, timeout=TIMEOUT, allow_redirects=False)
                statut = reponse.status_code
                if statut in (429, 500, 502, 503, 504) and essai < 3:
                    delai = 2 ** essai
                    retry_after = reponse.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delai = min(30, max(delai, int(retry_after)))
                    self.attente(delai)
                    continue
                reponse.raise_for_status()
                if not 200 <= statut < 300:
                    raise ValueError(f"Redirection ou statut HTTP inattendu : {statut}.")
                contenu = reponse.content
                # En relecture, l'horodatage de capture ne doit pas devenir
                # celui de la relance ; une réponse ordinaire n'a pas cet attribut.
                recupere = getattr(reponse, "_recupere_utc_archive", None) or maintenant()
                self.traces.append({"url": url_trace, "recupere_utc": recupere,
                                    "sha256_reponse": hashlib.sha256(contenu).hexdigest(),
                                    "octets": len(contenu), "statut_http": statut})
                return contenu
            except (requests.Timeout, requests.ConnectionError):
                if essai == 3:
                    raise
                self.attente(2 ** essai)
        raise RuntimeError("Nombre de tentatives épuisé.")


def nombre(valeur, etiquette, *, minimum=None, maximum=None):
    if valeur is None or valeur == "":
        return None
    if isinstance(valeur, bool):
        raise ValueError(f"{etiquette} : booléen invalide.")
    try:
        resultat = float(valeur)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{etiquette} : valeur non numérique.") from exc
    if not math.isfinite(resultat) or (minimum is not None and resultat < minimum) or (maximum is not None and resultat > maximum):
        raise ValueError(f"{etiquette} : valeur hors plage.")
    return resultat


def instant(valeur, *, utc_implicite=False):
    if not isinstance(valeur, str):
        raise ValueError("Horodatage source invalide.")
    try:
        resultat = datetime.fromisoformat(valeur.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Horodatage source invalide.") from exc
    if resultat.tzinfo is None:
        if not utc_implicite:
            raise ValueError("Horodatage source sans fuseau.")
        resultat = resultat.replace(tzinfo=UTC)
    resultat = resultat.astimezone(UTC)
    if resultat.minute or resultat.second or resultat.microsecond:
        raise ValueError("Horodatage source non aligné sur l'heure.")
    return resultat


def format_utc(valeur):
    return valeur.isoformat(timespec="seconds").replace("+00:00", "Z")


def extraire_province(client, debut, fin):
    """Fin d'heure provinciale, avec les 719 heures antérieures nécessaires."""
    debut = debut - timedelta(hours=719)
    params = {"select": "date,moyenne_mw", "delimiter": ";", "order_by": "date",
              "timezone": "UTC", "where": f"date >= date'{debut.date()}' AND date < date'{(fin.date() + timedelta(days=1))}'"}
    contenu = client.obtenir(PROVINCE, params)
    try:
        lecteur = csv.DictReader(io.StringIO(contenu.decode("utf-8-sig")), delimiter=";")
        if not {"date", "moyenne_mw"}.issubset(lecteur.fieldnames or []):
            raise ValueError("Colonnes provinciales absentes.")
        valeurs, doublons = {}, 0
        for ligne in lecteur:
            stamp = instant(ligne["date"])
            if not debut <= stamp < fin:
                continue
            val = nombre(ligne["moyenne_mw"], "Demande provinciale", minimum=0)
            if val == 0:
                raise ValueError("La synthèse exige une demande provinciale strictement positive.")
            if stamp in valeurs:
                doublons += 1
            valeurs[stamp] = val  # Dernière occurrence dans l'ordre de l'export.
    except UnicodeDecodeError as exc:
        raise ValueError("Export provincial non UTF-8.") from exc
    lignes = [(format_utc(stamp), valeur) for stamp, valeur in sorted(valeurs.items())]
    attendu = int((fin - debut).total_seconds() // 3600)
    return lignes, {"heures_absentes": attendu - len(lignes), "valeurs_vides": sum(v is None for v in valeurs.values()), "doublons_supprimes": doublons}


def json_source(contenu, nom):
    try:
        payload = json.loads(contenu)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Réponse {nom} : JSON invalide.") from exc
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError(f"Réponse {nom} invalide ou signalant une erreur.")
    return payload


def extraire_mensuel(client, premier, dernier):
    debut, fin = ajouter_mois(premier, -24), ajouter_mois(dernier, -24)
    groupes = {}
    for ville in VILLES:
        for annee in range(debut.year, fin.year + 1):
            bas, haut = max(debut, date(annee, 1, 1)), min(fin, date(annee, 12, 1))
            params = {"select": "nom_municipalite,annee_mois,secteur,total_kwh",
                      "where": f'nom_municipalite = "{ville}" AND annee_mois >= date\'{bas}\' AND annee_mois <= date\'{haut}\'',
                      "order_by": "annee_mois,secteur,nom_municipalite", "limit": PAGE, "offset": 0}
            total = None
            while True:
                payload = json_source(client.obtenir(MENSUEL, params.copy()), "Hydro-Québec")
                compte, page = payload.get("total_count"), payload.get("results")
                if isinstance(compte, bool) or not isinstance(compte, int) or compte < 0 or not isinstance(page, list) or len(page) > PAGE:
                    raise ValueError("Pagination municipale invalide.")
                if total is None:
                    total = compte
                    if total >= 9900:
                        raise ValueError("Partition municipale trop grande pour la pagination ; réduire la requête.")
                if compte != total or params["offset"] + len(page) > total or (not page and params["offset"] < total):
                    raise ValueError("Pagination municipale incomplète ou total modifié.")
                for ligne in page:
                    if not isinstance(ligne, dict) or ligne.get("nom_municipalite") != ville:
                        raise ValueError("Municipalité inattendue dans la réponse.")
                    try:
                        jour = date.fromisoformat(ligne["annee_mois"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError("Mois municipal invalide.") from exc
                    secteur = ligne.get("secteur")
                    if jour.day != 1 or not bas <= jour <= haut or secteur not in SECTEURS or "total_kwh" not in ligne:
                        raise ValueError("Mois, secteur ou total municipal inattendu.")
                    secteur_valeurs = groupes.setdefault((ville, jour.isoformat()[:7]), {})
                    if secteur in secteur_valeurs:
                        raise ValueError("Secteur municipal dupliqué.")
                    secteur_valeurs[secteur] = nombre(ligne["total_kwh"], "Total sectoriel", minimum=0)
                params["offset"] += len(page)
                if params["offset"] == total:
                    break
    lignes = []
    for (ville, periode), secteurs in sorted(groupes.items()):
        nombres = [val for val in secteurs.values() if val is not None]
        total = math.fsum(nombres) if nombres else None
        if total == 0:
            raise ValueError("La synthèse exige un total mensuel strictement positif ; total nul reçu.")
        lignes.append((ville, periode, total, len(nombres)))
    nombre_mois = (fin.year - debut.year) * 12 + fin.month - debut.month + 1
    return lignes, {"ville_mois_absents": len(VILLES) * nombre_mois - len(lignes),
                    "totaux_vides": sum(row[2] is None for row in lignes),
                    "totaux_partiels": sum(0 < row[3] < 5 for row in lignes)}


def extraire_meteo(client, debut, fin):
    lignes = []
    premier, dernier = debut.date(), (fin - timedelta(hours=1)).date()
    for ville, (latitude, longitude) in VILLES.items():
        jour = premier
        while jour <= dernier:
            dernier_morceau = min(dernier, date(jour.year, 12, 31))
            params = {"latitude": latitude, "longitude": longitude, "hourly": VARIABLE,
                      "models": "gfs_seamless", "timezone": "GMT", "temperature_unit": "celsius",
                      "timeformat": "iso8601", "start_date": jour.isoformat(), "end_date": dernier_morceau.isoformat()}
            payload = json_source(client.obtenir(METEO, params), "Open-Meteo")
            unites, horaires = payload.get("hourly_units"), payload.get("hourly")
            offset = payload.get("utc_offset_seconds")
            if isinstance(offset, bool) or offset != 0 or not isinstance(unites, dict) or unites.get(VARIABLE) != "°C" or not isinstance(horaires, dict):
                raise ValueError("Fuseau, unité ou bloc horaire Open-Meteo invalide.")
            heures, valeurs = horaires.get("time"), horaires.get(VARIABLE)
            n = ((dernier_morceau - jour).days + 1) * 24
            if not isinstance(heures, list) or not isinstance(valeurs, list) or len(heures) != n or len(valeurs) != n:
                raise ValueError("Fenêtre horaire Open-Meteo incomplète.")
            base = datetime(jour.year, jour.month, jour.day, tzinfo=UTC)
            for indice, (heure, valeur) in enumerate(zip(heures, valeurs)):
                if not isinstance(heure, str) or "T" not in heure:
                    raise ValueError("Heure Open-Meteo invalide.")
                stamp = instant(heure, utc_implicite=True)
                if stamp != base + timedelta(hours=indice):
                    raise ValueError("Heures Open-Meteo manquantes, inattendues ou dupliquées.")
                val = nombre(valeur, "Température", minimum=-70, maximum=60)
                if debut <= stamp < fin:
                    lignes.append((format_utc(stamp), val, ville))
            jour = dernier_morceau + timedelta(days=1)
    return lignes, {"valeurs_vides": sum(row[1] is None for row in lignes)}


def ecrire_csv(chemin, colonnes, lignes):
    with chemin.open("x", encoding="utf-8", newline="") as fichier:
        writer = csv.writer(fichier, lineterminator="\n")
        writer.writerow(colonnes)
        writer.writerows(lignes)
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def extraire(nom, debut, fin, *, session=None):
    premier, dernier, debut_utc, fin_utc = bornes(debut, fin)
    chemin = destination(nom)
    session_propre = session is None
    session = requests.Session() if session_propre else session
    if session_propre:
        # Désactive notamment l'authentification implicite issue de netrc,
        # sans désactiver les paramètres réseau de l'environnement.
        session.auth = lambda requete: requete
    client = Client(session)
    try:
        province, bilan_p = extraire_province(client, debut_utc, fin_utc)
        mensuel, bilan_m = extraire_mensuel(client, premier, dernier)
        meteo, bilan_w = extraire_meteo(client, debut_utc, fin_utc)
        if not province or not mensuel or not meteo:
            raise ValueError("Une source ne contient aucune ligne dans la plage demandée.")
        fichiers = {}
        for nom_fichier, colonnes, lignes, bilan in (
            ("province_horaire.csv", ("timestamp_utc", "demand_mw"), province, bilan_p),
            ("totaux_mensuels_sources.csv", ("city", "month", "consumption_kwh", "sectors_present"), mensuel, bilan_m),
            ("temperatures_prevues_sources.csv", ("timestamp_utc", "temperature_forecast_c", "city"), meteo, bilan_w),
        ):
            fichiers[nom_fichier] = {"sha256": ecrire_csv(chemin / nom_fichier, colonnes, lignes), "lignes": len(lignes), **bilan}
        provenance = {"termine_utc": maintenant(), "mois_locaux_inclus": [debut, fin],
                      "fuseau_local": FUSEAU, "debut_utc_inclus": format_utc(debut_utc),
                      "fin_utc_exclue": format_utc(fin_utc),
                      "province_debut_utc_inclus": format_utc(debut_utc - timedelta(hours=719)),
                      "mois_reference": [ajouter_mois(premier, -24).isoformat()[:7], ajouter_mois(dernier, -24).isoformat()[:7]],
                      "modele_meteo": "gfs_seamless", "variable_meteo": VARIABLE,
                      "coordonnees": VILLES, "fichiers": fichiers, "requetes_reussies": client.traces,
                      "traitements": ["Province : dernière occurrence en cas de doublon dans l'ordre de l'export, qui peut varier.",
                                      "Mensuel : somme des secteurs numériques disponibles ; aucune imputation.",
                                      "Météo : valeurs nulles conservées ; validité horaire UTC."],
                      "limites": "Données révisables ; disponibilité passée et heure de publication non établies. La cible éventuelle est synthétique, non mesurée."}
        with (chemin / "provenance.json").open("x", encoding="utf-8") as fichier:
            json.dump(provenance, fichier, ensure_ascii=False, indent=2, allow_nan=False)
            fichier.write("\n")
        return chemin, provenance
    finally:
        if session_propre:
            session.close()


def main():
    parser = argparse.ArgumentParser(description="Télécharger trois sources dans un nouveau dossier direct de data.")
    parser.add_argument("--dossier", required=True, help="Nom simple et inédit sous data.")
    parser.add_argument("--debut", required=True, help="Premier mois local inclus, AAAA-MM.")
    parser.add_argument("--fin", required=True, help="Dernier mois local inclus, AAAA-MM.")
    args = parser.parse_args()
    try:
        chemin, provenance = extraire(args.dossier, args.debut, args.fin)
        print(f"Extraction terminée : {chemin}")
        for nom, info in provenance["fichiers"].items():
            print(f"  {nom} : {info['lignes']} lignes ; SHA-256 {info['sha256']}")
        print("Vérifiez les absences et la provenance avant toute synthèse.")
    except (OSError, ValueError, requests.RequestException) as exc:
        print(f"Extraction interrompue : {exc}", file=sys.stderr)
        print("Un dossier réservé peut rester vide ou incomplet ; choisissez un autre nom après vérification.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
