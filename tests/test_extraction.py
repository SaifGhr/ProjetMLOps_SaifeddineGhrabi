"""Tests sans réseau pour l'extraction et son contrat avec la synthèse."""
import csv
import hashlib
import io
import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
import requests

from src import extraction, synthese


class Reponse:
    def __init__(self, contenu=b"{}", statut=200, headers=None):
        self.content = contenu
        self.status_code = statut
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class SessionFictive:
    def __init__(self):
        self.appels = []

    def get(self, url, *, params, timeout, allow_redirects):
        self.appels.append((url, params.copy(), timeout, allow_redirects))
        assert timeout == extraction.TIMEOUT and not allow_redirects
        if url == extraction.PROVINCE:
            debut = datetime(2022, 12, 1, tzinfo=timezone.utc)
            fin = datetime(2023, 2, 2, tzinfo=timezone.utc)
            lignes = ["date;moyenne_mw"]
            while debut < fin:
                lignes.append(f"{debut.isoformat()};20000")
                debut += timedelta(hours=1)
            # Le dernier doublon gagne, comme dans l'export historique normalisé.
            lignes.append("2023-01-10T00:00:00+00:00;21000")
            return Reponse(("\n".join(lignes) + "\n").encode())
        if url == extraction.MENSUEL:
            ville = next(v for v in extraction.VILLES if f'"{v}"' in params["where"])
            secteurs = sorted(extraction.SECTEURS)
            lignes = [{"nom_municipalite": ville, "annee_mois": "2021-01-01", "secteur": s,
                       "total_kwh": 1000000 if i < 4 else None} for i, s in enumerate(secteurs)]
            debut = params["offset"]
            return Reponse(json.dumps({"total_count": len(lignes), "results": lignes[debut:debut + params["limit"]]}).encode())
        assert url == extraction.METEO
        debut = date.fromisoformat(params["start_date"])
        fin = date.fromisoformat(params["end_date"])
        heures = [datetime(debut.year, debut.month, debut.day) + timedelta(hours=i)
                  for i in range(((fin - debut).days + 1) * 24)]
        payload = {"utc_offset_seconds": 0, "hourly_units": {extraction.VARIABLE: "°C"},
                   "hourly": {"time": [h.isoformat(timespec="minutes") for h in heures],
                              extraction.VARIABLE: [1.5] * len(heures)}}
        return Reponse(json.dumps(payload).encode())


def projet(tmp_path):
    (tmp_path / "data").mkdir()
    return tmp_path


def test_extraction_complete_et_synthese(tmp_path, monkeypatch):
    racine = projet(tmp_path)
    session = SessionFictive()
    monkeypatch.setattr(extraction, "RACINE", racine)
    monkeypatch.setattr(extraction, "PAGE", 2)
    chemin, provenance = extraction.extraire("nouvelle_capture", "2023-01", "2023-01", session=session)
    assert chemin == racine / "data" / "nouvelle_capture"
    assert len(list(chemin.iterdir())) == 4
    assert provenance["fichiers"]["province_horaire.csv"]["doublons_supprimes"] == 1
    assert provenance["fichiers"]["totaux_mensuels_sources.csv"]["totaux_partiels"] == 5
    for nom, infos in provenance["fichiers"].items():
        assert hashlib.sha256((chemin / nom).read_bytes()).hexdigest() == infos["sha256"]
    assert len([a for a in session.appels if a[0] == extraction.MENSUEL]) == 15
    assert all(t["url"].startswith("https://") and t["recupere_utc"].endswith("Z") for t in provenance["requetes_reussies"])
    p = pd.read_csv(chemin / "province_horaire.csv")
    m = pd.read_csv(chemin / "totaux_mensuels_sources.csv")
    w = pd.read_csv(chemin / "temperatures_prevues_sources.csv")
    assert p.iloc[0]["timestamp_utc"] == "2022-12-02T06:00:00Z"
    assert list(w.columns) == ["timestamp_utc", "temperature_forecast_c", "city"]
    resultat, exclus = synthese.reconstituer(p, m, w)
    assert len(resultat) == 31 * 24 * 5
    assert not any(x["month"] == "2023-01" for x in exclus)


def test_chemins_proteges(tmp_path, monkeypatch):
    racine = projet(tmp_path)
    monkeypatch.setattr(extraction, "RACINE", racine)
    for mauvais in ("", ".", "..", "../ailleurs", "/ailleurs", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            extraction.destination(mauvais)
    existant = racine / "data" / "deja"
    existant.mkdir()
    (existant / "preuve").write_text("intact", encoding="utf-8")
    with pytest.raises(FileExistsError):
        extraction.destination("deja")
    assert (existant / "preuve").read_text() == "intact"
    (racine / "data" / "lien").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(FileExistsError):
        extraction.destination("lien")


def test_dossier_data_lien_refuse(tmp_path, monkeypatch):
    cible = tmp_path / "cible"
    cible.mkdir()
    (tmp_path / "data").symlink_to(cible, target_is_directory=True)
    monkeypatch.setattr(extraction, "RACINE", tmp_path)
    with pytest.raises(ValueError):
        extraction.destination("sortie")
    assert not list(cible.iterdir())


def test_dates_et_changement_heure():
    premier, dernier, debut, fin = extraction.bornes("2024-03", "2024-03")
    assert str(premier) == str(dernier) == "2024-03-01"
    assert extraction.format_utc(debut) == "2024-03-01T05:00:00Z"
    assert extraction.format_utc(fin) == "2024-04-01T04:00:00Z"
    assert (fin - debut).total_seconds() == (31 * 24 - 1) * 3600
    with pytest.raises(ValueError):
        extraction.bornes("2025-02", "2025-01")
    for invalide in ("2024-13", "2024-1", "2024-01-01"):
        with pytest.raises(ValueError):
            extraction.mois(invalide)


def test_reessais_et_erreur_http():
    class Session:
        def __init__(self):
            self.reponses = [requests.Timeout("délai"), Reponse(statut=429, headers={"Retry-After": "7"}), Reponse(b"ok")]
        def get(self, *args, **kwargs):
            valeur = self.reponses.pop(0)
            if isinstance(valeur, Exception):
                raise valeur
            return valeur
    attentes = []
    client = extraction.Client(Session(), attentes.append)
    assert client.obtenir(extraction.PROVINCE, {"limit": 1}) == b"ok"
    assert attentes == [1, 7]
    assert client.traces[0]["sha256_reponse"] == hashlib.sha256(b"ok").hexdigest()
    class Erreur:
        def get(self, *args, **kwargs):
            return Reponse(statut=403)
    with pytest.raises(requests.HTTPError):
        extraction.Client(Erreur(), attentes.append).obtenir(extraction.PROVINCE, {})
    assert attentes == [1, 7]


def test_pagination_incoherente_et_json():
    class Client:
        def obtenir(self, url, params):
            return json.dumps({"total_count": 3, "results": []}).encode()
    with pytest.raises(ValueError, match="Pagination"):
        extraction.extraire_mensuel(Client(), date(2023, 1, 1), date(2023, 1, 1))
    with pytest.raises(ValueError, match="JSON"):
        extraction.json_source(b"non-json", "source")


def test_meteo_null_et_fuseau_invalide(monkeypatch):
    class Client:
        def __init__(self, decalage):
            self.decalage = decalage
        def obtenir(self, url, params):
            heures = [(datetime(2023, 1, 1) + timedelta(hours=i)).isoformat() for i in range(24)]
            return json.dumps({"utc_offset_seconds": self.decalage,
                               "hourly_units": {extraction.VARIABLE: "°C"},
                               "hourly": {"time": heures, extraction.VARIABLE: [None] * 24}}).encode()
    monkeypatch.setattr(extraction, "VILLES", {"Québec": (46.8139, -71.208)})
    debut = datetime(2023, 1, 1, tzinfo=timezone.utc)
    lignes, bilan = extraction.extraire_meteo(Client(0), debut, debut + timedelta(days=1))
    assert len(lignes) == bilan["valeurs_vides"] == 24
    assert all(l[1] is None for l in lignes)
    with pytest.raises(ValueError, match="Fuseau"):
        extraction.extraire_meteo(Client(3600), debut, debut + timedelta(days=1))


def test_echec_ne_touche_pas_les_fichiers_existants(tmp_path, monkeypatch):
    racine = projet(tmp_path)
    monkeypatch.setattr(extraction, "RACINE", racine)
    ancien = racine / "data" / "province_horaire.csv"
    ancien.write_text("source intacte\n", encoding="utf-8")
    class Session:
        def get(self, *args, **kwargs):
            return Reponse(statut=400)
    with pytest.raises(requests.HTTPError):
        extraction.extraire("echec", "2023-01", "2023-01", session=Session())
    assert ancien.read_text(encoding="utf-8") == "source intacte\n"
    assert list((racine / "data" / "echec").iterdir()) == []


def test_valeurs_invalides():
    for valeur in (True, "abc", "inf", -1):
        with pytest.raises(ValueError):
            extraction.nombre(valeur, "test", minimum=0)
    with pytest.raises(ValueError):
        extraction.instant("2023-01-01T00:00")
