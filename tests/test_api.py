"""Contrats de service ; aucun accès au réseau météorologique."""
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import pytest
import requests
import sklearn
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from src import api, prevision
from src.commun import FEATURES, VILLES


def creer_modele(racine, version="courante", valeur=120.0, **modifications):
    dossier = racine / "artefacts" if version == "courante" else racine / "artefacts" / "versions" / version
    dossier.mkdir(parents=True, exist_ok=True)
    modele = DummyRegressor(strategy="constant", constant=valeur)
    modele.fit(pd.DataFrame([[0] * len(FEATURES)], columns=FEATURES), [valeur])
    paquet = {"modele": modele, "nom": "modèle_de_test", "features": FEATURES,
              "cities": list(VILLES), "thresholds_mw": {ville: 100.0 for ville in VILLES},
              "description": "Simulation de test", "scikit_learn_version": sklearn.__version__}
    paquet.update(modifications)
    joblib.dump(paquet, dossier / "modele.joblib")


class ReponseMeteo:
    def __init__(self, params):
        self.params = params

    def raise_for_status(self):
        pass

    def json(self):
        debut = pd.Timestamp(self.params["start_date"], tz="UTC")
        fin = pd.Timestamp(self.params["end_date"], tz="UTC") + pd.Timedelta(days=1)
        heures = pd.date_range(debut, fin, freq="h", inclusive="left")
        return {"hourly_units": {"temperature_2m": "°C"},
                "hourly": {"time": [int(h.timestamp()) for h in heures],
                           "temperature_2m": [-3.5] * len(heures)}}


@pytest.fixture
def environnement(monkeypatch, tmp_path):
    creer_modele(tmp_path)
    monkeypatch.setattr(api, "RACINE", tmp_path)
    monkeypatch.delenv("VERSION_MODELE", raising=False)
    appels = []

    def meteo(url, params, timeout):
        appels.append((url, params, timeout))
        return ReponseMeteo(params)

    monkeypatch.setattr(prevision.requests, "get", meteo)
    return tmp_path, appels


@pytest.fixture
def client(environnement):
    with TestClient(api.app) as instance:
        yield instance


def figer_date(monkeypatch, annee, mois, jour):
    class Horloge(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(annee, mois, jour, 12, tzinfo=ZoneInfo("America/Toronto")).astimezone(tz)
    monkeypatch.setattr(api, "datetime", Horloge)


def test_sante_et_metadonnees(client):
    assert client.get("/health").json() == {"etat": "pret", "modele": "chargé", "version_modele": "courante"}
    meta = client.get("/modele").json()
    assert meta["nom"] == "modèle_de_test"
    assert meta["villes"] == list(VILLES)
    assert meta["variables"] == FEATURES
    assert "synthétique" in meta["avertissement"]


@pytest.mark.parametrize("jours,nb", [(1, 24), (7, 168)])
def test_previsions_demain_et_meteo_http_simulee(client, environnement, monkeypatch, jours, nb):
    figer_date(monkeypatch, 2025, 2, 1)
    resultat = client.post("/prevoir", json={"ville": "quebec", "jours": jours})
    assert resultat.status_code == 200, resultat.text
    resultat = resultat.json()
    assert resultat["ville"] == "Québec"
    assert resultat["debut_local"] == "2025-02-02"
    assert resultat["nombre_heures"] == nb == len(resultat["heures"])
    assert resultat["heures"][0]["heure_locale"].startswith("2025-02-02T00:00:00")
    assert resultat["heures"][0]["temperature_c"] == -3.5
    assert resultat["pointe_mw"] == pytest.approx(120.0)
    assert resultat["alerte_experimentale"] is True
    assert environnement[1][0][0] == prevision.URL
    assert environnement[1][0][1]["start_date"] == "2025-02-02"
    assert environnement[1][0][2] == 30


@pytest.mark.parametrize("date,nb", [((2025, 3, 8), 23), ((2025, 11, 1), 25)])
def test_changement_heure_locale(client, monkeypatch, date, nb):
    figer_date(monkeypatch, *date)
    reponse = client.post("/prevoir", json={"ville": "Montréal", "jours": 1})
    assert reponse.status_code == 200, reponse.text
    assert reponse.json()["nombre_heures"] == nb
    assert len({h["heure_utc"] for h in reponse.json()["heures"]}) == nb


@pytest.mark.parametrize("contenu", [
    {"ville": "Inconnue", "jours": 1}, {"ville": "Québec", "jours": 2},
    {"ville": "Québec", "jours": True}, {"ville": "Québec", "jours": "1"},
    {"ville": "Québec", "jours": 1, "inattendu": "secret"}, {"jours": 1},
])
def test_validation_rejete_les_entrees_incorrectes(client, contenu):
    assert client.post("/prevoir", json=contenu).status_code == 422


def test_meteo_en_panne(client, monkeypatch):
    def panne(*args, **kwargs):
        raise requests.exceptions.Timeout("secret interne")
    monkeypatch.setattr(prevision.requests, "get", panne)
    reponse = client.post("/prevoir", json={"ville": "Québec", "jours": 1})
    assert reponse.status_code == 502
    assert "secret interne" not in reponse.text


def test_meteo_incomplete(client, monkeypatch):
    class ReponseIncomplete(ReponseMeteo):
        def json(self):
            resultat = super().json()
            resultat["hourly"]["temperature_2m"][10] = None
            return resultat
    monkeypatch.setattr(prevision.requests, "get", lambda url, params, timeout: ReponseIncomplete(params))
    assert client.post("/prevoir", json={"ville": "Laval", "jours": 1}).status_code == 502


def test_modele_absent_et_incompatible(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "RACINE", tmp_path)
    monkeypatch.delenv("VERSION_MODELE", raising=False)
    with TestClient(api.app) as service:
        assert service.get("/health").status_code == 503
        assert service.get("/modele").status_code == 503
        assert service.post("/prevoir", json={"ville": "Québec", "jours": 1}).status_code == 503
    creer_modele(tmp_path, scikit_learn_version="incompatible")
    with TestClient(api.app) as service:
        assert service.get("/health").status_code == 503


def test_retour_a_une_version_conservee_apres_redemarrage(environnement, monkeypatch):
    racine, _ = environnement
    creer_modele(racine, "v1", valeur=111.0)
    creer_modele(racine, "v2", valeur=222.0)
    monkeypatch.setenv("VERSION_MODELE", "v2")
    with TestClient(api.app) as service:
        assert service.get("/modele").json()["version"] == "v2"
        assert service.post("/prevoir", json={"ville": "Québec", "jours": 1}).json()["pointe_mw"] == 222.0
        monkeypatch.setenv("VERSION_MODELE", "v1")
        assert service.get("/modele").json()["version"] == "v2"
    with TestClient(api.app) as service:
        assert service.get("/modele").json()["version"] == "v1"
        assert service.post("/prevoir", json={"ville": "Québec", "jours": 1}).json()["pointe_mw"] == 111.0


def test_version_invalide_ou_echappement_rejete(environnement, monkeypatch):
    monkeypatch.setenv("VERSION_MODELE", "../ailleurs")
    with TestClient(api.app) as service:
        assert service.get("/health").status_code == 503


def test_metriques_et_journaux_sans_secret(client, capsys):
    assert client.get("/autre?token=NePasJournaliser").status_code == 404
    assert client.post("/prevoir", json={"ville": "Québec", "jours": 1}).status_code == 200
    texte = client.get("/metrics").text
    for nom in ("municipal_requetes_total", "municipal_erreurs_total", "municipal_latence_secondes_bucket",
                "municipal_temperature_celsius_bucket", "municipal_prevision_mw_bucket",
                "municipal_processus_cpu_pourcent", "municipal_processus_memoire_octets", "municipal_modele_info"):
        assert nom in texte
    assert "NePasJournaliser" not in capsys.readouterr().out
