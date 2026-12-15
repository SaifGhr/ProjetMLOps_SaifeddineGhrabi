"""Tests de l'identité du modèle chargé et du retour arrière du service."""
import hashlib
import io

import joblib
import pandas as pd
import pytest
import sklearn
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from src import api
from src.commun import FEATURES, VILLES


def creer_modele(racine, version, valeur):
    """Construire un petit modèle de test, sans données externes."""
    if version == "courante":
        dossier = racine / "artefacts"
    else:
        dossier = racine / "artefacts" / "versions" / version
    dossier.mkdir(parents=True, exist_ok=True)

    modele = DummyRegressor(strategy="constant", constant=valeur)
    modele.fit(pd.DataFrame([[0] * len(FEATURES)], columns=FEATURES), [valeur])
    paquet = {
        "modele": modele,
        "nom": "modele_test",
        "features": FEATURES,
        "cities": list(VILLES),
        "thresholds_mw": {ville: 100.0 for ville in VILLES},
        "description": "Modèle de test synthétique",
        "scikit_learn_version": sklearn.__version__,
    }
    chemin = dossier / "modele.joblib"
    joblib.dump(paquet, chemin, compress=3)
    return chemin


def empreinte(chemin):
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def test_empreinte_correspond_au_modele_charge(tmp_path, monkeypatch):
    chemin = creer_modele(tmp_path, "courante", 120.0)
    attendu = empreinte(chemin)
    monkeypatch.setattr(api, "RACINE", tmp_path)
    monkeypatch.delenv("VERSION_MODELE", raising=False)

    with TestClient(api.app) as service:
        assert service.get("/health").status_code == 200
        resultat = service.get("/modele").json()
        assert resultat["version"] == "courante"
        assert resultat["sha256_modele"] == attendu
        assert len(resultat["sha256_modele"]) == 64


def test_bascule_et_retour_arriere_a_b_a(tmp_path, monkeypatch):
    chemin_a = creer_modele(tmp_path, "A", 110.0)
    chemin_b = creer_modele(tmp_path, "B", 220.0)
    empreinte_a = empreinte(chemin_a)
    empreinte_b = empreinte(chemin_b)
    assert empreinte_a != empreinte_b

    monkeypatch.setattr(api, "RACINE", tmp_path)
    heures = pd.DatetimeIndex(["2025-02-02T00:00:00Z"])
    monkeypatch.setattr(api.prevision, "demander_meteo", lambda *args: (heures, [-3.5]))

    for version, attendu, valeur in (
        ("A", empreinte_a, 110.0),
        ("B", empreinte_b, 220.0),
        ("A", empreinte_a, 110.0),
    ):
        monkeypatch.setenv("VERSION_MODELE", version)
        with TestClient(api.app) as service:
            assert service.get("/health").status_code == 200
            resultat = service.get("/modele").json()
            assert resultat["version"] == version
            assert resultat["sha256_modele"] == attendu
            prevision = service.post("/prevoir", json={"ville": "Québec", "jours": 1})
            assert prevision.status_code == 200
            assert prevision.json()["pointe_mw"] == pytest.approx(valeur)


def test_empreinte_identifie_les_octets_effectivement_charges(tmp_path, monkeypatch):
    chemin = creer_modele(tmp_path, "courante", 120.0)
    attendu = empreinte(chemin)
    chargement_original = joblib.load
    monkeypatch.setattr(api, "RACINE", tmp_path)
    monkeypatch.delenv("VERSION_MODELE", raising=False)

    def remplacer_fichier_pendant_chargement(flux):
        assert isinstance(flux, io.BytesIO)
        chemin.write_bytes(b"Fichier remplace apres la lecture initiale")
        return chargement_original(flux)

    monkeypatch.setattr(api.joblib, "load", remplacer_fichier_pendant_chargement)
    with TestClient(api.app) as service:
        assert service.get("/health").status_code == 200
        assert service.get("/modele").json()["sha256_modele"] == attendu
        assert empreinte(chemin) != attendu

    with TestClient(api.app) as service:
        assert service.get("/health").status_code == 503
        assert service.get("/modele").status_code == 503
        assert api.ETAT["sha256"] is None
