"""Tests de l'évaluation du modèle choisi, avec des données de test isolées."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error

from src import entrainement
from src.commun import VILLES, construire_variables


def historique_test(jours=1):
    """Construire quelques heures pour chaque ville et chaque période."""
    lignes = []
    debuts = {2023: "2023-01-02", 2024: "2024-01-01", 2025: "2025-01-06"}
    for annee, debut in debuts.items():
        heures = pd.date_range(debut, periods=24 * jours, freq="h", tz="America/Toronto")
        for index, ville in enumerate(VILLES):
            for heure in heures:
                lignes.append({
                    "city": ville,
                    "timestamp_utc": heure.tz_convert("UTC").isoformat(),
                    "demand_mw_synthetic": 100.0 + 10 * index + heure.hour,
                    "temperature_forecast_c": float(annee - 2026),
                })
    return pd.DataFrame(lignes)


class EstimateurFictif:
    """Permet de distinguer les périodes sans utiliser les réponses du test."""
    def __init__(self, erreur_train, erreur_validation):
        self.erreur_train = erreur_train
        self.erreur_validation = erreur_validation
        self.ajustements = []

    def fit(self, X, y):
        self.ajustements.append((X.copy(), y.copy()))
        return self

    def predict(self, X):
        base = np.full(len(X), 100.0) + X["heure"].to_numpy()
        for index, ville in enumerate(VILLES):
            base += 10 * index * X["ville_" + ville].to_numpy()
        temperature = X["temperature_forecast_c"].to_numpy()
        erreur = np.where(temperature == -3, self.erreur_train,
                          np.where(temperature == -2, self.erreur_validation, 3.0))
        return base + erreur


@pytest.mark.parametrize("gagnant", ["Ridge_StandardScaler", "HistGradientBoosting"])
def test_selection_sur_validation_et_metriques_du_gagnant(tmp_path, monkeypatch, gagnant):
    # Le meilleur candidat en entraînement n'est pas le meilleur en validation.
    ridge = EstimateurFictif(8 if gagnant == "Ridge_StandardScaler" else 1,
                             2 if gagnant == "Ridge_StandardScaler" else 4)
    arbre = EstimateurFictif(1 if gagnant == "Ridge_StandardScaler" else 8,
                             4 if gagnant == "Ridge_StandardScaler" else 2)
    monkeypatch.setattr(entrainement, "make_pipeline", lambda *_: ridge)
    monkeypatch.setattr(entrainement, "HistGradientBoostingRegressor", lambda **_: arbre)
    monkeypatch.setattr(entrainement, "evaluer_semaines", lambda _: {
        "nb_semaines_ville": 5, "mae_mw_ponderee": 0.0})
    donnees = tmp_path / "historique.csv"
    historique_test().to_csv(donnees, index=False)
    sortie = tmp_path / "sortie"
    entrainement.entrainer(donnees, sortie)
    resultats = json.loads((sortie / "metriques.json").read_text(encoding="utf-8"))

    assert resultats["selection"]["gagnant"] == gagnant
    assert resultats["entrainement_2023_gagnant"]["nb_heures"] == 24 * len(VILLES)
    assert resultats["entrainement_2023_gagnant"]["mae_mw"] == pytest.approx(8.0)
    assert resultats["validation_2024"][gagnant]["mae_mw"] == pytest.approx(2.0)
    for ville in VILLES:
        assert resultats["entrainement_2023_gagnant"]["par_ville"][ville]["nb_heures"] == 24
        assert resultats["entrainement_2023_gagnant"]["par_ville"][ville]["mae_mw"] == pytest.approx(8.0)
    for modele in (ridge, arbre):
        assert len(modele.ajustements) == 1
        X, y = modele.ajustements[0]
        assert len(y) == 24 * len(VILLES)
        assert set(X["temperature_forecast_c"]) == {-3.0}

    # Changer uniquement la cible de test ne doit pas influencer la sélection.
    autre = historique_test()
    autre.loc[autre["timestamp_utc"].str.startswith("2025"), "demand_mw_synthetic"] += 1000
    autre_fichier = tmp_path / "autre.csv"
    autre.to_csv(autre_fichier, index=False)
    autre_sortie = tmp_path / "autre_sortie"
    entrainement.entrainer(autre_fichier, autre_sortie)
    apres = json.loads((autre_sortie / "metriques.json").read_text(encoding="utf-8"))
    assert apres["selection"] == resultats["selection"]
    assert apres["validation_2024"] == resultats["validation_2024"]
    assert apres["entrainement_2023_gagnant"] == resultats["entrainement_2023_gagnant"]
    assert apres["seuils_mw_p95_hiver_entrainement"] == resultats["seuils_mw_p95_hiver_entrainement"]


def test_entrainement_reel_et_enregistrement_mlflow(tmp_path):
    pytest.importorskip("mlflow", reason="MLflow non installé")
    from src import suivi

    projet = tmp_path / "projet"
    donnees = projet / "data" / "municipal" / "historique_synthetique.csv"
    donnees.parent.mkdir(parents=True)
    historique_test(jours=7).to_csv(donnees, index=False)
    sortie = projet / "artefacts"
    entrainement.entrainer(donnees, sortie)
    mesures = json.loads((sortie / "metriques.json").read_text(encoding="utf-8"))
    modele = joblib.load(sortie / "modele.joblib")["modele"]
    df = entrainement.charger_historique(donnees)
    train = df.annee_locale == 2023
    X = construire_variables(df.city, df.timestamp_utc, df.temperature_forecast_c)
    attendu = mean_absolute_error(df.loc[train, "demand_mw_synthetic"], modele.predict(X.loc[train]))
    assert mesures["entrainement_2023_gagnant"]["mae_mw"] == pytest.approx(attendu)
    assert mesures["entrainement_2023_gagnant"]["nb_heures"] == 7 * 24 * len(VILLES)
    assert mesures["selection"]["gagnant"] in mesures["validation_2024"]

    enregistrement = suivi.enregistrer(projet)
    client, _ = suivi.initialiser(projet)
    run = client.get_run(enregistrement["run_id"])
    assert run.data.metrics["metriques.entrainement_2023_gagnant.mae_mw"] == pytest.approx(attendu)
    assert enregistrement["alias_modifie"] is False
    assert suivi.informations(projet)["alias_champion"] is None
