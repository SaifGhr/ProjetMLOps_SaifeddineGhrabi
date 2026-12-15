"""Tests sans réseau et sans modification des fichiers du projet."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from src import derive, suivi, validation


@pytest.fixture
def table():
    dates = pd.date_range("2025-01-01", periods=80, freq="h", tz="UTC")
    return pd.DataFrame({"city": ["Québec"] * len(dates), "timestamp_utc": dates.astype(str),
                         "demand_mw_synthetic": np.linspace(20, 80, len(dates)),
                         "temperature_forecast_c": np.linspace(-10, 10, len(dates))})


def creer_projet(dossier: Path, table: pd.DataFrame):
    (dossier / "data" / "municipal").mkdir(parents=True)
    (dossier / "artefacts").mkdir()
    (dossier / "src").mkdir()
    table.to_csv(dossier / "data" / "municipal" / "historique_synthetique.csv", index=False)
    joblib.dump({"modele": {"nom": "objet de test"}, "nom": "essai", "features": ["temperature_forecast_c"],
                 "cities": ["Québec"], "thresholds_mw": {"Québec": 100.0}, "description": "test local"},
                dossier / "artefacts" / "modele.joblib")
    (dossier / "artefacts" / "metriques.json").write_text(json.dumps({"test": {"rmse": 1.25, "mae": 1.0}}), encoding="utf-8")
    (dossier / "data" / "municipal" / "parametres_synthetiques.json").write_text(
        json.dumps({"graine": 42, "facteurs": {"temperature": 0.02}}), encoding="utf-8")
    (dossier / "src" / "synthese.py").write_text("facteur = -0.02\n", encoding="utf-8")


def commande(*arguments):
    projet = Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, *map(str, arguments)], cwd=projet, capture_output=True, text=True, encoding="utf-8")


def test_validation_et_corruptions_sans_modification(table):
    original = table.copy(deep=True)
    assert validation.valider(table)["valide"]
    resultat = validation.tester_corruptions(table)
    assert resultat["tous_rejetes"] and len(resultat["cas"]) >= 7
    pd.testing.assert_frame_equal(table, original)
    assert not validation.valider(table.assign(timestamp_utc="2025-01-01T00:00:00"))["valide"]
    assert not validation.valider(table.assign(temperature_forecast_c="NaN"))["valide"]
    assert not validation.valider(table.iloc[:0])["valide"]


def test_dates_differents_fuseaux_meme_instant(table):
    premiere = table.iloc[[0]].copy()
    deuxieme = premiere.copy()
    deuxieme["timestamp_utc"] = "2024-12-31T19:00:00-05:00"
    resultat = validation.valider(pd.concat([premiere, deuxieme], ignore_index=True))
    assert not resultat["valide"]
    assert next(c for c in resultat["controles"] if c["nom"] == "unicite_ville_instant")["erreurs"] == 1


def test_derive_reelle_et_simulee(table):
    original = table.copy(deep=True)
    stable = derive.comparer(table, table)
    assert stable["statut"] == "aucune_derive_detectee"
    assert not stable["simulation"]["active"]
    simulee = derive.comparer(table, table, decalage_temperature=30)
    assert simulee["statut"] == "derive_detectee"
    assert simulee["simulation"]["active"]
    assert any(x["variable"] == "temperature_forecast_c" and x["statut"] == "derive_detectee" for x in simulee["resultats"])
    autre = table.copy(deep=True)
    autre["temperature_forecast_c"] += 25
    observee = derive.comparer(table, autre)
    assert observee["statut"] == "derive_detectee" and not observee["simulation"]["active"]
    pd.testing.assert_frame_equal(table, original)


def test_derive_communautes_et_echantillons_insuffisants(table):
    trop_petit = derive.comparer(table.iloc[:3], table.iloc[:3])
    assert trop_petit["statut"] == "donnees_insuffisantes"
    autre = table.assign(city="Laval")
    villes = derive.comparer(table, autre)
    assert villes["statut"] == "derive_detectee"
    assert villes["composition_villes"]["absentes_du_courant"] == ["Québec"]
    assert villes["composition_villes"]["nouvelles_dans_le_courant"] == ["Laval"]


def test_cli_rapports_sans_ecrasement(tmp_path, table):
    fichier = tmp_path / "donnees.csv"
    rapport = tmp_path / "rapport.json"
    table.to_csv(fichier, index=False)
    resultat = commande("-m", "src.validation", "--fichier", fichier, "--demontrer-corruptions", "--rapport", rapport)
    assert resultat.returncode == 0, resultat.stderr
    assert json.loads(resultat.stdout)["corruptions_en_memoire"]["tous_rejetes"]
    contenu = rapport.read_bytes()
    resultat = commande("-m", "src.validation", "--fichier", fichier, "--rapport", rapport)
    assert resultat.returncode == 2 and rapport.read_bytes() == contenu
    resultat = commande("-m", "src.derive", "--reference", fichier, "--courant", fichier, "--simuler-decalage-temperature", "30")
    assert resultat.returncode == 0, resultat.stderr
    assert json.loads(resultat.stdout)["simulation"]["active"]


def test_registre_local_et_securites(tmp_path, table):
    projet = tmp_path / "projet"
    creer_projet(projet, table)
    premiere = suivi.enregistrer(projet)
    assert premiere["version"] == "1" and not premiere["alias_modifie"]
    info = suivi.informations(projet)
    assert info["alias_champion"] is None
    client, origine = suivi.initialiser(projet)
    run = client.get_run(premiere["run_id"])
    assert run.info.status == "FINISHED"
    assert run.data.metrics["metriques.test.rmse"] == 1.25
    assert run.data.params["synthese.facteurs.temperature"] == "0.02"
    assert run.data.params["donnees_synthetiques.nombre_lignes"] == "80"
    assert run.data.params["synthese_code.litteraux_numeriques.ligne_1_colonne_10"] == "-0.02"
    modele = client.get_model_version(suivi.NOM_MODELE, "1")
    source = Path(suivi.local_file_uri_to_path(modele.source))
    assert source.is_file() and suivi.sha256(source) == premiere["sha256_modele"]
    assert modele.tags["origine_id"] == origine["id"]
    suivi.definir_alias(projet, 1, "promouvoir")
    assert suivi.informations(projet)["alias_champion"] == "1"
    deuxieme = suivi.enregistrer(projet)
    assert deuxieme["version"] == "2" and suivi.informations(projet)["alias_champion"] == "1"
    suivi.definir_alias(projet, "2", "promouvoir")
    assert suivi.informations(projet)["alias_champion"] == "2"
    local_avant = suivi.sha256(projet / "artefacts" / "modele.joblib")
    suivi.definir_alias(projet, "1", "rollback")
    assert suivi.informations(projet)["alias_champion"] == "1"
    assert suivi.sha256(projet / "artefacts" / "modele.joblib") == local_avant
    with pytest.raises(ValueError, match="inconnue"):
        suivi.definir_alias(projet, "999", "promouvoir")
    assert suivi.informations(projet)["alias_champion"] == "1"
    source_v2 = Path(suivi.local_file_uri_to_path(client.get_model_version(suivi.NOM_MODELE, "2").source))
    source_v2.write_bytes("artefact altéré".encode("utf-8"))
    with pytest.raises(ValueError, match="empreinte"):
        suivi.definir_alias(projet, "2", "promouvoir")
    assert suivi.informations(projet)["alias_champion"] == "1"
    deplace = tmp_path / "projet_deplace"
    shutil.copytree(projet, deplace)
    with pytest.raises(ValueError, match="déplacé ou copié"):
        suivi.informations(deplace)


def test_ancien_magasin_et_secrets_refuses(tmp_path, table):
    racine = tmp_path / "isole"
    (racine / "mlruns").mkdir(parents=True)
    (racine / "mlruns" / "autre_fichier").write_text("intact", encoding="utf-8")
    with pytest.raises(ValueError, match="sans marqueur"):
        suivi.initialiser(racine)
    assert (racine / "mlruns" / "autre_fichier").read_text(encoding="utf-8") == "intact"
    projet = tmp_path / "projet"
    creer_projet(projet, table)
    params = projet / "data" / "municipal" / "parametres_synthetiques.json"
    params.write_text('{"token": "NE_PAS_JOURNALISER"}', encoding="utf-8")
    with pytest.raises(ValueError, match="secrets"):
        suivi.enregistrer(projet)
    assert not (projet / "mlruns").exists()


def test_base_disparue_ne_reinitialise_pas(tmp_path):
    dossier = tmp_path / "mlruns"
    dossier.mkdir()
    (dossier / "origine.json").write_text(json.dumps({"format": 1, "id": "test", "racine_resolue": os.path.normcase(str(tmp_path.resolve()))}), encoding="utf-8")
    with pytest.raises(ValueError, match="Base du magasin manquante"):
        suivi.informations(tmp_path)
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_fichiers_absents_cli(tmp_path):
    resultat = commande("-m", "src.suivi", "--racine", tmp_path, "enregistrer")
    assert resultat.returncode == 2
    erreur = json.loads(resultat.stderr.strip().splitlines()[-1])
    assert erreur["niveau"] == "erreur" and "absent" in erreur["message"]
    assert not (tmp_path / "mlruns").exists()
