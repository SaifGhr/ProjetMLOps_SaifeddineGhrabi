"""Tests du pipeline, sans réseau et sans toucher aux artefacts livrés."""
import json
import subprocess
import sys

import pandas as pd
import pytest

from src import pipeline, synthese, validation, entrainement


def lire(chemin):
    return json.loads(chemin.read_text(encoding="utf-8"))


def fausse_racine(tmp_path, monkeypatch):
    racine = tmp_path / "projet"
    racine.mkdir()
    for chemin in (*pipeline.SOURCES, *pipeline.CODE):
        fichier = racine / chemin
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_text("contenu de " + chemin, encoding="utf-8")
    monkeypatch.setattr(pipeline, "RACINE", racine)
    return racine


class ProcessusSimule:
    def __init__(self, code=0):
        self.stdout = iter(["étape simulée\n"])
        self.code = code

    def wait(self):
        return self.code


def test_sortie_existante_fichier_ou_repertoire_refusee(tmp_path):
    dossier = tmp_path / "existant"
    dossier.mkdir()
    marqueur = dossier / "modele.joblib"
    marqueur.write_bytes(b"intact")
    assert pipeline.executer(dossier) == 2
    assert list(dossier.iterdir()) == [marqueur]
    assert marqueur.read_bytes() == b"intact"
    fichier = tmp_path / "fichier"
    fichier.write_bytes(b"intact")
    assert pipeline.executer(fichier) == 2
    assert fichier.read_bytes() == b"intact"
    assert pipeline.executer(tmp_path / "parent-absent" / "sortie") == 2


def test_lien_symbolique_existant_refuse(tmp_path):
    cible = tmp_path / "cible"
    cible.mkdir()
    lien = tmp_path / "lien"
    try:
        lien.symlink_to(cible, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Création de liens symboliques indisponible")
    assert pipeline.executer(lien) == 2
    assert not list(cible.iterdir())


def test_copies_provenance_et_sous_processus_isoles(tmp_path, monkeypatch):
    racine = fausse_racine(tmp_path, monkeypatch)
    commandes = []

    def lancer(cmd, **options):
        commandes.append((cmd, options))
        return ProcessusSimule()

    monkeypatch.setattr(pipeline.subprocess, "Popen", lancer)
    dossier = tmp_path / "execution"
    assert pipeline.executer(dossier, sans_mlflow=True) == 0
    manifeste = lire(dossier / "provenance_pipeline.json")
    assert manifeste["statut"] == "termine"
    assert not manifeste["mlflow_demande"]
    assert set(manifeste["fichiers_copies"]) == set(pipeline.SOURCES + pipeline.CODE)
    assert set(manifeste["fichiers_facultatifs_absents"]) == set(pipeline.FACULTATIFS)
    for chemin in pipeline.SOURCES + pipeline.CODE:
        assert (dossier / chemin).read_bytes() == (racine / chemin).read_bytes()
        assert manifeste["fichiers_copies"][chemin]["sha256"] == pipeline.empreinte(dossier / chemin)
    cmd, options = commandes[0]
    assert cmd[-1] == "--sans-mlflow"
    assert "--execution-interne" in cmd and "-B" in cmd
    assert options["cwd"] == dossier.resolve()
    assert "PYTHONPATH" not in options["env"]
    assert "étape simulée" in (dossier / "journal.log").read_text(encoding="utf-8")


def test_readme_unique_copie_et_trace(tmp_path, monkeypatch):
    racine = fausse_racine(tmp_path, monkeypatch)
    (racine / "README.md").write_text("Sources et étapes du projet\n", encoding="utf-8")
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *a, **kw: ProcessusSimule())
    dossier = tmp_path / "execution"
    assert pipeline.executer(dossier, sans_mlflow=True) == 0
    manifeste = lire(dossier / "provenance_pipeline.json")
    assert (dossier / "README.md").read_bytes() == (racine / "README.md").read_bytes()
    assert manifeste["fichiers_copies"]["README.md"]["sha256"] == pipeline.empreinte(racine / "README.md")
    assert "README.md" not in manifeste["fichiers_facultatifs_absents"]


def test_entree_absente_et_echec_du_sous_processus_traces(tmp_path, monkeypatch):
    racine = fausse_racine(tmp_path, monkeypatch)
    (racine / pipeline.SOURCES[0]).unlink()
    sortie = tmp_path / "manquante"
    assert pipeline.executer(sortie) != 0
    provenance = lire(sortie / "provenance_pipeline.json")
    assert provenance["statut"] == "echec"
    assert "introuvable" in provenance["erreur"]
    assert "ERREUR" in (sortie / "journal.log").read_text(encoding="utf-8")
    (racine / pipeline.SOURCES[0]).write_text("fichier", encoding="utf-8")
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *a, **kw: ProcessusSimule(7))
    sortie2 = tmp_path / "echec"
    assert pipeline.executer(sortie2) == 7
    assert lire(sortie2 / "provenance_pipeline.json")["statut"] == "echec"
    assert "code 7" in lire(sortie2 / "provenance_pipeline.json")["erreur"]


def test_copie_modifiee_detectee(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_text("initial", encoding="utf-8")
    original = pipeline.empreinte
    compteur = 0

    def empreinte_changee(fichier):
        nonlocal compteur
        compteur += 1
        return "autre" if compteur == 3 else original(fichier)

    monkeypatch.setattr(pipeline, "empreinte", empreinte_changee)
    with pytest.raises(RuntimeError, match="modifié pendant"):
        pipeline.copier_fixe(source, destination)
    assert source.read_text(encoding="utf-8") == "initial"


def preparer_etapes(tmp_path, monkeypatch):
    dossier = tmp_path / "execution"
    for chemin in pipeline.SOURCES:
        fichier = dossier / chemin
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_text("colonne\n1\n", encoding="utf-8")
    table = pd.DataFrame({
        "city": ["Québec"], "timestamp_utc": ["2025-01-01T00:00:00Z"],
        "demand_mw_synthetic": [3.0], "temperature_forecast_c": [-2.0],
    })
    monkeypatch.setattr(synthese, "reconstituer", lambda *args: (table.copy(), [{"raison": "test"}]))
    return dossier


def test_validation_echouee_arrete_avant_entrainement(tmp_path, monkeypatch, capsys):
    dossier = preparer_etapes(tmp_path, monkeypatch)
    monkeypatch.setattr(validation, "valider", lambda _table: {
        "valide": False, "nombre_lignes": 1, "controles": [{"nom": "test_controle", "erreurs": 1}],
    })
    def interdit(*_args):
        pytest.fail("L'entraînement ne doit pas commencer après une validation en échec")
    monkeypatch.setattr(entrainement, "entrainer", interdit)
    assert pipeline.etapes(dossier, sans_mlflow=True) == 1
    assert not (dossier / "artefacts").exists()
    assert not lire(dossier / "validation.json")["resultat"]["valide"]
    assert "test_controle" in capsys.readouterr().err


def test_etapes_valides_suivi_non_demande(tmp_path, monkeypatch):
    dossier = preparer_etapes(tmp_path, monkeypatch)
    appels = []

    def entrainer(historique, sortie):
        assert validation.valider(validation.lire_donnees(historique))["valide"]
        appels.append((historique, sortie))
        sortie.mkdir()
        (sortie / "modele.joblib").write_bytes(b"modele de test")

    monkeypatch.setattr(entrainement, "entrainer", entrainer)
    assert pipeline.etapes(dossier, sans_mlflow=True) == 0
    assert len(appels) == 1
    assert lire(dossier / "validation.json")["resultat"]["valide"]
    assert len(lire(dossier / "data/municipal/exclusions.json")["exclusions"]) == 1
    assert not (dossier / "mlruns").exists()


def test_suivi_utilise_racine_isolee_sans_promotion(tmp_path, monkeypatch):
    suivi = pytest.importorskip("src.suivi")
    dossier = preparer_etapes(tmp_path, monkeypatch)
    appels = []

    def entrainer(_historique, sortie):
        sortie.mkdir()

    def enregistrer(racine):
        appels.append(racine)
        return {"run_id": "abc", "version": "1", "alias_modifie": False}

    monkeypatch.setattr(entrainement, "entrainer", entrainer)
    monkeypatch.setattr(suivi, "enregistrer", enregistrer)
    assert pipeline.etapes(dossier) == 0
    assert appels == [dossier.resolve()]
    assert not lire(dossier / "enregistrement_mlflow.json")["alias_modifie"]


def test_cli_impose_sortie_et_refuse_racine_interne_fausse(tmp_path):
    with pytest.raises(SystemExit) as erreur:
        pipeline.main([])
    assert erreur.value.code == 2
    with pytest.raises(SystemExit) as erreur:
        pipeline.main(["--execution-interne", str(tmp_path)])
    assert erreur.value.code == 2


def test_blocage_reseau_dans_un_processus_distinct():
    code = """
import socket
from src.pipeline import interdire_reseau
interdire_reseau()
for action in (lambda: socket.getaddrinfo('example.invalid', 80),
               lambda: socket.socket().connect(('127.0.0.1', 9))):
    try:
        action()
    except RuntimeError as exc:
        assert 'réseau interdit' in str(exc)
    else:
        raise AssertionError('Accès réseau non bloqué')
"""
    resultat = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, encoding="utf-8")
    assert resultat.returncode == 0, resultat.stderr
