"""Vérifications sans réseau avec l'extraction réelle et réponses publiques simulées."""
import csv
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import re
import socket
import sys
from pathlib import Path

import pytest
import requests

from src import extraction, parcours_brut as parcours, pipeline
from test_extraction import SessionFictive, Reponse


class SessionEnregistree(SessionFictive):
    def __init__(self):
        super().__init__()
        self.contenus = []

    def get(self, *args, **kwargs):
        r = super().get(*args, **kwargs)
        self.contenus.append(r.content)
        return r


@pytest.fixture(autouse=True)
def interdire_reseau_reel(monkeypatch):
    def interdit(*_args, **_kwargs):
        raise AssertionError("Une opération réseau réelle a été tentée")
    monkeypatch.setattr(socket.socket, "connect", interdit)
    monkeypatch.setattr(socket, "getaddrinfo", interdit)


def capture(tmp_path, monkeypatch):
    projet = tmp_path / "projet"
    projet.mkdir()
    (projet / "data").mkdir()
    monkeypatch.setattr(extraction, "RACINE", projet)
    monkeypatch.setattr(extraction, "PAGE", 2)
    session = SessionEnregistree()
    archive = tmp_path / "archive"
    enregistreur = parcours.SessionArchive(session, archive)
    try:
        dossier, provenance = extraction.extraire("capture", "2023-01", "2023-01", session=enregistreur)
    finally:
        enregistreur.fermer()
    parcours.sceller_capture(archive, provenance)
    return projet, archive, dossier, provenance, session


def modifier_manifeste(archive, modifier):
    manifeste = archive / "manifeste.jsonl"
    lignes = [json.loads(x) for x in manifeste.read_text(encoding="utf-8").splitlines()]
    modifier(lignes)
    contenu = b"".join(parcours.json_bytes(x) for x in lignes)
    manifeste.write_bytes(contenu)
    sceau = json.loads((archive / "capture_terminee.json").read_text(encoding="utf-8"))
    sceau["sha256_manifeste"] = parcours.empreinte(contenu)
    sceau["nombre_reponses"] = len(lignes)
    (archive / "capture_terminee.json").write_bytes(parcours.json_bytes(sceau))


def test_instantane_copie_et_verifie_readme_unique(tmp_path, monkeypatch):
    racine = tmp_path / "source"
    racine.mkdir()
    for relatif in parcours.CODE:
        fichier = racine / relatif
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_text("contenu " + relatif, encoding="utf-8")
    (racine / "README.md").write_text("Sources et étapes du projet\n", encoding="utf-8")
    (racine / "requirements.txt").write_text("# dépendances\n", encoding="utf-8")
    monkeypatch.setattr(parcours, "RACINE", racine)
    sortie = tmp_path / "sortie"
    sortie.mkdir()
    parcours._instantane(sortie / "projet", sortie)
    manifeste = parcours.verifier_code(sortie)
    assert (sortie / "projet/README.md").read_bytes() == (racine / "README.md").read_bytes()
    assert manifeste["fichiers"]["README.md"]["sha256"] == pipeline.empreinte(racine / "README.md")


def test_capture_octets_exacts_et_provenance(tmp_path, monkeypatch):
    _, archive, _, provenance, session = capture(tmp_path, monkeypatch)
    lignes, sceau = parcours.verifier_archive(archive)
    assert len(lignes) == len(session.contenus) == len(provenance["requetes_reussies"]) == 21
    assert sceau["sha256_manifeste"] == hashlib.sha256((archive / "manifeste.jsonl").read_bytes()).hexdigest()
    for i, (ligne, contenu, appel) in enumerate(zip(lignes, session.contenus, session.appels), 1):
        assert ligne["ordre"] == i
        assert ligne["url_publique"] == appel[0] and ligne["parametres"] == appel[1]
        assert ligne["recupere_utc"].endswith("Z")
        assert (archive / ligne["chemin_relatif"]).read_bytes() == contenu
        assert ligne["sha256"] == hashlib.sha256(contenu).hexdigest()
        assert ligne["octets"] == len(contenu)
        assert ligne["url_preparee"] == provenance["requetes_reussies"][i - 1]["url"]


def test_relecture_meme_extraction_sans_aucune_session_reseau(tmp_path, monkeypatch):
    _, archive, original, provenance, _ = capture(tmp_path, monkeypatch)
    monkeypatch.setattr(requests, "Session", lambda: pytest.fail("Session réseau interdite"))
    relecteur = parcours.SessionRelecture(archive)
    rejoue, p = extraction.extraire("relecture", "2023-01", "2023-01", session=relecteur)
    relecteur.finir()
    assert rejoue != original
    assert [t["recupere_utc"] for t in p["requetes_reussies"]] == [r["recupere_utc"] for r in relecteur.lignes]
    for nom in parcours.CSV_PAR_URL.values():
        assert (rejoue / nom).read_bytes() == (original / nom).read_bytes()
        assert p["fichiers"][nom]["sha256"] == provenance["fichiers"][nom]["sha256"]


def test_toute_reponse_2xx_archivee_et_pas_les_autres(tmp_path):
    class Session:
        def __init__(self):
            self.reponses = iter([Reponse(b'\x00\xff\n', 206), Reponse(b'pas une 2xx', 503), Reponse(b'', 204)])
        def get(self, *_a, **_kw):
            return next(self.reponses)
    params = {"select": "date,moyenne_mw", "delimiter": ";", "order_by": "date", "timezone": "UTC", "where": "public"}
    a = parcours.SessionArchive(Session(), tmp_path / "archive")
    for _ in range(3):
        a.get(extraction.PROVINCE, params=params, timeout=extraction.TIMEOUT, allow_redirects=False)
    a.fermer()
    lignes = [json.loads(x) for x in (tmp_path / "archive/manifeste.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["statut_http"] for x in lignes] == [206, 204]
    assert (tmp_path / "archive/reponses/000001.bin").read_bytes() == b'\x00\xff\n'
    assert (tmp_path / "archive/reponses/000002.bin").read_bytes() == b''


@pytest.mark.parametrize("modification", ["octets", "manquant", "surplus", "manifest", "sceau"])
def test_archive_corrompue_ou_incomplete_refusee(tmp_path, monkeypatch, modification):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    if modification == "octets":
        f = archive / "reponses/000001.bin"
        data = f.read_bytes()
        f.write_bytes(bytes([data[0] ^ 1]) + data[1:])  # même taille, hash différent
    elif modification == "manquant":
        (archive / "reponses/000001.bin").unlink()
    elif modification == "surplus":
        (archive / "reponses/999999.bin").write_bytes(b"inattendu")
    elif modification == "manifest":
        with (archive / "manifeste.jsonl").open("ab") as f:
            f.write(b"{}\n")
    else:
        (archive / "capture_terminee.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        parcours.SessionRelecture(archive)


def test_tampering_apres_creation_du_relecteur(tmp_path, monkeypatch):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    r = parcours.SessionRelecture(archive)
    ligne = r.lignes[0]
    (archive / ligne["chemin_relatif"]).write_bytes("altéré".encode("utf-8"))
    with pytest.raises(ValueError, match="SHA-256"):
        r.get(ligne["url_publique"], params=ligne["parametres"], timeout=extraction.TIMEOUT, allow_redirects=False)


@pytest.mark.parametrize("modification", ["ordre", "taille", "chemin", "url_preparee", "statut"])
def test_incoherence_manifeste_meme_rescelle_refusee(tmp_path, monkeypatch, modification):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    def modifier(lignes):
        if modification == "ordre":
            lignes[0], lignes[1] = lignes[1], lignes[0]
        elif modification == "taille":
            lignes[0]["octets"] += 1
        elif modification == "chemin":
            lignes[0]["chemin_relatif"] = "../../ailleurs"
        elif modification == "url_preparee":
            lignes[0]["url_preparee"] += "&autre=1"
        else:
            lignes[0]["statut_http"] = 302
    modifier_manifeste(archive, modifier)
    with pytest.raises(ValueError):
        parcours.SessionRelecture(archive)


def test_url_parametres_et_ordre_rejoues_strictement(tmp_path, monkeypatch):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    r = parcours.SessionRelecture(archive)
    premier = r.lignes[0]
    params = premier["parametres"].copy()
    params["where"] += " autre"
    with pytest.raises(ValueError, match="paramètres incompatibles"):
        r.get(premier["url_publique"], params=params, timeout=extraction.TIMEOUT, allow_redirects=False)
    autre = r.lignes[1]
    with pytest.raises(ValueError, match="paramètres incompatibles"):
        r.get(autre["url_publique"], params=autre["parametres"], timeout=extraction.TIMEOUT, allow_redirects=False)
    with pytest.raises(ValueError, match="Endpoint"):
        r.get("https://example.invalid/", params=params, timeout=extraction.TIMEOUT, allow_redirects=False)


def test_reponse_non_consommee_ou_manquante(tmp_path, monkeypatch):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    r = parcours.SessionRelecture(archive)
    with pytest.raises(ValueError, match="non consommées"):
        r.finir()
    for ligne in r.lignes:
        r.get(ligne["url_publique"], params=ligne["parametres"], timeout=extraction.TIMEOUT, allow_redirects=False)
    r.finir()
    ligne = r.lignes[-1]
    with pytest.raises(ValueError, match="manquante"):
        r.get(ligne["url_publique"], params=ligne["parametres"], timeout=extraction.TIMEOUT, allow_redirects=False)


def test_lien_fichier_reponse_interdit(tmp_path, monkeypatch):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    fichier = archive / "reponses/000001.bin"
    contenu = fichier.read_bytes()
    fichier.unlink()
    cible = tmp_path / "cible.bin"
    cible.write_bytes(contenu)
    try:
        fichier.symlink_to(cible)
    except (OSError, NotImplementedError):
        pytest.skip("Liens symboliques indisponibles")
    with pytest.raises(ValueError, match="lien"):
        parcours.SessionRelecture(archive)


def test_protection_pas_ecrasement_sortie_et_parent_lie(tmp_path):
    existant = tmp_path / "existe"
    existant.mkdir()
    marqueur = existant / "intact"
    marqueur.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        parcours.executer(existant, "2023-01", "2025-12")
    assert marqueur.read_bytes() == b"original"
    fichier = tmp_path / "fichier"
    fichier.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        parcours.executer(fichier, "2023-01", "2025-12")
    assert fichier.read_bytes() == b"original"
    with pytest.raises(ValueError):
        parcours.executer(tmp_path / "absent" / "enfant", "2023-01", "2025-12")
    lien = tmp_path / "lien"
    try:
        lien.symlink_to(existant, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Liens symboliques indisponibles")
    with pytest.raises(ValueError):
        parcours.executer(lien / "nouveau", "2023-01", "2025-12")
    assert not (existant / "nouveau").exists()


def test_sortie_projet_source_interdite():
    with pytest.raises(ValueError, match="distincte"):
        parcours._verifier_parent(parcours.RACINE / "new")


def test_empreintes_code_copie_et_tampering(tmp_path):
    sortie = tmp_path / "run"
    sortie.mkdir()
    parcours._instantane(sortie / "projet", sortie)
    manifest = parcours.verifier_code(sortie)
    assert set(parcours.CODE).issubset(manifest["fichiers"])
    fichier = sortie / "projet/src/extraction.py"
    with fichier.open("ab") as f:
        f.write(b"\n# modification\n")
    with pytest.raises(ValueError, match="Empreinte"):
        parcours.verifier_code(sortie)


def test_echec_capture_aucun_sceau_et_marqueur_echec(tmp_path, monkeypatch):
    # L'interface externe réserve la sortie et garde un diagnostic sans réutiliser le dossier.
    def echouer(*_a, **_kw):
        raise OSError("une valeur sensible qui ne doit pas figurer dans les marqueurs")
    monkeypatch.setattr(parcours, "_instantane", echouer)
    sortie = tmp_path / "run"
    assert parcours.executer(sortie, "2023-01", "2025-12") == 1
    assert (sortie / "EN_COURS.json").exists()
    assert (sortie / "ECHEC.json").exists()
    assert not (sortie / "SUCCES.json").exists()
    assert "sensible" not in (sortie / "ECHEC.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        parcours.executer(sortie, "2023-01", "2025-12")


def test_marqueur_succes_publie_apres_ecriture_complete(tmp_path, monkeypatch):
    resultat = tmp_path / "SUCCES.json"
    contenu = parcours.json_bytes({"statut": "termine"})
    original = parcours.os.rename

    def panne(*_args):
        raise OSError("publication impossible")

    monkeypatch.setattr(parcours.os, "rename", panne)
    with pytest.raises(OSError):
        parcours.publier_succes(resultat, contenu)
    assert not resultat.exists()
    assert (tmp_path / "SUCCES.json.partiel").read_bytes() == contenu
    (tmp_path / "SUCCES.json.partiel").unlink()
    monkeypatch.setattr(parcours.os, "rename", original)
    parcours.publier_succes(resultat, contenu)
    assert resultat.read_bytes() == contenu
    with pytest.raises(FileExistsError):
        parcours.publier_succes(resultat, contenu)


def test_pipeline_recoit_csv_rejoues_et_corruption_detectee(tmp_path, monkeypatch):
    sortie = tmp_path / "run"
    projet = sortie / "projet"
    (projet / "data").mkdir(parents=True)
    monkeypatch.setattr(parcours, "RACINE", projet)
    monkeypatch.setattr(extraction, "RACINE", projet)
    monkeypatch.setattr(pipeline, "RACINE", projet)
    monkeypatch.setattr(extraction, "PAGE", 2)
    monkeypatch.setattr(pipeline, "interdire_reseau", lambda: None)  # sockets toujours interdits par fixture
    appels = []
    def executer_fictif(dossier):
        appels.append(dossier)
        dossier.mkdir()
        copies = {}
        for nom in parcours.CSV_PAR_URL.values():
            source = projet / "data/relecture" / nom
            assert (projet / "data" / nom).read_bytes() == source.read_bytes()
            dest = dossier / "data" / nom
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(source.read_bytes())
            copies["data/" + nom] = {"sha256": pipeline.empreinte(dest)}
        produits = {}
        for nom in ("artefacts/modele.joblib", "data/municipal/historique_synthetique.csv"):
            dest = dossier / nom
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(nom.encode())
            produits[nom] = {"sha256": pipeline.empreinte(dest)}
        manifest = {"statut": "termine", "mlflow_demande": True, "fichiers_copies": copies, "produits": produits}
        (dossier / "provenance_pipeline.json").write_bytes(parcours.json_bytes(manifest))
        (dossier / "enregistrement_mlflow.json").write_bytes(parcours.json_bytes({"alias_modifie": False, "sha256_modele": produits["artefacts/modele.joblib"]["sha256"]}))
        return 0
    monkeypatch.setattr(pipeline, "executer", executer_fictif)
    monkeypatch.setattr(parcours, "_ajouter_liens_mlflow", lambda *a: {"run_id": "simule", "sha256_modele": "simule"})
    resultat = parcours.parcourir(sortie, "2023-01", "2023-01", SessionEnregistree())
    assert resultat["run_id"] == "simule" and appels == [sortie / "pipeline"]
    p = json.loads((sortie / "projet/data/relecture/provenance.json").read_text(encoding="utf-8"))
    (sortie / "pipeline/data/province_horaire.csv").write_text("tampering", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV consommé"):
        parcours._verifier_pipeline(sortie / "pipeline", sortie / "projet/data/relecture", p)


def test_panne_durant_extraction_ne_scelle_pas(tmp_path, monkeypatch):
    projet = tmp_path / "projet"
    (projet / "data").mkdir(parents=True)
    monkeypatch.setattr(extraction, "RACINE", projet)
    class Panne:
        def get(self, *_a, **_kw):
            return Reponse(b"erreur", 403)
    archive = tmp_path / "archive"
    a = parcours.SessionArchive(Panne(), archive)
    try:
        with pytest.raises(requests.HTTPError):
            extraction.extraire("capture", "2023-01", "2023-01", session=a)
    finally:
        a.fermer()
    assert not (archive / "capture_terminee.json").exists()
    with pytest.raises(ValueError):
        parcours.SessionRelecture(archive)


class SourcesTroisAnnees:
    """Fixtures construites en mémoire, jamais téléchargées ni assimilées à des mesures."""
    def get(self, url, *, params, timeout, allow_redirects):
        assert timeout == extraction.TIMEOUT and allow_redirects is False
        if url == extraction.PROVINCE:
            dates = re.findall(r"date'(\d{4}-\d{2}-\d{2})'", params["where"])
            debut = datetime.fromisoformat(dates[0]).replace(tzinfo=timezone.utc)
            fin = datetime.fromisoformat(dates[1]).replace(tzinfo=timezone.utc)
            lignes = ["date;moyenne_mw"]
            while debut < fin:
                lignes.append(f"{debut.isoformat()};{20000 + debut.hour * 10}")
                debut += timedelta(hours=1)
            return Reponse(("\n".join(lignes) + "\n").encode())
        if url == extraction.MENSUEL:
            ville = next(v for v in extraction.VILLES if f'"{v}"' in params["where"])
            dates = re.findall(r"date'(\d{4}-\d{2}-\d{2})'", params["where"])
            jour, fin = map(date.fromisoformat, dates)
            lignes = []
            while jour <= fin:
                for secteur in sorted(extraction.SECTEURS):
                    lignes.append({"nom_municipalite": ville, "annee_mois": jour.isoformat(),
                                   "secteur": secteur, "total_kwh": 1000000 + jour.month * 1000})
                jour = extraction.ajouter_mois(jour, 1)
            start = params["offset"]
            return Reponse(json.dumps({"total_count": len(lignes), "results": lignes[start:start + params["limit"]]}).encode())
        assert url == extraction.METEO
        debut, fin = (date.fromisoformat(params[k]) for k in ("start_date", "end_date"))
        base = datetime(debut.year, debut.month, debut.day)
        n = ((fin - debut).days + 1) * 24
        payload = {"utc_offset_seconds": 0, "hourly_units": {extraction.VARIABLE: "°C"},
                   "hourly": {"time": [(base + timedelta(hours=i)).isoformat(timespec="minutes") for i in range(n)],
                              extraction.VARIABLE: [(i % 24 - 12) / 2 for i in range(n)]}}
        return Reponse(json.dumps(payload).encode())


def test_bout_en_bout_mlflow_reel_si_installe(tmp_path, monkeypatch):
    pytest.importorskip("mlflow", reason="MLflow absent du venv imposé")
    sortie = tmp_path / "reel"
    # Injection uniquement dans ce test : la commande réelle et ses instantanés
    # restent inchangés, mais toute session HTTPS du sous-processus est fictive.
    script = r'''
import socket, sys
def interdit(*args, **kwargs): raise AssertionError("réseau interdit dans le test")
socket.socket.connect = interdit
socket.socket.connect_ex = interdit
socket.getaddrinfo = interdit
from src import parcours_brut as p
sys.path.insert(0, sys.argv[1])
from test_parcours_brut import SourcesTroisAnnees
import requests
class FausseSession(requests.Session):
    def get(self, *args, **kwargs): return SourcesTroisAnnees().get(*args, **kwargs)
requests.Session = FausseSession
raise SystemExit(p.main(["--interne", sys.argv[2], "--debut", sys.argv[3], "--fin", sys.argv[4]]))
'''
    original_run = parcours.subprocess.run
    def lancer(cmd, *args, **options):
        assert cmd[3:5] == ["src.parcours_brut", "--interne"]
        return original_run([sys.executable, "-B", "-c", script, str(Path(__file__).parent),
                             str(sortie), "2023-01", "2025-01"], *args, **options)
    monkeypatch.setattr(parcours.subprocess, "run", lancer)
    assert parcours.executer(sortie, "2023-01", "2025-01") == 0
    assert not (sortie / "ECHEC.json").exists()
    info = json.loads((sortie / "SUCCES.json").read_text(encoding="utf-8"))
    p = json.loads((sortie / "pipeline/provenance_pipeline.json").read_text(encoding="utf-8"))
    parcours.verifier_code(sortie, p)
    assert info["run_id"] and info["version"] == "1"
    lignes, sceau = parcours.verifier_archive(sortie / "archive")
    with (sortie / "liens_provenance.csv").open(encoding="utf-8", newline="") as f:
        liens = list(csv.DictReader(f))
    assert len(liens) == len(lignes)
    assert all(r["manifeste_sha256"] == sceau["sha256_manifeste"] for r in liens)
    assert all(r["mlflow_run_id"] == info["run_id"] and r["modele_sha256"] == info["sha256_modele"] for r in liens)
    from src import suivi
    registre = suivi.informations(sortie / "pipeline")
    assert registre["alias_champion"] is None
    assert registre["versions"][0]["run_id"] == info["run_id"]

    # Commande publique réelle, en un seul appel, avec une archive source existante.
    # La relecture vérifie les réponses conservées et ne crée pas de session HTTP.
    monkeypatch.setattr(parcours.subprocess, "run", original_run)
    archive = sortie / "archive"
    avant = _photographie_archive(archive)
    relance = tmp_path / "relance-complete"
    commande = [sys.executable, "-B", "-m", "src.parcours_brut", "--sortie", str(relance),
                "--debut", "2023-01", "--fin", "2025-01", "--archive", str(archive)]
    resultat = original_run(commande, cwd=parcours.RACINE, capture_output=True, text=True,
                            encoding="utf-8", timeout=300)
    journal = (relance / "journal.log").read_text(encoding="utf-8") if (relance / "journal.log").exists() else ""
    assert resultat.returncode == 0, (resultat.stderr, journal)
    assert _photographie_archive(archive) == avant
    assert not (relance / "ECHEC.json").exists()
    assert not (relance / "projet/data/capture").exists()
    copie = _photographie_archive(relance / "archive")
    assert set(copie) == set(avant)
    for nom in avant:
        assert copie[nom][0] == avant[nom][0]
        assert (relance / "archive" / nom).stat().st_nlink == 1
    for nom in parcours.CSV_PAR_URL.values():
        assert (relance / "projet/data/relecture" / nom).read_bytes() == (sortie / "projet/data/relecture" / nom).read_bytes()
        assert (relance / "pipeline/data" / nom).read_bytes() == (relance / "projet/data/relecture" / nom).read_bytes()
    reprise_info = json.loads((relance / "SUCCES.json").read_text(encoding="utf-8"))
    reprise_p = json.loads((relance / "pipeline/provenance_pipeline.json").read_text(encoding="utf-8"))
    parcours.verifier_code(relance, reprise_p)
    reprises, sceau_repris = parcours.verifier_archive(relance / "archive")
    assert reprises == lignes and sceau_repris == sceau
    provenance = json.loads((relance / "projet/data/relecture/provenance.json").read_text(encoding="utf-8"))
    assert [r["recupere_utc"] for r in reprises] == [r["recupere_utc"] for r in provenance["requetes_reussies"]]
    with (relance / "liens_provenance.csv").open(encoding="utf-8", newline="") as f:
        reprises_liens = list(csv.DictReader(f))
    assert [r["recupere_utc"] for r in reprises_liens] == [r["recupere_utc"] for r in lignes]
    assert all(r["manifeste_sha256"] == sceau["sha256_manifeste"] for r in reprises_liens)
    registre_repris = suivi.informations(relance / "pipeline")
    assert registre_repris["alias_champion"] is None
    assert registre_repris["versions"][0]["run_id"] == reprise_info["run_id"]
    assert reprise_info["run_id"] and reprise_info["version"] == "1"


def _photographie_archive(archive):
    """Comparer contenu, identité et dates de modification sans compter l'accès en lecture."""
    return {
        str(f.relative_to(archive)): (f.read_bytes(), f.stat().st_ino, f.stat().st_mtime_ns)
        for f in sorted(archive.rglob("*")) if f.is_file() and not f.is_symlink()
    }


def test_copie_archive_neuve_integre_et_dates_originales(tmp_path, monkeypatch):
    monkeypatch.setattr(parcours, "maintenant", lambda: "2001-02-03T04:05:06Z")
    _, source, _, _, _ = capture(tmp_path, monkeypatch)
    avant = _photographie_archive(source)
    cible = tmp_path / "nouvelle_archive"
    parcours.copier_archive(source, cible)
    assert _photographie_archive(source) == avant
    copie = _photographie_archive(cible)
    assert set(copie) == set(avant)
    for nom in avant:
        assert copie[nom][0] == avant[nom][0]
        assert (cible / nom).stat().st_nlink == 1
        assert not (cible / nom).is_symlink()
    assert all(r["recupere_utc"] == "2001-02-03T04:05:06Z"
               for r in parcours.verifier_archive(cible)[0])
    relecteur = parcours.SessionRelecture(cible)
    _, provenance = extraction.extraire("copie", "2023-01", "2023-01", session=relecteur)
    relecteur.finir()
    assert all(t["recupere_utc"] == "2001-02-03T04:05:06Z"
               for t in provenance["requetes_reussies"])
    assert _photographie_archive(source) == avant


def test_copie_sans_ecraser_et_sans_liens(tmp_path, monkeypatch):
    _, source, _, _, _ = capture(tmp_path, monkeypatch)
    cible = tmp_path / "cible"
    cible.mkdir()
    (cible / "intact").write_bytes(b"original")
    with pytest.raises(FileExistsError):
        parcours.copier_archive(source, cible)
    assert (cible / "intact").read_bytes() == b"original"
    lien = tmp_path / "alias"
    try:
        lien.symlink_to(source, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Liens symboliques indisponibles")
    with pytest.raises(ValueError, match="li"):
        parcours.copier_archive(lien, tmp_path / "nouveau")
    parent_lie = tmp_path / "parent-lie"
    try:
        parent_lie.symlink_to(tmp_path, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Liens symboliques indisponibles")
    with pytest.raises(ValueError, match="li"):
        parcours.copier_archive(parent_lie / "archive", tmp_path / "nouveau")
    assert not (tmp_path / "nouveau").exists()


def test_lien_physique_entree_refuse(tmp_path, monkeypatch):
    import os
    _, source, _, _, _ = capture(tmp_path, monkeypatch)
    fichier = source / "reponses/000001.bin"
    try:
        os.link(fichier, tmp_path / "autre-nom")
    except (OSError, NotImplementedError):
        pytest.skip("Liens physiques indisponibles")
    with pytest.raises(ValueError, match="lien"):
        parcours.copier_archive(source, tmp_path / "copie")
    assert not (tmp_path / "copie").exists()


def test_mutation_source_durant_copie_detectee(tmp_path, monkeypatch):
    _, source, _, _, _ = capture(tmp_path, monkeypatch)
    copie_fixe = pipeline.copier_fixe
    def copie_et_mutation(src, dst):
        resultat = copie_fixe(src, dst)
        if src.name == "000001.bin":
            (source / "reponses" / "inattendu").write_bytes(b"mutation concurrente")
        return resultat
    monkeypatch.setattr(pipeline, "copier_fixe", copie_et_mutation)
    with pytest.raises(ValueError, match="trop|absente"):
        parcours.copier_archive(source, tmp_path / "copie")


@pytest.mark.parametrize("cas", [
    "octets", "date_manifeste", "sceau", "manquant_physique", "surplus_physique",
    "manquant_logique", "surplus_logique", "parametre", "debut", "fin",
])
def test_mode_archive_refuse_incoherences_avant_pipeline(tmp_path, monkeypatch, cas):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    if cas == "octets":
        (archive / "reponses/000001.bin").write_bytes("altération".encode("utf-8"))
    elif cas == "date_manifeste":
        chemin = archive / "manifeste.jsonl"
        chemin.write_bytes(chemin.read_bytes().replace(b'"recupere_utc":"', b'"recupere_utc":"2099-', 1))
    elif cas == "sceau":
        (archive / "capture_terminee.json").unlink()
    elif cas == "manquant_physique":
        (archive / "reponses/000001.bin").unlink()
    elif cas == "surplus_physique":
        (archive / "reponses/999999.bin").write_bytes(b"en trop")
    elif cas == "manquant_logique":
        lignes, _ = parcours.verifier_archive(archive)
        (archive / lignes[-1]["chemin_relatif"]).unlink()
        modifier_manifeste(archive, lambda lignes: lignes.pop())
    elif cas == "surplus_logique":
        lignes, _ = parcours.verifier_archive(archive)
        derniere = lignes[-1].copy()
        derniere["ordre"] += 1
        derniere["chemin_relatif"] = f"reponses/{derniere['ordre']:06d}.bin"
        (archive / derniere["chemin_relatif"]).write_bytes((archive / lignes[-1]["chemin_relatif"]).read_bytes())
        modifier_manifeste(archive, lambda lignes: lignes.append(derniere))
    elif cas == "parametre":
        def modifier(lignes):
            lignes[0]["parametres"]["where"] += " AND 1=1"
            lignes[0]["url_preparee"] = parcours.verifier_requete(lignes[0]["url_publique"], lignes[0]["parametres"])[1]
        modifier_manifeste(archive, modifier)
    avant = _photographie_archive(archive)
    sortie = tmp_path / "relance"
    projet = sortie / "projet"
    (projet / "data").mkdir(parents=True)
    monkeypatch.setattr(parcours, "RACINE", projet)
    monkeypatch.setattr(extraction, "RACINE", projet)
    monkeypatch.setattr(pipeline, "RACINE", projet)
    monkeypatch.setattr(pipeline, "interdire_reseau", lambda: None)  # fixture bloque les sockets réels
    monkeypatch.setattr(requests, "Session", lambda: pytest.fail("Session réseau créée en relecture"))
    monkeypatch.setattr(pipeline, "executer", lambda *_: pytest.fail("Pipeline démarré sur archive invalide"))
    debut = "2022-12" if cas == "debut" else "2023-01"
    fin = "2023-02" if cas == "fin" else "2023-01"
    with pytest.raises((ValueError, FileNotFoundError)):
        parcours.parcourir(sortie, debut, fin, None, archive_source=archive)
    assert _photographie_archive(archive) == avant
    assert not (sortie / "SUCCES.json").exists()


def test_relecture_bloquee_avant_extraction_dans_un_processus(tmp_path, monkeypatch):
    import subprocess
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    sortie = tmp_path / "relance"
    (sortie / "projet/data").mkdir(parents=True)
    script = r'''
import socket, sys
from pathlib import Path
import requests
from src import extraction as e, parcours_brut as p, pipeline
sortie, archive = map(Path, sys.argv[1:])
p.RACINE = e.RACINE = pipeline.RACINE = sortie / "projet"
e.PAGE = 2
def aucune_session(*args, **kwargs): raise AssertionError("session réseau interdite")
requests.Session = aucune_session
class Stop(Exception): pass
def examiner(*args, **kwargs):
    assert isinstance(kwargs["session"], p.SessionRelecture)
    actions = (lambda: socket.getaddrinfo("example.invalid", 80),
               lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("127.0.0.1", 9)))
    for action in actions:
        try: action()
        except RuntimeError as exc: assert "réseau interdit" in str(exc)
        else: raise AssertionError("blocage absent avant extraction")
    raise Stop()
e.extraire = examiner
try: p.parcourir(sortie, "2023-01", "2023-01", None, archive_source=archive)
except Stop: pass
else: raise AssertionError("extraction non appelée")
'''
    resultat = subprocess.run([sys.executable, "-B", "-c", script, str(sortie), str(archive)],
                               cwd=parcours.RACINE, capture_output=True, text=True)
    assert resultat.returncode == 0, resultat.stderr


def test_sortie_existante_refusee_en_mode_archive(tmp_path, monkeypatch):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    avant = _photographie_archive(archive)
    with pytest.raises(ValueError, match="hors de l'archive source"):
        parcours.copier_archive(archive, archive / "copie")
    with pytest.raises(ValueError, match="hors de l'archive source"):
        parcours.executer(archive / "nouvelle-sortie", "2023-01", "2023-01", archive=archive)
    assert not (archive / "copie").exists()
    assert not (archive / "nouvelle-sortie").exists()
    sortie = tmp_path / "existant"
    sortie.mkdir()
    (sortie / "preuve").write_bytes(b"intact")
    with pytest.raises(FileExistsError):
        parcours.executer(sortie, "2023-01", "2023-01", archive=archive)
    assert (sortie / "preuve").read_bytes() == b"intact"
    assert _photographie_archive(archive) == avant


def test_cli_archive_dates_incompatibles_avec_marqueur_echec(tmp_path, monkeypatch):
    import subprocess
    pytest.importorskip("mlflow")
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    avant = _photographie_archive(archive)
    sortie = tmp_path / "echec-relecture"
    commande = [sys.executable, "-B", "-m", "src.parcours_brut", "--sortie", str(sortie),
                "--debut", "2023-01", "--fin", "2023-02", "--archive", str(archive)]
    resultat = subprocess.run(commande, cwd=parcours.RACINE, capture_output=True, text=True)
    assert resultat.returncode == 1, resultat.stderr
    assert (sortie / "ECHEC.json").is_file() and not (sortie / "SUCCES.json").exists()
    assert not (sortie / "pipeline").exists()
    assert _photographie_archive(archive) == avant


@pytest.mark.parametrize("cas", ["date_texte", "date_civile", "date_sceau", "type_url", "ordre_reel"])
def test_manifeste_et_sceau_stricts_meme_rescelles(tmp_path, monkeypatch, cas):
    _, archive, _, _, _ = capture(tmp_path, monkeypatch)
    if cas == "date_sceau":
        chemin = archive / "capture_terminee.json"
        sceau = json.loads(chemin.read_text(encoding="utf-8"))
        sceau["termine_utc"] = "2001-02-30T04:05:06Z"
        chemin.write_bytes(parcours.json_bytes(sceau))
    else:
        def modifier(lignes):
            if cas == "date_texte":
                lignes[0]["recupere_utc"] = "2001-02-03Z"
            elif cas == "date_civile":
                lignes[0]["recupere_utc"] = "2001-02-30T04:05:06Z"
            elif cas == "type_url":
                lignes[0]["url_publique"] = []
            else:
                lignes[0]["ordre"] = 1.0
        modifier_manifeste(archive, modifier)
    with pytest.raises(ValueError):
        parcours.copier_archive(archive, tmp_path / "copie")
    assert not (tmp_path / "copie").exists()


def test_mutation_copie_detectee_sans_toucher_source(tmp_path, monkeypatch):
    _, source, _, _, _ = capture(tmp_path, monkeypatch)
    avant = _photographie_archive(source)
    copier = pipeline.copier_fixe
    def copier_et_alterer(src, dst):
        resultat = copier(src, dst)
        if dst.name == "000001.bin":
            dst.write_bytes(b"copie alteree")
        return resultat
    monkeypatch.setattr(pipeline, "copier_fixe", copier_et_alterer)
    with pytest.raises(ValueError, match="SHA-256"):
        parcours.copier_archive(source, tmp_path / "copie")
    assert _photographie_archive(source) == avant
