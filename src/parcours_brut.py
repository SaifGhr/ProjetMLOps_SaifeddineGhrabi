"""Capture publique, relecture stricte puis pipeline et registre MLflow locaux.

Ne reprend jamais une sortie existante. Un statut sans marqueur SUCCES est
incomplet, même en cas d'arrêt brutal. Les empreintes ne sont pas des signatures.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

import requests

from . import extraction, pipeline

RACINE = Path(__file__).resolve().parents[1]
CODE = (*pipeline.CODE, "src/extraction.py", "src/parcours_brut.py")
CSV_PAR_URL = {
    extraction.PROVINCE: "province_horaire.csv",
    extraction.MENSUEL: "totaux_mensuels_sources.csv",
    extraction.METEO: "temperatures_prevues_sources.csv",
}
PARAMETRES = {
    extraction.PROVINCE: {"select", "delimiter", "order_by", "timezone", "where"},
    extraction.MENSUEL: {"select", "where", "order_by", "limit", "offset"},
    extraction.METEO: {"latitude", "longitude", "hourly", "models", "timezone",
                       "temperature_unit", "timeformat", "start_date", "end_date"},
}


def maintenant():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def json_bytes(objet):
    return (json.dumps(objet, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def empreinte(contenu):
    return hashlib.sha256(contenu).hexdigest()


def ecrire_neuf(chemin, contenu):
    with Path(chemin).open("xb") as fichier:
        fichier.write(contenu)
        fichier.flush()
        os.fsync(fichier.fileno())


def publier_succes(chemin, contenu):
    """Publier le résultat complet après l'écriture d'un fichier temporaire."""
    chemin = Path(chemin)
    temporaire = chemin.with_name(chemin.name + ".partiel")
    if chemin.exists():
        raise FileExistsError("Un résultat de succès existe déjà.")
    ecrire_neuf(temporaire, contenu)
    os.rename(temporaire, chemin)


def _json_strict(contenu):
    def objet(paires):
        d = {}
        for cle, valeur in paires:
            if cle in d:
                raise ValueError("Clé JSON dupliquée dans l'archive.")
            d[cle] = valeur
        return d
    def non_fini(_):
        raise ValueError("Nombre JSON non fini interdit.")
    return json.loads(contenu, object_pairs_hook=objet, parse_constant=non_fini)


def verifier_requete(url, params):
    # Aucune URL libre, ni authentification, ni paramètre ajouté à la requête.
    if not isinstance(url, str) or url not in PARAMETRES or not isinstance(params, dict) or set(params) != PARAMETRES[url]:
        raise ValueError("Endpoint ou paramètres non autorisés.")
    if any(not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (str, int, float)) for k, v in params.items()):
        raise ValueError("Type de paramètre non autorisé.")
    # Ne pas enregistrer accidentellement des secrets dans des paramètres publics.
    if any(re.search(r"password|passwd|secret|token|credential|api[_-]?key|mot[_-]?de[_-]?passe", k, re.I) for k in params):
        raise ValueError("Paramètre sensible interdit.")
    normalises = _json_strict(json_bytes(params))
    preparee = requests.Request("GET", url, params=normalises).prepare().url
    return normalises, preparee


class SessionArchive:
    """Envelopper la session ; archiver chaque response.content 2xx avant usage."""
    def __init__(self, session, archive):
        self.session = session
        self.archive = Path(archive)
        self.archive.mkdir()
        (self.archive / "reponses").mkdir()
        self.journal = (self.archive / "manifeste.jsonl").open("xb")
        self.compte = 0

    def get(self, url, *, params, timeout, allow_redirects):
        params, url_preparee = verifier_requete(url, params)
        if timeout != extraction.TIMEOUT or allow_redirects is not False:
            raise ValueError("Options réseau inattendues.")
        r = self.session.get(url, params=params, timeout=timeout, allow_redirects=False)
        if isinstance(r.status_code, int) and not isinstance(r.status_code, bool) and 200 <= r.status_code < 300:
            contenu = r.content
            if not isinstance(contenu, bytes):
                raise ValueError("Contenu de réponse non binaire.")
            numero = self.compte + 1
            relatif = f"reponses/{numero:06d}.bin"
            ecrire_neuf(self.archive / relatif, contenu)
            ligne = {"ordre": numero, "url_publique": url, "parametres": params,
                     "url_preparee": url_preparee, "recupere_utc": maintenant(),
                     "statut_http": r.status_code, "chemin_relatif": relatif,
                     "octets": len(contenu), "sha256": empreinte(contenu)}
            self.journal.write(json_bytes(ligne))
            self.journal.flush()
            os.fsync(self.journal.fileno())
            self.compte = numero
        return r

    def fermer(self):
        self.journal.close()


def sceller_capture(archive, provenance):
    """Ne sceller qu'après le retour normal de l'extraction et ses traces complètes."""
    archive = Path(archive)
    brut = (archive / "manifeste.jsonl").read_bytes()
    lignes = [_json_strict(l) for l in brut.splitlines()]
    traces = provenance["requetes_reussies"]
    if len(lignes) != len(traces) or not lignes:
        raise ValueError("Nombre de réponses et de traces incohérent.")
    for r, trace in zip(lignes, traces):
        if (r["url_preparee"], r["sha256"], r["octets"], r["statut_http"]) != (
            trace["url"], trace["sha256_reponse"], trace["octets"], trace["statut_http"]
        ):
            raise ValueError("Trace de capture incohérente.")
    sceau = {"format": 1, "statut": "terminee", "termine_utc": maintenant(),
             "nombre_reponses": len(lignes), "sha256_manifeste": empreinte(brut)}
    ecrire_neuf(archive / "capture_terminee.json", json_bytes(sceau))


def fichier_sur(racine, relatif):
    """Chemin relatif fixe, sans lien, y compris les parents sous racine."""
    racine = Path(racine).resolve(strict=True)
    if not isinstance(relatif, str) or not re.fullmatch(r"reponses/[0-9]{6}\.bin", relatif):
        raise ValueError("Chemin d'archive interdit.")
    dossier = racine / "reponses"
    fichier = racine / relatif
    if _est_lien(dossier) or not dossier.is_dir() or not _fichier_regulier_sans_lien(fichier):
        raise ValueError("Fichier brut manquant ou lien interdit.")
    if not fichier.resolve(strict=True).is_relative_to(racine):
        raise ValueError("Fichier brut hors archive.")
    return fichier


def _est_lien(chemin):
    return chemin.is_symlink() or (hasattr(chemin, "is_junction") and chemin.is_junction())


def _fichier_regulier_sans_lien(chemin):
    if _est_lien(chemin):
        return False
    try:
        info = chemin.stat()
    except FileNotFoundError:
        return False
    # Un lien physique partagerait les octets avec un chemin extérieur.
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _chemin_archive_sans_lien(archive):
    archive = Path(archive).expanduser().absolute()
    if ".." in archive.parts:
        raise ValueError("Chemin d'archive invalide.")
    if any(_est_lien(p) for p in (archive, *archive.parents)):
        raise ValueError("Archive ou parent lié interdit.")
    return archive


def _verifier_date_utc(valeur):
    if not isinstance(valeur, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z", valeur):
        raise ValueError("Date UTC invalide.")
    datetime.fromisoformat(valeur[:-1] + "+00:00")


def verifier_archive(archive):
    """Vérifier le sceau, tous les octets, l'ordre, et l'absence de fichiers en trop."""
    archive = _chemin_archive_sans_lien(archive)
    if not archive.is_dir():
        raise ValueError("Archive absente ou lien interdit.")
    for nom in ("manifeste.jsonl", "capture_terminee.json"):
        if not _fichier_regulier_sans_lien(archive / nom):
            raise ValueError("Manifeste ou sceau absent, non régulier ou lié.")
    if {p.name for p in archive.iterdir()} != {"reponses", "manifeste.jsonl", "capture_terminee.json"}:
        raise ValueError("Contenu inattendu dans l'archive.")
    brut = (archive / "manifeste.jsonl").read_bytes()
    sceau = _json_strict((archive / "capture_terminee.json").read_bytes())
    if (not isinstance(sceau, dict) or set(sceau) != {"format", "statut", "termine_utc", "nombre_reponses", "sha256_manifeste"}
        or type(sceau["format"]) is not int or sceau["format"] != 1 or sceau["statut"] != "terminee" or sceau["sha256_manifeste"] != empreinte(brut)
        or not brut.endswith(b"\n")):
        raise ValueError("Sceau ou manifeste invalide.")
    _verifier_date_utc(sceau["termine_utc"])
    lignes = [_json_strict(l) for l in brut.splitlines()]
    if not lignes or type(sceau["nombre_reponses"]) is not int or sceau["nombre_reponses"] != len(lignes):
        raise ValueError("Compte des réponses invalide.")
    noms = set()
    for i, ligne in enumerate(lignes, 1):
        if not isinstance(ligne, dict) or set(ligne) != {"ordre", "url_publique", "parametres", "url_preparee", "recupere_utc", "statut_http", "chemin_relatif", "octets", "sha256"}:
            raise ValueError("Enregistrement d'archive invalide.")
        params, url = verifier_requete(ligne["url_publique"], ligne["parametres"])
        if type(ligne["ordre"]) is not int or ligne["ordre"] != i or ligne["chemin_relatif"] != f"reponses/{i:06d}.bin" or ligne["url_preparee"] != url:
            raise ValueError("Ordre, URL ou chemin d'archive incohérent.")
        if not isinstance(ligne["statut_http"], int) or isinstance(ligne["statut_http"], bool) or not 200 <= ligne["statut_http"] < 300:
            raise ValueError("Statut archivé invalide.")
        _verifier_date_utc(ligne["recupere_utc"])
        if not isinstance(ligne["octets"], int) or isinstance(ligne["octets"], bool) or ligne["octets"] < 0 or not isinstance(ligne["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", ligne["sha256"]):
            raise ValueError("Taille ou empreinte invalide.")
        contenu = fichier_sur(archive, ligne["chemin_relatif"]).read_bytes()
        if len(contenu) != ligne["octets"] or empreinte(contenu) != ligne["sha256"]:
            raise ValueError("Taille ou SHA-256 d'une réponse incorrect.")
        noms.add(Path(ligne["chemin_relatif"]).name)
    if {p.name for p in (archive / "reponses").iterdir()} != noms:
        raise ValueError("Réponse archivée en trop ou absente.")
    return lignes, sceau


def copier_archive(source, destination):
    """Copier une archive valide en fichiers neufs et vérifier les deux côtés.

    Les métadonnées JSONL et le sceau sont copiés octet pour octet, notamment
    les dates originales ; aucune extraction ni réécriture du manifeste.
    """
    source = _chemin_archive_sans_lien(source)
    destination = _chemin_archive_sans_lien(destination)
    if destination == source or destination.is_relative_to(source):
        raise ValueError("La copie doit être hors de l'archive source.")
    lignes, sceau = verifier_archive(source)
    manifeste_brut = (source / "manifeste.jsonl").read_bytes()
    sceau_brut = (source / "capture_terminee.json").read_bytes()
    destination.mkdir()  # jamais de réutilisation, même en cas de lien
    (destination / "reponses").mkdir()
    for relatif in ("manifeste.jsonl", "capture_terminee.json",
                    *(ligne["chemin_relatif"] for ligne in lignes)):
        pipeline.copier_fixe(source / relatif, destination / relatif)
    for archive in (source, destination):
        lignes_apres, sceau_apres = verifier_archive(archive)
        if (lignes_apres != lignes or sceau_apres != sceau
                or (archive / "manifeste.jsonl").read_bytes() != manifeste_brut
                or (archive / "capture_terminee.json").read_bytes() != sceau_brut):
            raise ValueError("Archive modifiée pendant sa copie.")


class SessionRelecture:
    """Aucune possibilité d'appel réseau : aucune session requests n'est créée."""
    def __init__(self, archive):
        self.archive = Path(archive)
        self.lignes, self.sceau = verifier_archive(self.archive)
        self.position = 0

    def get(self, url, *, params, timeout, allow_redirects):
        params, url_preparee = verifier_requete(url, params)
        if timeout != extraction.TIMEOUT or allow_redirects is not False:
            raise ValueError("Options de relecture inattendues.")
        if self.position >= len(self.lignes):
            raise ValueError("Réponse manquante dans l'archive.")
        ligne = self.lignes[self.position]
        if ligne["url_publique"] != url or json_bytes(ligne["parametres"]) != json_bytes(params) or ligne["url_preparee"] != url_preparee:
            raise ValueError("Ordre, URL ou paramètres incompatibles avec l'archive.")
        contenu = fichier_sur(self.archive, ligne["chemin_relatif"]).read_bytes()
        if len(contenu) != ligne["octets"] or empreinte(contenu) != ligne["sha256"]:
            raise ValueError("Taille ou SHA-256 incorrect pendant la relecture.")
        r = requests.Response()
        r.status_code = ligne["statut_http"]
        r._content = contenu
        r.headers = requests.structures.CaseInsensitiveDict()
        r.url = url_preparee
        r._recupere_utc_archive = ligne["recupere_utc"]
        self.position += 1
        return r

    def finir(self):
        if self.position != len(self.lignes):
            raise ValueError("Réponses non consommées dans l'archive.")
        lignes, sceau = verifier_archive(self.archive)
        if lignes != self.lignes or sceau != self.sceau:
            raise ValueError("Archive modifiée pendant la relecture.")


def verifier_csv(dossier, provenance):
    fichiers = provenance["fichiers"]
    noms = set(CSV_PAR_URL.values())
    if set(fichiers) != noms:
        raise ValueError("Jeu de CSV inattendu.")
    for nom in noms:
        fichier = Path(dossier) / nom
        if fichier.is_symlink() or not fichier.is_file() or pipeline.empreinte(fichier) != fichiers[nom]["sha256"]:
            raise ValueError("CSV manquant ou empreinte incorrecte.")


def _copier_sources_rejouees(projet, capture, replay, provenance_capture, provenance_replay):
    if capture is not None:
        verifier_csv(capture, provenance_capture)
    verifier_csv(replay, provenance_replay)
    for nom in CSV_PAR_URL.values():
        if capture is not None and provenance_capture["fichiers"][nom]["sha256"] != provenance_replay["fichiers"][nom]["sha256"]:
            raise ValueError("CSV de capture et de relecture différents.")
        copie = pipeline.copier_fixe(replay / nom, projet / "data" / nom)
        if copie["sha256"] != provenance_replay["fichiers"][nom]["sha256"]:
            raise ValueError("Copie du CSV rejoué incorrecte.")
    pipeline.copier_fixe(replay / "provenance.json", projet / "data" / "provenance.json")


def _verifier_pipeline(sortie_pipeline, replay, provenance_replay):
    dossier = Path(sortie_pipeline)
    p = _json_strict((dossier / "provenance_pipeline.json").read_bytes())
    e = _json_strict((dossier / "enregistrement_mlflow.json").read_bytes())
    if p["statut"] != "termine" or not p["mlflow_demande"] or e["alias_modifie"] is not False:
        raise ValueError("Pipeline ou enregistrement MLflow incomplet.")
    for nom in CSV_PAR_URL.values():
        relatif = "data/" + nom
        h = provenance_replay["fichiers"][nom]["sha256"]
        if pipeline.empreinte(replay / nom) != h or p["fichiers_copies"][relatif]["sha256"] != h or pipeline.empreinte(dossier / relatif) != h:
            raise ValueError("Le CSV consommé ne correspond pas à la relecture.")
    for nom in ("artefacts/modele.joblib", "data/municipal/historique_synthetique.csv"):
        if p["produits"][nom]["sha256"] != pipeline.empreinte(dossier / nom):
            raise ValueError("Produit du pipeline incohérent.")
    if e["sha256_modele"] != p["produits"]["artefacts/modele.joblib"]["sha256"]:
        raise ValueError("Empreinte du modèle enregistré incohérente.")
    return p, e


def _ajouter_liens_mlflow(sortie, lignes, sceau, provenance, p, e):
    """Vérifier le registre local réel et y joindre la table de correspondance."""
    from . import suivi
    dossier = sortie / "pipeline"
    client, origine = suivi.initialiser(dossier)
    if e["origine_id"] != origine["id"]:
        raise ValueError("Origine MLflow incohérente.")
    version = client.get_model_version(e["modele"], e["version"])
    run = client.get_run(e["run_id"])
    if version.run_id != e["run_id"] or version.status != "READY" or version.tags.get("bundle_sha256") != e["sha256_modele"] or run.info.status != "FINISHED":
        raise ValueError("Version MLflow incohérente ou non terminée.")
    racine_art = (dossier / "mlruns" / "artifacts").resolve(strict=True)
    art_run = Path(suivi.local_file_uri_to_path(run.info.artifact_uri)).resolve(strict=True)
    art_modele = Path(suivi.local_file_uri_to_path(version.source)).resolve(strict=True)
    if not art_run.is_relative_to(racine_art) or not art_modele.is_relative_to(art_run) or not art_modele.is_file() or pipeline.empreinte(art_modele) != e["sha256_modele"]:
        raise ValueError("Artefact MLflow de modèle non local ou incohérent.")
    for nom in CSV_PAR_URL.values():
        copie = art_run / "sources" / "data" / nom
        if not copie.is_file() or not copie.resolve().is_relative_to(art_run) or pipeline.empreinte(copie) != provenance["fichiers"][nom]["sha256"]:
            raise ValueError("CSV archivé dans MLflow incohérent.")
    if (art_run / "provenance_brut").exists():
        raise FileExistsError("Provenance brute MLflow déjà présente.")
    liaison = sortie / "liens_provenance.csv"
    champs = ["ordre_reponse", "url_publique", "parametres_json", "recupere_utc", "reponse_chemin", "reponse_octets", "reponse_sha256", "manifeste_sha256", "csv_relecture", "csv_pipeline", "csv_sha256", "historique_sha256", "modele_sha256", "mlflow_run_id", "mlflow_modele", "mlflow_version"]
    with liaison.open("x", encoding="utf-8", newline="") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=champs, lineterminator="\n")
        writer.writeheader()
        for r in lignes:
            nom = CSV_PAR_URL[r["url_publique"]]
            writer.writerow({"ordre_reponse": r["ordre"], "url_publique": r["url_publique"],
                "parametres_json": json_bytes(r["parametres"]).decode("utf-8").strip(),
                "recupere_utc": r["recupere_utc"], "reponse_chemin": "archive/" + r["chemin_relatif"],
                "reponse_octets": r["octets"], "reponse_sha256": r["sha256"],
                "manifeste_sha256": sceau["sha256_manifeste"], "csv_relecture": "projet/data/relecture/" + nom,
                "csv_pipeline": "pipeline/data/" + nom, "csv_sha256": provenance["fichiers"][nom]["sha256"],
                "historique_sha256": p["produits"]["data/municipal/historique_synthetique.csv"]["sha256"],
                "modele_sha256": e["sha256_modele"], "mlflow_run_id": e["run_id"],
                "mlflow_modele": e["modele"], "mlflow_version": e["version"]})
    for fichier in (liaison, sortie / "archive" / "manifeste.jsonl", sortie / "archive" / "capture_terminee.json"):
        client.log_artifact(e["run_id"], str(fichier), artifact_path="provenance_brut")
        copie = art_run / "provenance_brut" / fichier.name
        if not copie.is_file() or pipeline.empreinte(copie) != pipeline.empreinte(fichier):
            raise ValueError("Copie MLflow de la provenance incorrecte.")
    client.set_tag(e["run_id"], "archive_manifeste_sha256", sceau["sha256_manifeste"])
    client.set_tag(e["run_id"], "liaisons_sha256", pipeline.empreinte(liaison))
    return {"run_id": e["run_id"], "modele": e["modele"], "version": e["version"],
            "sha256_modele": e["sha256_modele"], "sha256_liaisons": pipeline.empreinte(liaison)}


def parcourir(sortie, debut, fin, session, archive_source=None):
    """Exécuter depuis l'instantané ; session injectée pour une capture."""
    sortie = Path(sortie).resolve(strict=True)
    projet = sortie / "projet"
    if projet.resolve() != RACINE or extraction.RACINE.resolve() != projet.resolve() or pipeline.RACINE.resolve() != projet.resolve():
        raise ValueError("Les modules doivent provenir de l'instantané isolé.")
    archive = sortie / "archive"
    if archive_source is None:
        if session is None:
            raise ValueError("Une session de capture est requise.")
        enregistreur = SessionArchive(session, archive)
        try:
            capture, prov_capture = extraction.extraire("capture", debut, fin, session=enregistreur)
        finally:
            enregistreur.fermer()
        sceller_capture(archive, prov_capture)
        # Défense supplémentaire dès la fin de la capture.
        pipeline.interdire_reseau()
    else:
        if session is not None:
            raise ValueError("Aucune session réseau en mode archive.")
        # Aussi pour les appelants directs de parcourir, avant vérification et extraction.
        pipeline.interdire_reseau()
        copier_archive(archive_source, archive)
        capture = prov_capture = None
    relecteur = SessionRelecture(archive)
    replay, prov_replay = extraction.extraire("relecture", debut, fin, session=relecteur)
    relecteur.finir()
    _copier_sources_rejouees(projet, capture, replay, prov_capture, prov_replay)
    if pipeline.executer(sortie / "pipeline") != 0:
        raise RuntimeError("Pipeline réel en échec ; voir pipeline/journal.log.")
    p, e = _verifier_pipeline(sortie / "pipeline", replay, prov_replay)
    lignes, sceau = verifier_archive(archive)
    if lignes != relecteur.lignes or sceau != relecteur.sceau:
        raise ValueError("Archive modifiée après relecture.")
    info = _ajouter_liens_mlflow(sortie, lignes, sceau, prov_replay, p, e)
    # Une ultime vérification interdit de déclarer une archive corrompue réussie.
    lignes_finales, sceau_final = verifier_archive(archive)
    if lignes_finales != lignes or sceau_final != sceau:
        raise ValueError("Archive modifiée pendant l'enregistrement.")
    verifier_csv(replay, prov_replay)
    _verifier_pipeline(sortie / "pipeline", replay, prov_replay)
    return info


def _verifier_parent(chemin):
    chemin = Path(chemin).expanduser().absolute()
    if ".." in chemin.parts or not chemin.name:
        raise ValueError("Chemin de sortie invalide.")
    parent = chemin.parent
    if not parent.is_dir():
        raise ValueError("Le parent de sortie doit déjà exister.")
    for p in (parent, *parent.parents):
        if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
            raise ValueError("Un parent de la sortie est un lien ou une jonction.")
    parent = parent.resolve(strict=True)
    if parent == RACINE or parent.is_relative_to(RACINE):
        raise ValueError("La sortie doit être distincte du projet source.")
    return parent / chemin.name


def _instantane(projet, sortie):
    projet.mkdir()
    (projet / "data").mkdir()
    copies = {}
    for relatif in CODE:
        source = RACINE / relatif
        if source.is_symlink() or not source.is_file():
            raise ValueError("Code source absent ou lien interdit.")
        info = pipeline.copier_fixe(source, projet / relatif)
        copies[relatif] = {"sha256": info["sha256"], "octets": info["octets"]}
    for relatif in ("requirements.txt", "README.md"):
        source = RACINE / relatif
        if source.is_file() and not source.is_symlink():
            info = pipeline.copier_fixe(source, projet / relatif)
            copies[relatif] = {"sha256": info["sha256"], "octets": info["octets"]}
    ecrire_neuf(sortie / "code_copie.json", json_bytes({"format": 1, "fichiers": copies}))


def verifier_code(sortie, provenance_pipeline=None):
    """Contrôler l'instantané et, le cas échéant, les copies du vrai pipeline."""
    sortie = Path(sortie)
    fichier = sortie / "code_copie.json"
    if fichier.is_symlink() or not fichier.is_file():
        raise ValueError("Manifeste de code absent ou lien interdit.")
    document = _json_strict(fichier.read_bytes())
    if not isinstance(document, dict) or document.get("format") != 1 or not isinstance(document.get("fichiers"), dict):
        raise ValueError("Manifeste de code invalide.")
    fichiers = document["fichiers"]
    # Accepter aussi le chemin d'un document figurant dans des instantanés existants.
    if not set(CODE).issubset(fichiers) or not set(fichiers).issubset(set(CODE) | {"requirements.txt", "README.md", "docs/SOURCES.md"}):
        raise ValueError("Liste de code incorrecte.")
    for relatif, info in fichiers.items():
        chemin = sortie / "projet" / relatif
        if chemin.is_symlink() or not chemin.is_file() or not isinstance(info, dict):
            raise ValueError("Code manquant ou lien interdit.")
        if chemin.stat().st_size != info.get("octets") or pipeline.empreinte(chemin) != info.get("sha256"):
            raise ValueError("Empreinte du code copié incorrecte.")
        if provenance_pipeline is not None and relatif in pipeline.CODE:
            copie = sortie / "pipeline" / relatif
            if copie.is_symlink() or not copie.is_file() or pipeline.empreinte(copie) != info["sha256"] or provenance_pipeline["fichiers_copies"][relatif]["sha256"] != info["sha256"]:
                raise ValueError("Code utilisé par le pipeline incohérent.")
    return document


def executer(sortie, debut, fin, archive=None):
    extraction.bornes(debut, fin)
    if archive is not None:
        # Garder le chemin lexical pour pouvoir refuser les liens dans le sous-processus.
        archive = _chemin_archive_sans_lien(archive)
    sortie = _verifier_parent(sortie)
    if archive is not None and (sortie == archive or sortie.is_relative_to(archive)):
        raise ValueError("La sortie doit être hors de l'archive source.")
    sortie.mkdir()  # réservation atomique : aucun dossier, fichier ou lien existant
    ecrire_neuf(sortie / "EN_COURS.json", json_bytes({"debut_utc": maintenant(), "debut": debut, "fin": fin}))
    try:
        _instantane(sortie / "projet", sortie)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("MLFLOW_")}
        env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
        cmd = [sys.executable, "-B", "-m", "src.parcours_brut", "--interne", str(sortie), "--debut", debut, "--fin", fin]
        if archive is not None:
            cmd.extend(["--archive", str(archive)])
        with (sortie / "journal.log").open("x", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=sortie / "projet", env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        resultat = sortie / "resultat.json"
        if code != 0 or not resultat.is_file():
            raise RuntimeError("Exécution incomplète ; consulter journal.log.")
        info = _json_strict(resultat.read_bytes())
        if not isinstance(info, dict) or not info.get("run_id") or not info.get("sha256_modele"):
            raise ValueError("Résultat interne invalide.")
        verifier_archive(sortie / "archive")
        p = _json_strict((sortie / "pipeline" / "provenance_pipeline.json").read_bytes())
        verifier_code(sortie, p)
        publier_succes(sortie / "SUCCES.json", json_bytes({"termine_utc": maintenant(), **info}))
        return 0
    except BaseException as exc:
        ecrire_neuf(sortie / "ECHEC.json", json_bytes({"termine_utc": maintenant(), "type": type(exc).__name__, "message": "Exécution incomplète ; ne pas réutiliser cette sortie."}))
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        print(f"Échec ({type(exc).__name__}) ; consulter {sortie / 'journal.log'} si présent. Recommencer dans un autre dossier.", file=sys.stderr)
        return 1


def main(argv=None):
    parseur = argparse.ArgumentParser(description="Capture publique ou relecture d'archive hors réseau, puis pipeline MLflow isolé sans promotion.")
    parseur.add_argument("--sortie", type=Path, help="Nouveau dossier hors du projet ; parent déjà présent")
    parseur.add_argument("--archive", type=Path, help="Archive brute existante à recopier et rejouer sans téléchargement")
    parseur.add_argument("--debut", required=True, help="Premier mois local inclus AAAA-MM")
    parseur.add_argument("--fin", required=True, help="Dernier mois local inclus AAAA-MM")
    parseur.add_argument("--interne", type=Path, help=argparse.SUPPRESS)
    args = parseur.parse_args(argv)
    try:
        if args.interne is not None:
            sortie = args.interne.resolve(strict=True)
            if args.sortie is not None or sortie / "projet" != RACINE or not (sortie / "EN_COURS.json").is_file():
                raise ValueError("Exécution interne hors instantané interdite.")
            if args.archive is not None:
                # Activé avant les imports complémentaires et toute relecture/extraction.
                pipeline.interdire_reseau()
            verifier_code(sortie)
            # Vérifier les dépendances avant tout téléchargement public.
            for nom in ("pandas", "numpy", "sklearn", "joblib", "threadpoolctl", "mlflow", "sqlalchemy"):
                importlib.import_module(nom)
            if args.archive is not None:
                info = parcourir(sortie, args.debut, args.fin, None, archive_source=args.archive)
            else:
                session = requests.Session()
                session.trust_env = False  # pas de netrc, de proxy ni d'authentification implicite
                try:
                    info = parcourir(sortie, args.debut, args.fin, session)
                finally:
                    session.close()
            p = _json_strict((sortie / "pipeline" / "provenance_pipeline.json").read_bytes())
            verifier_code(sortie, p)
            ecrire_neuf(sortie / "resultat.json", json_bytes(info))
            return 0
        if args.sortie is None:
            parseur.error("--sortie est requis.")
        if args.archive is not None:
            # La vérification finale de l'archive a aussi lieu dans ce processus.
            pipeline.interdire_reseau()
        return executer(args.sortie, args.debut, args.fin, archive=args.archive)
    except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
        # Aucune URL issue d'une erreur réseau ni identifiant n'est imprimé.
        print(f"Échec : {type(exc).__name__} ; vérifier les paramètres, dépendances et journaux.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
