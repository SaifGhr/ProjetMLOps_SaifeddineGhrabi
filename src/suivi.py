"""Suivi MLflow local et registre à promotion explicitement manuelle."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unicodedata
import uuid

import joblib
import numpy as np
import pandas as pd
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from mlflow.utils.file_utils import local_file_uri_to_path

from .validation import lire_donnees, valider

RACINE = Path(__file__).resolve().parents[1]
EXPERIENCE = "municipal_synthetique"
NOM_MODELE = "demande_municipale_synthetique"
ALIAS = "champion"
CHAMPS = ("modele", "nom", "features", "cities", "thresholds_mw", "description")
SOURCES_FACULTATIVES = ("src/synthese.py", "src/commun.py", "data/province_horaire.csv",
                        "data/totaux_mensuels_sources.csv", "data/temperatures_prevues_sources.csv",
                        "data/municipal/exclusions.json")


def sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with chemin.open("rb") as fichier:
        for bloc in iter(lambda: fichier.read(1024 * 1024), b""):
            h.update(bloc)
    return h.hexdigest()


def initialiser(racine: Path) -> tuple[MlflowClient, dict]:
    """Créer ou ouvrir un magasin lié à son chemin absolu et à son identifiant."""
    racine = racine.resolve()
    dossier = racine / "mlruns"
    marqueur = dossier / "origine.json"
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_normalise = os.path.normcase(str(racine))
    origine_creee = False
    if not marqueur.exists():
        if any(dossier.iterdir()):
            raise ValueError("Magasin sans marqueur d'origine : ouverture refusée. Conserver ce dossier et créer un magasin distinct dans un autre répertoire.")
        origine = {"format": 1, "id": str(uuid.uuid4()), "racine_resolue": chemin_normalise,
                   "cree_utc": datetime.now(timezone.utc).isoformat()}
        with marqueur.open("x", encoding="utf-8") as fichier:
            json.dump(origine, fichier, ensure_ascii=False, indent=2)
            fichier.write("\n")
        origine_creee = True
    try:
        origine = json.loads(marqueur.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Marqueur d'origine illisible : magasin non ouvert.") from exc
    if origine.get("format") != 1 or not origine.get("id") or not origine.get("racine_resolue"):
        raise ValueError("Marqueur d'origine invalide : magasin non ouvert.")
    if origine["racine_resolue"] != chemin_normalise:
        raise ValueError("Magasin déplacé ou copié : les chemins des artefacts restent liés à leur origine. Rétablir le chemin initial ou utiliser un magasin neuf isolé ; aucune migration automatique.")
    if not origine_creee and (not (dossier / "mlflow.db").is_file() or (dossier / "mlflow.db").stat().st_size == 0):
        raise ValueError("Base du magasin manquante ou vide : ouverture refusée pour éviter de recréer un registre ambigu.")
    # SQLAlchemy attend trois barres avant un chemin absolu ; les chemins locaux
    # sont transformés en URI de fichier par pathlib pour les artefacts.
    uri = "sqlite:///" + (dossier / "mlflow.db").as_posix()
    for nom in ("mlflow", "alembic", "sqlalchemy"):
        logging.getLogger(nom).setLevel(logging.CRITICAL)
    # Alembic reconfigure ses propres gestionnaires pendant la première création.
    # Ses messages techniques ne doivent pas polluer les événements JSON du CLI.
    niveau_precedent = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    finally:
        logging.disable(niveau_precedent)
    return client, origine


def cle_sure(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode("ascii")
    texte = re.sub(r"[^a-zA-Z0-9_.\-/ ]", "_", texte).strip()
    if len(texte) > 220:
        texte = texte[:200] + "_" + hashlib.sha256(texte.encode()).hexdigest()[:16]
    return texte or "valeur"


def aplatir(objet, prefixe: str) -> dict[str, object]:
    """Aplatir les dictionnaires et listes sans modifier les valeurs."""
    resultat = {}

    def visiter(valeur, chemin):
        if isinstance(valeur, np.ndarray):
            valeur = valeur.tolist()
        if isinstance(valeur, np.generic):
            valeur = valeur.item()
        if isinstance(valeur, dict) and valeur:
            for cle, enfant in valeur.items():
                visiter(enfant, f"{chemin}.{cle}")
        elif isinstance(valeur, (tuple, list)) and valeur:
            for indice, enfant in enumerate(valeur):
                visiter(enfant, f"{chemin}.{indice}")
        else:
            cle = cle_sure(chemin)
            if cle in resultat:
                raise ValueError(f"Deux paramètres produisent la même clé aplatie : {cle}.")
            if isinstance(valeur, (dict, list, tuple)):
                valeur = json.dumps(valeur, ensure_ascii=False)
            if not isinstance(valeur, (str, int, float, bool, type(None))):
                raise ValueError(f"Type de paramètre non pris en charge : {cle}.")
            if isinstance(valeur, float) and not math.isfinite(valeur):
                raise ValueError(f"Paramètre non fini : {cle}.")
            resultat[cle] = valeur
    visiter(objet, prefixe)
    return resultat


def lire_json(chemin: Path):
    def constante_interdite(valeur):
        raise ValueError(f"Nombre JSON non fini interdit : {valeur}.")
    with chemin.open(encoding="utf-8-sig") as fichier:
        return json.load(fichier, parse_constant=constante_interdite)


def interdire_secrets(objet) -> None:
    """Refuser des clés typiques de secrets dans le JSON facultatif."""
    if isinstance(objet, dict):
        for cle, valeur in objet.items():
            if re.search(r"password|passwd|secret|token|credential|api[_-]?key|mot[_-]?de[_-]?passe", str(cle), re.I):
                raise ValueError("Les paramètres synthétiques ne doivent pas contenir de secrets.")
            interdire_secrets(valeur)
    elif isinstance(objet, list):
        for valeur in objet:
            interdire_secrets(valeur)


def litteraux_numeriques(chemin: Path) -> dict:
    """Relever sans exécuter les nombres littéraux et leur position dans le code archivé."""
    try:
        arbre = ast.parse(chemin.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeError) as exc:
        raise ValueError("Le code de synthèse archivé est illisible ou syntaxiquement invalide.") from exc
    nombres = {}

    class Visiteur(ast.NodeVisitor):
        def ajouter(self, noeud, valeur):
            if isinstance(valeur, (int, float)) and not isinstance(valeur, bool):
                if not math.isfinite(valeur):
                    raise ValueError("Littéral numérique non fini dans le générateur.")
                nombres[f"ligne_{noeud.lineno}_colonne_{noeud.col_offset}"] = valeur

        def visit_Constant(self, noeud):
            self.ajouter(noeud, noeud.value)

        def visit_UnaryOp(self, noeud):
            if isinstance(noeud.op, (ast.USub, ast.UAdd)) and isinstance(noeud.operand, ast.Constant):
                valeur = noeud.operand.value
                if isinstance(valeur, (int, float)) and not isinstance(valeur, bool):
                    self.ajouter(noeud, -valeur if isinstance(noeud.op, ast.USub) else valeur)
                    return
            self.generic_visit(noeud)

    Visiteur().visit(arbre)
    return nombres


def enregistrer(racine: Path = RACINE, parametres: Path | None = None) -> dict:
    racine = Path(racine).resolve()
    obligatoires = {"modele": racine / "artefacts" / "modele.joblib",
                    "metriques": racine / "artefacts" / "metriques.json",
                    "historique": racine / "data" / "municipal" / "historique_synthetique.csv"}
    for nom, chemin in obligatoires.items():
        if not chemin.is_file():
            raise FileNotFoundError(f"Fichier requis absent ({nom}) : {chemin}")
    if parametres is None:
        defaut = racine / "data" / "municipal" / "parametres_synthetiques.json"
        parametres = defaut if defaut.is_file() else None
    elif not Path(parametres).is_file():
        raise FileNotFoundError("Fichier de paramètres synthétiques introuvable.")
    # Copie de travail unique : ce sont les mêmes octets qui sont vérifiés,
    # hachés et archivés, même si les fichiers originaux changent ensuite.
    with tempfile.TemporaryDirectory(prefix="municipal_suivi_") as temporaire:
        dossier = Path(temporaire)
        snapshots = {}
        for nom, source in obligatoires.items():
            destination = dossier / source.name
            shutil.copyfile(source, destination)
            snapshots[nom] = destination
        # joblib peut exécuter du code pendant le chargement : n'utiliser que des fichiers fiables.
        bundle = joblib.load(snapshots["modele"])
        if not isinstance(bundle, dict) or any(c not in bundle for c in CHAMPS):
            raise ValueError("Le modèle doit contenir les champs : " + ", ".join(CHAMPS))
        metriques = lire_json(snapshots["metriques"])
        if not isinstance(metriques, dict):
            raise ValueError("Le fichier de métriques doit contenir un objet JSON.")
        table = lire_donnees(snapshots["historique"])
        controle = valider(table)
        if not controle["valide"]:
            raise ValueError("Historique synthétique invalide : " + ", ".join(c["nom"] for c in controle["controles"] if c["erreurs"]))
        dates = pd.to_datetime(table["timestamp_utc"], format="mixed", utc=True)
        parametres_aplatis = aplatir({c: bundle[c] for c in CHAMPS if c != "modele"}, "modele")
        parametres_aplatis.update(aplatir({"nombre_lignes": len(table), "nombre_villes": table["city"].nunique(),
                                         "debut_utc": dates.min().isoformat(), "fin_utc": dates.max().isoformat(),
                                         "colonnes": list(table.columns)}, "donnees_synthetiques"))
        if parametres is not None:
            params_json = lire_json(Path(parametres))
            if not isinstance(params_json, dict):
                raise ValueError("Les paramètres synthétiques doivent former un objet JSON.")
            interdire_secrets(params_json)
            destination = dossier / "parametres_synthetiques.json"
            shutil.copyfile(parametres, destination)
            # Relire la copie pour garantir que le contenu aplati et l'artefact coïncident.
            params_json = lire_json(destination)
            interdire_secrets(params_json)
            parametres_aplatis.update(aplatir(params_json, "synthese"))
            snapshots["parametres_synthetiques"] = destination
        parametres_aplatis["synthese.parametres_json_disponibles"] = str(parametres is not None).lower()
        numeriques = {k: float(v) for k, v in aplatir(metriques, "metriques").items()
                      if isinstance(v, (float, int)) and not isinstance(v, bool)}
        if not numeriques:
            raise ValueError("Aucune métrique numérique trouvée dans metriques.json.")
        if any(not math.isfinite(v) for v in numeriques.values()):
            raise ValueError("Les métriques doivent être finies.")
        if any(len(str(v)) > 6000 for v in parametres_aplatis.values()):
            raise ValueError("Un paramètre dépasse la limite MLflow de 6000 caractères.")
        sources_presentes, sources_absentes = [], []
        for source_relative in SOURCES_FACULTATIVES:
            source = racine / source_relative
            if source.is_file():
                destination = dossier / "sources" / source_relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                sources_presentes.append((source_relative, destination))
            else:
                sources_absentes.append(source_relative)
        for source_relative, fichier in sources_presentes:
            if source_relative == "src/synthese.py":
                parametres_aplatis.update(aplatir(litteraux_numeriques(fichier), "synthese_code.litteraux_numeriques"))
        client, origine = initialiser(racine)
        experience = client.get_experiment_by_name(EXPERIENCE)
        if experience is None:
            artifact_location = (racine / "mlruns" / "artifacts").as_uri()
            (racine / "mlruns" / "artifacts").mkdir(parents=True, exist_ok=True)
            experience_id = client.create_experiment(EXPERIENCE, artifact_location=artifact_location)
        else:
            experience_id = experience.experiment_id
            attendue = (racine / "mlruns" / "artifacts").resolve()
            if Path(local_file_uri_to_path(experience.artifact_location)).resolve() != attendue:
                raise ValueError("Emplacement des artefacts incompatible avec l'origine : magasin non ouvert.")
        run = client.create_run(experience_id, tags={"origine_id": origine["id"]}, run_name="enregistrement_synthetique")
        run_id = run.info.run_id
        try:
            params = [Param(cle, "null" if valeur is None else str(valeur)) for cle, valeur in parametres_aplatis.items()]
            instant_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            mesures = [Metric(cle, valeur, instant_ms, 0) for cle, valeur in numeriques.items()]
            for debut in range(0, len(params), 100):
                client.log_batch(run_id, params=params[debut:debut + 100], synchronous=True)
            for debut in range(0, len(mesures), 100):
                client.log_batch(run_id, metrics=mesures[debut:debut + 100], synchronous=True)
            for nom, fichier in snapshots.items():
                sous_dossier = "bundle" if nom == "modele" else "entrees"
                client.log_artifact(run_id, str(fichier), artifact_path=sous_dossier)
            for source_relative, fichier in sources_presentes:
                client.log_artifact(run_id, str(fichier), artifact_path="sources/" + str(Path(source_relative).parent).replace("\\", "/"))
            manifeste = {"format": 1, "origine_id": origine["id"], "cree_utc": datetime.now(timezone.utc).isoformat(),
                         "fichiers": {nom: {"nom": fichier.name, "sha256": sha256(fichier)} for nom, fichier in snapshots.items()},
                         "sources_facultatives": {nom: sha256(fichier) for nom, fichier in sources_presentes},
                         "sources_facultatives_absentes": sources_absentes,
                         "parametres_synthetiques_explicites_disponibles": parametres is not None}
            fichier_manifeste = dossier / "manifeste.json"
            fichier_manifeste.write_text(json.dumps(manifeste, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            client.log_artifact(run_id, str(fichier_manifeste), artifact_path="provenance")
            try:
                client.get_registered_model(NOM_MODELE)
            except MlflowException as exc:
                if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
                try:
                    client.create_registered_model(NOM_MODELE, description="Registre municipal synthétique local")
                except MlflowException as conflit:
                    if conflit.error_code != "RESOURCE_ALREADY_EXISTS":
                        raise
            source = run.info.artifact_uri.rstrip("/") + "/bundle/modele.joblib"
            version = client.create_model_version(NOM_MODELE, source=source, run_id=run_id,
                                                  tags={"origine_id": origine["id"], "bundle_sha256": manifeste["fichiers"]["modele"]["sha256"]})
            client.set_terminated(run_id, status="FINISHED")
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        return {"evenement": "enregistrement_termine", "run_id": run_id, "modele": NOM_MODELE,
                "version": str(version.version), "origine_id": origine["id"],
                "sha256_modele": manifeste["fichiers"]["modele"]["sha256"],
                "alias_modifie": False, "parametres_synthetiques_explicites_disponibles": parametres is not None,
                "sources_facultatives_absentes": sources_absentes}


def informations(racine: Path = RACINE) -> dict:
    client, origine = initialiser(Path(racine))
    try:
        modele = client.get_registered_model(NOM_MODELE)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return {"evenement": "info", "origine_id": origine["id"], "modele": NOM_MODELE, "versions": [], "alias_champion": None}
    versions = client.search_model_versions(f"name='{NOM_MODELE}'")
    champion = modele.aliases.get(ALIAS)
    return {"evenement": "info", "origine_id": origine["id"], "modele": NOM_MODELE,
            "alias_champion": str(champion) if champion is not None else None,
            "versions": [{"version": str(v.version), "statut": v.status, "run_id": v.run_id,
                          "sha256_modele": v.tags.get("bundle_sha256"), "origine_id": v.tags.get("origine_id")}
                         for v in sorted(versions, key=lambda v: int(v.version))]}


def definir_alias(racine: Path, version: str | int, operation: str) -> dict:
    if operation not in ("promouvoir", "rollback"):
        raise ValueError("Opération de registre inconnue.")
    numero = str(version)
    if not re.fullmatch(r"[1-9][0-9]*", numero):
        raise ValueError("La version doit être un entier positif explicite.")
    client, origine = initialiser(Path(racine))
    try:
        modele = client.get_model_version(NOM_MODELE, numero)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            raise ValueError(f"Version {numero} inconnue dans ce magasin ; aucun alias modifié.") from exc
        raise
    if modele.status != "READY" or modele.tags.get("origine_id") != origine["id"] or not modele.tags.get("bundle_sha256"):
        raise ValueError("Version non prête ou provenance manquante/incompatible ; aucun alias modifié.")
    if not modele.run_id or client.get_run(modele.run_id).info.status != "FINISHED":
        raise ValueError("Exécution associée absente ou non terminée ; aucun alias modifié.")
    try:
        source = Path(local_file_uri_to_path(modele.source)).resolve()
    except (ValueError, TypeError) as exc:
        raise ValueError("Source de modèle non locale ; aucun alias modifié.") from exc
    limite = (Path(racine).resolve() / "mlruns" / "artifacts").resolve()
    if not source.is_relative_to(limite) or not source.is_file() or sha256(source) != modele.tags["bundle_sha256"]:
        raise ValueError("Artefact absent, hors magasin ou empreinte différente ; aucun alias modifié.")
    client.set_registered_model_alias(NOM_MODELE, ALIAS, numero)
    return {"evenement": operation, "modele": NOM_MODELE, "alias": ALIAS, "version": numero,
            "origine_id": origine["id"], "sha256_modele": modele.tags["bundle_sha256"],
            "copie_artefact": False}


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Suivi local MLflow et registre municipal synthétique.")
    parseur.add_argument("--racine", type=Path, default=RACINE, help="Racine du projet et de son magasin local")
    sous = parseur.add_subparsers(dest="commande", required=True)
    creation = sous.add_parser("enregistrer", help="Archiver et créer une version sans modifier l'alias")
    creation.add_argument("--parametres", type=Path, help="JSON facultatif des paramètres de synthèse, sans secrets")
    sous.add_parser("info", help="Lister versions et alias champion")
    for commande in ("promouvoir", "rollback"):
        action = sous.add_parser(commande, help="Associer explicitement l'alias champion à une version locale")
        action.add_argument("--version", required=True, help="Numéro entier positif")
    args = parseur.parse_args(argv)
    try:
        if args.commande == "enregistrer":
            resultat = enregistrer(args.racine, args.parametres)
        elif args.commande == "info":
            resultat = informations(args.racine)
        else:
            resultat = definir_alias(args.racine, args.version, args.commande)
        print(json.dumps(resultat, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, MlflowException) as exc:
        print(json.dumps({"niveau": "erreur", "operation": args.commande, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
