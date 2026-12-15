"""Pipeline local : entrées et code figés, sorties isolées, aucune promotion."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


RACINE = Path(__file__).resolve().parents[1]
SOURCES = (
    "data/province_horaire.csv",
    "data/totaux_mensuels_sources.csv",
    "data/temperatures_prevues_sources.csv",
)
CODE = (
    "src/__init__.py", "src/commun.py", "src/synthese.py", "src/validation.py",
    "src/entrainement.py", "src/suivi.py", "src/pipeline.py",
)
FACULTATIFS = ("data/provenance.json", "requirements.txt", "README.md")
PRODUITS = (
    "data/municipal/historique_synthetique.csv", "data/municipal/exclusions.json",
    "validation.json", "artefacts/modele.joblib", "artefacts/metriques.json",
    "artefacts/predictions_test.csv", "enregistrement_mlflow.json",
)


def maintenant() -> str:
    return datetime.now(timezone.utc).isoformat()


def empreinte(chemin: Path) -> str:
    h = hashlib.sha256()
    with chemin.open("rb") as fichier:
        for bloc in iter(lambda: fichier.read(1024 * 1024), b""):
            h.update(bloc)
    return h.hexdigest()


def json_ecrire(chemin: Path, objet: object, *, exclusif: bool = False) -> None:
    with chemin.open("x" if exclusif else "w", encoding="utf-8", newline="\n") as fichier:
        json.dump(objet, fichier, ensure_ascii=False, indent=2, allow_nan=False)
        fichier.write("\n")


def copier_fixe(source: Path, destination: Path) -> dict:
    """Copier et vérifier que les octets source n'ont pas changé pendant la copie."""
    if not source.is_file():
        raise FileNotFoundError(f"Fichier requis introuvable : {source}")
    avant = empreinte(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as entree, destination.open("xb") as sortie:
        shutil.copyfileobj(entree, sortie)
    copie = empreinte(destination)
    apres = empreinte(source)
    if avant != copie or copie != apres:
        raise RuntimeError(f"Fichier modifié pendant sa copie : {source}")
    return {"source": str(source), "sha256": copie, "octets": destination.stat().st_size}


def versions() -> dict:
    resultat = {"python": sys.version.split()[0]}
    for nom in ("numpy", "pandas", "scikit-learn", "joblib", "threadpoolctl", "tzdata", "mlflow"):
        try:
            resultat[nom] = importlib.metadata.version(nom)
        except importlib.metadata.PackageNotFoundError:
            resultat[nom] = None
    return resultat


def executer(sortie: Path, *, sans_mlflow: bool = False) -> int:
    """Créer atomiquement une sortie neuve et exécuter les copies de code locales."""
    sortie = Path(sortie).expanduser().absolute()
    # Le parent doit déjà exister. mkdir sans exist_ok empêche tout écrasement,
    # y compris si le nom désigne un fichier ou un lien symbolique existant.
    try:
        sortie.mkdir()
    except FileExistsError:
        print(f"Erreur : la sortie existe déjà ; choisir un nouveau chemin : {sortie}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Erreur de création de la sortie {sortie} : {exc}", file=sys.stderr)
        return 2
    sortie = sortie.resolve()
    manifeste = {
        "format": 1, "debut_utc": maintenant(), "fin_utc": None,
        "statut": "en_cours", "sortie": str(sortie),
        "racine_source": str(RACINE), "mlflow_demande": not sans_mlflow,
        "versions": versions(), "fichiers_copies": {}, "fichiers_facultatifs_absents": [],
        "produits": {},
        "avertissement": "La demande municipale horaire est synthétique, non mesurée et impropre aux décisions opérationnelles.",
    }
    journal = sortie / "journal.log"
    resultat = 1
    try:
        with journal.open("x", encoding="utf-8", newline="\n") as log:
            def noter(message: str) -> None:
                ligne = f"[{maintenant()}] {message}"
                print(ligne, flush=True)
                print(ligne, file=log, flush=True)

            noter("Création de la sortie isolée ; copie et contrôle des entrées et du code.")
            try:
                for relatif in (*SOURCES, *CODE):
                    manifeste["fichiers_copies"][relatif] = copier_fixe(RACINE / relatif, sortie / relatif)
                for relatif in FACULTATIFS:
                    if (RACINE / relatif).is_file():
                        manifeste["fichiers_copies"][relatif] = copier_fixe(RACINE / relatif, sortie / relatif)
                    else:
                        manifeste["fichiers_facultatifs_absents"].append(relatif)
                json_ecrire(sortie / "provenance_pipeline.json", manifeste, exclusif=True)
                commande = [sys.executable, "-B", "-m", "src.pipeline", "--execution-interne", str(sortie)]
                if sans_mlflow:
                    commande.append("--sans-mlflow")
                environnement = os.environ.copy()
                environnement["PYTHONUTF8"] = "1"
                environnement["PYTHONDONTWRITEBYTECODE"] = "1"
                environnement["PYTHONUNBUFFERED"] = "1"
                # Le package src copié est résolu depuis la sortie et non depuis
                # une variable d'environnement pointant vers le projet d'origine.
                environnement.pop("PYTHONPATH", None)
                noter("Démarrage des étapes depuis la copie locale du code.")
                processus = subprocess.Popen(
                    commande, cwd=sortie, env=environnement, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
                assert processus.stdout is not None
                for ligne in processus.stdout:
                    print(ligne, end="", flush=True)
                    print(ligne, end="", file=log, flush=True)
                resultat = processus.wait()
                if resultat:
                    raise RuntimeError(f"Le processus des étapes a échoué (code {resultat}). Consulter journal.log.")
                manifeste["statut"] = "termine"
                noter("Pipeline terminé ; aucune promotion automatique.")
            except Exception as exc:
                manifeste["statut"] = "echec"
                manifeste["erreur"] = f"{type(exc).__name__}: {exc}"
                noter("ERREUR : " + manifeste["erreur"])
                resultat = resultat or 1
            finally:
                for relatif in PRODUITS:
                    fichier = sortie / relatif
                    if fichier.is_file():
                        manifeste["produits"][relatif] = {"sha256": empreinte(fichier), "octets": fichier.stat().st_size}
                manifeste["fin_utc"] = maintenant()
                json_ecrire(sortie / "provenance_pipeline.json", manifeste)
    except OSError as exc:
        print(f"Erreur d'écriture dans la sortie isolée {sortie} : {exc}", file=sys.stderr)
        return 1
    return 0 if manifeste["statut"] == "termine" else (resultat or 1)


def interdire_reseau() -> None:
    """Bloquer les opérations réseau Python dans le processus des étapes."""
    import socket

    def verifier(evenement, arguments):
        if evenement in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"}:
            raise RuntimeError("Accès réseau interdit pendant le pipeline.")
        if evenement in {"socket.connect", "socket.bind", "socket.sendto"} and arguments:
            if getattr(arguments[0], "family", None) in (socket.AF_INET, socket.AF_INET6):
                raise RuntimeError("Accès réseau interdit pendant le pipeline.")

    sys.addaudithook(verifier)


def etapes(sortie: Path, *, sans_mlflow: bool = False) -> int:
    """Exécuter dans le sous-processus, dont le package src est l'instantané."""
    sortie = Path(sortie).resolve()
    etape = "chargement des dépendances"
    try:
        import pandas as pd
        from . import synthese, validation, entrainement
        if not sans_mlflow:
            try:
                from . import suivi
            except ImportError as exc:
                raise RuntimeError("Suivi MLflow indisponible. Installer les dépendances requises avant une exécution hors réseau, ou utiliser --sans-mlflow.") from exc

        def annonce(nom: str) -> None:
            print(f"[{maintenant()}] Étape : {nom}", flush=True)

        etape = "synthèse"
        annonce(etape)
        province, mensuel, meteo = (pd.read_csv(sortie / chemin) for chemin in SOURCES)
        historique, exclusions = synthese.reconstituer(province, mensuel, meteo)
        municipal = sortie / "data" / "municipal"
        municipal.mkdir()
        chemin_historique = municipal / "historique_synthetique.csv"
        with chemin_historique.open("x", encoding="utf-8", newline="") as fichier:
            historique.to_csv(fichier, index=False)
        json_ecrire(municipal / "exclusions.json", {
            "politique": "Un mois incomplet est exclu intégralement, sans interpolation.",
            "exclusions": exclusions,
        }, exclusif=True)
        print(f"{len(historique)} lignes ; {len(exclusions)} ville-mois exclus.", flush=True)

        etape = "validation"
        annonce(etape)
        rapport = validation.valider(validation.lire_donnees(chemin_historique))
        json_ecrire(sortie / "validation.json", {"type": "validation_donnees_synthetiques", "resultat": rapport}, exclusif=True)
        if not rapport["valide"]:
            erreurs = [c["nom"] for c in rapport["controles"] if c["erreurs"]]
            raise ValueError("Validation échouée : " + ", ".join(erreurs))

        etape = "entraînement, sélection et évaluation"
        annonce(etape)
        entrainement.entrainer(chemin_historique, sortie / "artefacts")

        if not sans_mlflow:
            etape = "suivi MLflow local"
            annonce(etape)
            enregistrement = suivi.enregistrer(sortie)
            json_ecrire(sortie / "enregistrement_mlflow.json", enregistrement, exclusif=True)
            if enregistrement.get("alias_modifie") is not False:
                raise RuntimeError("Le suivi ne confirme pas l'absence de modification de l'alias.")
            print(f"Exécution MLflow : {enregistrement['run_id']} ; version : {enregistrement['version']} ; alias inchangé.", flush=True)
        else:
            print("Suivi MLflow non demandé ; aucune version enregistrée.", flush=True)
        return 0
    except Exception as exc:
        print(f"ERREUR à l'étape {etape} : {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Reproduire localement la synthèse, la validation, l'entraînement et le suivi sans écraser les artefacts livrés.")
    parseur.add_argument("--sortie", type=Path, help="Nouveau dossier à créer ; son parent doit déjà exister")
    parseur.add_argument("--sans-mlflow", action="store_true", help="Ne pas enregistrer dans MLflow")
    parseur.add_argument("--execution-interne", type=Path, help=argparse.SUPPRESS)
    args = parseur.parse_args(argv)
    if args.execution_interne is not None:
        if args.sortie is not None or args.execution_interne.resolve() != RACINE:
            parseur.error("Exécution interne incompatible avec la racine de l'instantané.")
        interdire_reseau()
        return etapes(args.execution_interne, sans_mlflow=args.sans_mlflow)
    if args.sortie is None:
        parseur.error("--sortie est requis et doit désigner un dossier inexistant.")
    return executer(args.sortie, sans_mlflow=args.sans_mlflow)


if __name__ == "__main__":
    raise SystemExit(main())
