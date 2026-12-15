"""Contrôles simples et reproductibles du jeu synthétique municipal."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
HISTORIQUE = RACINE / "data" / "municipal" / "historique_synthetique.csv"
COLONNES = ("city", "timestamp_utc", "demand_mw_synthetic", "temperature_forecast_c")


def lire_donnees(fichier: str | Path) -> pd.DataFrame:
    """Lire sans déduire le fuseau ni convertir implicitement les valeurs invalides."""
    chemin = Path(fichier)
    if not chemin.is_file():
        raise FileNotFoundError(f"Fichier de données introuvable : {chemin}")
    try:
        return pd.read_csv(chemin, dtype=str, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Le fichier CSV est vide ou ne contient pas d'en-tête.") from exc


def valider(donnees: pd.DataFrame) -> dict:
    """Retourner les contrôles et le nombre d'erreurs, sans modifier le tableau."""
    controles: list[dict] = []

    def ajouter(nom: str, erreurs: int, description: str) -> None:
        controles.append({"nom": nom, "erreurs": int(erreurs), "description": description})

    absentes = [col for col in COLONNES if col not in donnees.columns]
    ajouter("colonnes_requises", len(absentes), "Absentes : " + (", ".join(absentes) if absentes else "aucune"))
    ajouter("lignes_presentes", int(len(donnees) == 0), "Au moins une ligne est requise.")
    if not absentes:
        villes = donnees["city"].astype("string")
        ajouter("ville_non_vide", int((villes.isna() | villes.str.strip().eq("").fillna(True)).sum()), "Ville renseignée et non blanche.")
        textes = donnees["timestamp_utc"].astype("string").str.strip()
        fuseau = textes.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, regex=True, na=False)
        instants = pd.to_datetime(textes.where(fuseau), format="mixed", utc=True, errors="coerce")
        ajouter("horodatage_avec_fuseau", int(instants.isna().sum()), "Date ISO 8601 avec Z ou décalage explicite, convertible en UTC.")
        paires = pd.DataFrame({"ville": villes.str.strip(), "instant": instants})
        paires_valides = paires[paires["ville"].notna() & paires["ville"].ne("") & paires["instant"].notna()]
        ajouter("unicite_ville_instant", int(paires_valides.duplicated(["ville", "instant"]).sum()), "Une seule ligne par ville et instant UTC.")
        demande = pd.to_numeric(donnees["demand_mw_synthetic"], errors="coerce")
        temperature = pd.to_numeric(donnees["temperature_forecast_c"], errors="coerce")
        demande_finie = pd.Series(np.isfinite(demande.to_numpy(dtype=float, na_value=np.nan)), index=donnees.index)
        temperature_finie = pd.Series(np.isfinite(temperature.to_numpy(dtype=float, na_value=np.nan)), index=donnees.index)
        ajouter("demande_numerique_finie", int((~demande_finie).sum()), "Demande numérique finie en MW.")
        ajouter("demande_strictement_positive", int((demande_finie & (demande <= 0)).sum()), "Demande strictement positive en MW, comme le contrat du modèle.")
        ajouter("temperature_numerique_finie", int((~temperature_finie).sum()), "Température numérique finie en degrés Celsius.")
        ajouter("temperature_plausible", int((temperature_finie & ((temperature < -70) | (temperature > 60))).sum()), "Fourchette de contrôle : -70 à 60 °C inclus.")
    return {"valide": all(c["erreurs"] == 0 for c in controles), "nombre_lignes": len(donnees), "controles": controles}


def tester_corruptions(donnees: pd.DataFrame) -> dict:
    """Injecter des anomalies dans des copies et vérifier qu'elles sont rejetées."""
    if not valider(donnees)["valide"]:
        raise ValueError("Le jeu de départ doit être valide pour tester les corruptions.")
    cas = {}
    copie = donnees.drop(columns=["temperature_forecast_c"])
    cas["colonne_absente"] = copie
    copie = donnees.copy(deep=True)
    copie.iloc[0, copie.columns.get_loc("city")] = " "
    cas["ville_vide"] = copie
    copie = donnees.copy(deep=True)
    copie.iloc[0, copie.columns.get_loc("timestamp_utc")] = "2025-01-01T00:00:00"
    cas["date_sans_fuseau"] = copie
    cas["doublon"] = pd.concat([donnees, donnees.iloc[[0]]], ignore_index=True)
    copie = donnees.copy(deep=True)
    copie.iloc[0, copie.columns.get_loc("demand_mw_synthetic")] = -1.0
    cas["demande_negative"] = copie
    copie = donnees.copy(deep=True)
    copie.iloc[0, copie.columns.get_loc("temperature_forecast_c")] = np.inf
    cas["temperature_infinie"] = copie
    copie = donnees.copy(deep=True)
    copie.iloc[0, copie.columns.get_loc("temperature_forecast_c")] = np.nan
    cas["temperature_manquante"] = copie
    resultats = []
    for nom, table in cas.items():
        resultat = valider(table)
        resultats.append({"cas": nom, "rejetee": not resultat["valide"], "controles_en_echec": [c["nom"] for c in resultat["controles"] if c["erreurs"]]})
    return {"tous_rejetes": all(r["rejetee"] for r in resultats), "cas": resultats, "modification_du_fichier": False}


def enregistrer_rapport(rapport: dict, chemin: str | Path) -> None:
    """Créer exclusivement un rapport : une sortie existante n'est jamais remplacée."""
    destination = Path(chemin)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as fichier:
        json.dump(rapport, fichier, ensure_ascii=False, indent=2, allow_nan=False)
        fichier.write("\n")


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Valider un CSV synthétique municipal.")
    parseur.add_argument("--fichier", type=Path, default=HISTORIQUE, help="CSV à contrôler")
    parseur.add_argument("--demontrer-corruptions", action="store_true", help="Tester des copies corrompues en mémoire")
    parseur.add_argument("--rapport", type=Path, help="Créer un rapport JSON sans écraser un fichier existant")
    args = parseur.parse_args(argv)
    try:
        table = lire_donnees(args.fichier)
        rapport = {"type": "validation_donnees_synthetiques", "resultat": valider(table)}
        if args.demontrer_corruptions and rapport["resultat"]["valide"]:
            rapport["corruptions_en_memoire"] = tester_corruptions(table)
        if args.rapport:
            enregistrer_rapport(rapport, args.rapport)
        print(json.dumps(rapport, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if rapport["resultat"]["valide"] and (not args.demontrer_corruptions or rapport.get("corruptions_en_memoire", {}).get("tous_rejetes", False)) else 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"niveau": "erreur", "operation": "validation", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
