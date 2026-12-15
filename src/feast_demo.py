"""Préparer une source Feast météo/calendrier et tester une jointure historique.

L'événement météo est calculé comme heure cible moins 24 heures. C'est une
hypothèse de démonstration, pas une date de publication vérifiée.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd
from feast import FeatureStore

from feature_store.municipal_features import FEATURES, VIEW_NAME, construire_definitions
from src.commun import RACINE, construire_variables, dates_utc, ville_canonique

REPO = RACINE / "feature_store"
HISTORIQUE = RACINE / "data" / "municipal" / "historique_synthetique.csv"
PARQUET_NAME = "meteo_calendrier.parquet"
FEATURE_REFS = [f"{VIEW_NAME}:{col}" for col in FEATURES]


def _cle_heure(dates: pd.DatetimeIndex) -> pd.Index:
    return dates.strftime("%Y-%m-%dT%H:%M:%SZ")


def preparer_table(historique: Path) -> pd.DataFrame:
    """Lire uniquement ville, heure et température, puis construire la table Feast."""
    colonnes = ["city", "timestamp_utc", "temperature_forecast_c"]
    try:
        source = pd.read_csv(historique, usecols=colonnes)
    except ValueError as exc:
        raise ValueError("Le CSV doit contenir city, timestamp_utc et temperature_forecast_c.") from exc
    if source.empty:
        raise ValueError("Le CSV est vide.")
    villes = source["city"].map(ville_canonique)
    dates = dates_utc(source["timestamp_utc"], "timestamp_utc")
    variables = construire_variables(villes, source["timestamp_utc"], source["temperature_forecast_c"])
    table = pd.DataFrame({
        "city": villes.to_numpy(),
        "valid_time_key": _cle_heure(dates),
        "forecast_event_timestamp": dates - pd.Timedelta(hours=24),
    })
    for nom in FEATURES:
        table[nom] = variables[nom].to_numpy()
    if table.duplicated(["city", "valid_time_key"]).any():
        raise ValueError("Doublon ville et heure cible UTC dans le CSV.")
    return table.sort_values(["city", "valid_time_key"], kind="stable").reset_index(drop=True)


def preparer(historique: Path = HISTORIQUE, repo: Path = REPO, *, ecraser: bool = False) -> dict:
    """Écrire le Parquet généré uniquement; un fichier existant exige ecraser."""
    repo = Path(repo).resolve()
    sortie = repo / "data" / PARQUET_NAME
    if (sortie.exists() or sortie.is_symlink()) and not ecraser:
        raise FileExistsError(f"Fichier déjà présent : {sortie}. Utiliser --ecraser pour le remplacer.")
    # Ne jamais remplacer la source, y compris par un lien symbolique.
    if sortie.resolve() == Path(historique).resolve():
        raise ValueError("La sortie ne peut pas être le CSV d'entrée.")
    table = preparer_table(Path(historique))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    if not ecraser:
        # Mode exclusif : même un fichier apparu après le premier contrôle est protégé.
        try:
            with sortie.open("xb") as fichier:
                table.to_parquet(fichier, engine="pyarrow", index=False)
        except FileExistsError:
            raise FileExistsError(f"Fichier déjà présent : {sortie}.") from None
        except Exception:
            sortie.unlink(missing_ok=True)
            raise
    else:
        # Remplacement atomique du fichier nommé, sans ouvrir une éventuelle cible de lien.
        fd, temporaire = tempfile.mkstemp(prefix=".meteo-", suffix=".parquet", dir=sortie.parent)
        try:
            with os.fdopen(fd, "wb") as fichier:
                table.to_parquet(fichier, engine="pyarrow", index=False)
            os.replace(temporaire, sortie)
        finally:
            Path(temporaire).unlink(missing_ok=True)
    return {"parquet": str(sortie), "lignes": len(table), "colonnes": table.columns.tolist(),
            "evenement": "heure cible UTC moins 24 h, hypothèse non vérifiée"}


def enregistrer(repo: Path = REPO, *, ecraser: bool = False) -> FeatureStore:
    """Enregistrer la vraie vue; refuser les magasins existants sauf autorisation."""
    repo = Path(repo).resolve()
    if not (repo / "data" / PARQUET_NAME).is_file():
        raise FileNotFoundError("Parquet absent : exécuter d'abord preparer.")
    for nom in ("registry.db", "online_store.db"):
        fichier = repo / "data" / nom
        if (fichier.exists() or fichier.is_symlink()) and not ecraser:
            raise FileExistsError(f"Fichier déjà présent : {fichier}. Utiliser --ecraser pour réenregistrer.")
    store = FeatureStore(repo_path=str(repo))
    store.apply(list(construire_definitions(repo)))
    return store


def _requetes(table: pd.DataFrame) -> pd.DataFrame:
    colonnes = ["city", "valid_time_key", "event_timestamp"]
    if table.empty or not set(colonnes).issubset(table.columns):
        raise ValueError("Requête non vide : city, valid_time_key et event_timestamp sont requis.")
    result = table[colonnes].copy().reset_index(drop=True)
    result["city"] = result["city"].map(ville_canonique)
    cible = dates_utc(result["valid_time_key"], "valid_time_key")
    result["valid_time_key"] = _cle_heure(cible)
    texte = result["event_timestamp"].astype(str)
    if not texte.str.contains(r"(?:Z|[+-]\d\d:\d\d)$", case=False, regex=True).all():
        raise ValueError("event_timestamp doit avoir un fuseau explicite.")
    try:
        event = pd.to_datetime(texte, utc=True, errors="raise", format="mixed")
    except (TypeError, ValueError) as exc:
        raise ValueError("event_timestamp invalide.") from exc
    if event.isna().any():
        raise ValueError("event_timestamp manquant.")
    result["event_timestamp"] = event
    return result


def recuperer_historique(store: FeatureStore, requete: pd.DataFrame) -> pd.DataFrame:
    """Jointure Feast as-of, en conservant les lignes sans correspondance et doublons."""
    base = _requetes(requete)
    cles = ["city", "valid_time_key", "event_timestamp"]
    # Le fournisseur local peut omettre les lignes sans correspondance et
    # dédupliquer les requêtes identiques. Restaurer leurs positions depuis la
    # requête originale sans fabriquer aucune valeur de caractéristique.
    uniques = base.drop_duplicates(cles)
    trouvees = store.get_historical_features(entity_df=uniques, features=FEATURE_REFS).to_df()
    if not set(cles + FEATURES).issubset(trouvees.columns):
        raise RuntimeError("La réponse Feast ne contient pas les colonnes attendues.")
    if trouvees.duplicated(cles).any():
        raise RuntimeError("La réponse Feast contient des clés de requête dupliquées.")
    controle = trouvees[cles].merge(uniques, on=cles, how="left", indicator=True)
    if not controle["_merge"].eq("both").all():
        raise RuntimeError("La réponse Feast contient une clé non demandée.")
    return base.merge(trouvees[cles + FEATURES], on=cles, how="left", sort=False, validate="many_to_one")


def demontrer(repo: Path = REPO) -> dict:
    """Comparer une requête juste avant et à l'événement météo calculé."""
    repo = Path(repo).resolve()
    parquet = repo / "data" / PARQUET_NAME
    registre = repo / "data" / "registry.db"
    if not parquet.is_file() or not registre.is_file():
        raise FileNotFoundError("Parquet ou registre absent : exécuter preparer puis enregistrer.")
    source = pd.read_parquet(parquet).sort_values(["city", "valid_time_key"], kind="stable")
    if source.empty:
        raise ValueError("Parquet vide.")
    ligne = source.iloc[0]
    evenement = pd.Timestamp(ligne["forecast_event_timestamp"])
    requete = pd.DataFrame({"city": [ligne["city"]] * 2,
                            "valid_time_key": [ligne["valid_time_key"]] * 2,
                            "event_timestamp": [evenement - pd.Timedelta(seconds=1), evenement]})
    store = FeatureStore(repo_path=str(repo))
    resultat = recuperer_historique(store, requete).sort_values("event_timestamp").reset_index(drop=True)
    if len(resultat) != 2 or not resultat.loc[0, FEATURES].isna().all():
        raise RuntimeError("La requête antérieure à l'événement ne retourne pas les valeurs manquantes attendues.")
    if resultat.loc[1, FEATURES].isna().any():
        raise RuntimeError("La requête à l'événement ne retourne pas toutes les variables attendues.")
    for nom in FEATURES:
        if resultat.loc[1, nom] != ligne[nom]:
            raise RuntimeError(f"La valeur jointe ne correspond pas à la source : {nom}.")
    return {"ville": ligne["city"], "heure_cible_utc": ligne["valid_time_key"],
            "evenement_calcule_utc": evenement.isoformat(),
            "avant_evenement": "aucune valeur", "a_evenement": {n: float(resultat.loc[1, n]) if n == "temperature_forecast_c" else int(resultat.loc[1, n]) for n in FEATURES},
            "limite": "L'événement calculé n'établit pas la disponibilité historique réelle."}


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Démonstration Feast locale météo et calendrier.")
    commandes = parseur.add_subparsers(dest="commande", required=True)
    preparation = commandes.add_parser("preparer", help="Créer la source Parquet locale")
    preparation.add_argument("--ecraser", action="store_true", help="Remplacer le Parquet généré")
    enregistrement = commandes.add_parser("enregistrer", help="Enregistrer les définitions dans Feast")
    enregistrement.add_argument("--ecraser", action="store_true", help="Autoriser la mise à jour du registre/magasin existant")
    commandes.add_parser("demontrer", help="Exécuter deux requêtes historiques")
    args = parseur.parse_args(argv)
    try:
        if args.commande == "preparer":
            resultat = preparer(ecraser=args.ecraser)
        elif args.commande == "enregistrer":
            enregistrer(ecraser=args.ecraser)
            resultat = {"registre": str(REPO / "data" / "registry.db"), "vue": VIEW_NAME}
        else:
            resultat = demontrer()
        print(json.dumps(resultat, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Erreur Feast : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
