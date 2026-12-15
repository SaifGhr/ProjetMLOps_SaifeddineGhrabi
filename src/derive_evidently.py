"""Dérive de températures prévues : deux contrôles et une comparaison saisonnière.

Exécution depuis la racine : python -m src.derive_evidently
Les rapports sont écrits une seule fois dans un nouveau dossier.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
HISTORIQUE = RACINE / "data" / "municipal" / "historique_synthetique.csv"
DOSSIER_RAPPORTS = RACINE / "rapports" / "evidently"
VILLE = "Montréal"
TEMPERATURE = "temperature_forecast_c"
DEBUT_REFERENCE = "2024-02-01T00:00:00Z"
FIN_REFERENCE = "2024-03-01T00:00:00Z"
DEBUT_COMPARAISON = "2025-02-01T00:00:00Z"
FIN_COMPARAISON = "2025-03-01T00:00:00Z"
DECALAGE_SIMULE_C = 20.0
SEUIL_P = 0.05
VERSION_EVIDENTLY = "0.7.23"


def selectionner(source: Path = HISTORIQUE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sélectionner les fenêtres UTC, sans combler les heures manquantes.

    Le début est inclus et la fin exclue. La météo est une prévision, en °C.
    Seules la ville, la date et la température sont chargées.
    """
    donnees = pd.read_csv(Path(source), usecols=["city", "timestamp_utc", TEMPERATURE])
    donnees = donnees.loc[donnees["city"] == VILLE].copy()
    if donnees.empty:
        raise ValueError(f"Aucune ligne pour {VILLE} dans le fichier source.")
    dates = donnees["timestamp_utc"].astype("string")
    if not dates.str.contains(r"(?:Z|\+00:00)$", regex=True, na=False).all():
        raise ValueError("Les dates doivent explicitement être exprimées en UTC (Z ou +00:00).")
    donnees["timestamp_utc"] = pd.to_datetime(dates, utc=True, errors="raise", format="mixed")
    if donnees["timestamp_utc"].duplicated().any():
        raise ValueError(f"Horodatage en double pour {VILLE}.")
    temperatures = pd.to_numeric(donnees[TEMPERATURE], errors="raise")
    if not np.isfinite(temperatures.to_numpy(dtype=float)).all():
        raise ValueError("La température prévue doit être présente et finie.")
    donnees[TEMPERATURE] = temperatures.astype(float)

    def plage(debut: str, fin: str) -> pd.DataFrame:
        masque = (donnees["timestamp_utc"] >= pd.Timestamp(debut)) & (
            donnees["timestamp_utc"] < pd.Timestamp(fin)
        )
        selection = donnees.loc[masque, ["timestamp_utc", TEMPERATURE]].sort_values("timestamp_utc")
        if len(selection) < 30:
            raise ValueError(f"Moins de 30 lignes pour la plage UTC [{debut}, {fin}[.")
        return selection.reset_index(drop=True)

    return plage(DEBUT_REFERENCE, FIN_REFERENCE), plage(DEBUT_COMPARAISON, FIN_COMPARAISON)


def preparer_controles(reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construire une copie stricte et une simulation à +20 °C, sans changer la source."""
    negatif = reference.copy(deep=True)
    positif = reference.copy(deep=True)
    positif[TEMPERATURE] = positif[TEMPERATURE] + DECALAGE_SIMULE_C
    return negatif, positif


def _description(fenetre: pd.DataFrame, debut: str, fin: str) -> dict:
    return {
        "debut_utc_inclus": debut,
        "fin_utc_exclue": fin,
        "nombre_lignes": len(fenetre),
        "premier_horodatage_utc": fenetre["timestamp_utc"].iloc[0].isoformat(),
        "dernier_horodatage_utc": fenetre["timestamp_utc"].iloc[-1].isoformat(),
        "moyenne_temperature_prevue_c": float(fenetre[TEMPERATURE].mean()),
    }


def _rapport(reference: pd.DataFrame, courant: pd.DataFrame, dossier: Path, nom: str, description: str) -> dict:
    # L'import intervient ici pour permettre de vérifier les données sans Evidently.
    from evidently import Report
    from evidently.presets import DataDriftPreset

    rapport = Report(
        [DataDriftPreset(columns=[TEMPERATURE], num_method="ks", num_threshold=SEUIL_P)],
        metadata={
            "cas": description,
            "avertissement": "Une dérive de température prévue ne démontre pas une baisse de performance.",
            "prudence": "Série temporelle autocorrélée : le seuil est indicatif.",
        },
    )
    resultat = rapport.run(
        reference_data=reference[[TEMPERATURE]].copy(),
        current_data=courant[[TEMPERATURE]].copy(),
        name=description,
    )
    nom_html = f"{nom}.html"
    nom_json = f"{nom}.json"
    avertissement = (
        "Les données sont des températures prévues en °C. L'autocorrélation rend le test indicatif. "
        "Une dérive d'entrée ne démontre pas une baisse de performance."
    )
    bandeau = (
        '<section style="font:16px/1.5 system-ui,sans-serif; padding:16px; '
        'background:#eef4fa; border-bottom:1px solid #ccd9e5">'
        f"<strong>{html.escape(description)}</strong><br>{html.escape(avertissement)}</section>"
    )
    contenu_html = resultat.get_html_str(as_iframe=False)
    if "<body>" not in contenu_html:
        raise RuntimeError("Structure HTML Evidently inattendue : bandeau impossible à ajouter.")
    contenu_html = contenu_html.replace("<body>", "<body>\n" + bandeau, 1)
    with (dossier / nom_html).open("x", encoding="utf-8") as fichier:
        fichier.write(contenu_html)
    # Garder les métriques Evidently intactes tout en rendant le cas autonome.
    contenu_json = json.loads(resultat.json())
    contenu_json["contexte_cas"] = {
        "description": description,
        "simulation": nom == "controle_positif_simule",
        "avertissement": avertissement,
    }
    with (dossier / nom_json).open("x", encoding="utf-8") as fichier:
        json.dump(contenu_json, fichier, ensure_ascii=False, indent=2, allow_nan=False)
        fichier.write("\n")
    metriques = resultat.dict()["metrics"]
    metrique = next(item for item in metriques if item["config"].get("column") == TEMPERATURE)
    p_value = float(metrique["value"])
    if not np.isfinite(p_value) or not 0 <= p_value <= 1:
        raise ValueError("Evidently a renvoyé une p-valeur KS invalide.")
    return {
        "description": description,
        "nombre_reference": len(reference),
        "nombre_courant": len(courant),
        "p_valeur_ks_bilateral": p_value,
        "seuil_p": SEUIL_P,
        "derive_detectee": p_value < SEUIL_P,
        "rapport_html": nom_html,
        "rapport_json_evidently": nom_json,
    }


def generer(source: Path = HISTORIQUE, dossier: Path = DOSSIER_RAPPORTS) -> dict:
    """Générer les rapports dans un dossier inexistant ; refuser tout écrasement.

    Si une erreur survient après création, le dossier partiel est conservé pour
    inspection ; il ne sera jamais réutilisé automatiquement.
    """
    # Ces réglages précèdent l'import d'Evidently, pour limiter la télémétrie.
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["ITERATIVE_DO_NOT_TRACK"] = "1"
    os.environ["EVIDENTLY_DISABLE_TELEMETRY"] = "1"
    try:
        import evidently
    except ModuleNotFoundError as exc:
        if exc.name == "evidently":
            raise RuntimeError("Installer les dépendances de requirements-evidently.txt avant l'exécution.") from exc
        raise
    if evidently.__version__ != VERSION_EVIDENTLY:
        raise RuntimeError(f"Evidently {VERSION_EVIDENTLY} requis ; version trouvée : {evidently.__version__}.")

    source = Path(source)
    dossier = Path(dossier)
    reference, comparaison = selectionner(source)
    negatif, positif = preparer_controles(reference)
    # mkdir avec exist_ok=False protège aussi un dossier vide et évite une course.
    dossier.mkdir(parents=True, exist_ok=False)

    resultats = {
        "controle_negatif": _rapport(
            reference, negatif, dossier, "controle_negatif",
            "Contrôle négatif : copie strictement identique de la référence",
        ),
        "controle_positif_simule": _rapport(
            reference, positif, dossier, "controle_positif_simule",
            "SIMULATION : mêmes températures prévues artificiellement augmentées de 20 °C",
        ),
        "comparaison_saisonniere": _rapport(
            reference, comparaison, dossier, "comparaison_saisonniere",
            "Comparaison saisonnière non modifiée : février 2024 et février 2025",
        ),
    }
    try:
        nom_source = source.resolve().relative_to(RACINE).as_posix()
    except ValueError:
        nom_source = source.name
    contexte = {
        "source": nom_source,
        "sha256_source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "evidently_version": evidently.__version__,
        "ville": VILLE,
        "colonne": TEMPERATURE,
        "unite": "°C",
        "nature_meteo": "Température prévue dans la source, et non mesure météo observée.",
        "reference": _description(reference, DEBUT_REFERENCE, FIN_REFERENCE),
        "comparaison_saisonniere": _description(comparaison, DEBUT_COMPARAISON, FIN_COMPARAISON),
        "decalage_simule_c": DECALAGE_SIMULE_C,
        "methode": "Test de Kolmogorov-Smirnov à deux échantillons, bilatéral ; p < 0,05.",
        "limites": "Les heures autocorrélées ne sont pas indépendantes ; saison et taille affectent le résultat. Une dérive de température prévue ne démontre pas une baisse de performance.",
        "resultats": resultats,
    }
    with (dossier / "contexte.json").open("x", encoding="utf-8") as fichier:
        json.dump(contexte, fichier, ensure_ascii=False, indent=2, allow_nan=False)
        fichier.write("\n")
    return contexte


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HISTORIQUE, help="Chemin du fichier CSV source.")
    parser.add_argument("--dossier", type=Path, default=DOSSIER_RAPPORTS, help="Dossier de sortie inexistant.")
    args = parser.parse_args()
    try:
        contexte = generer(args.source, args.dossier)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Erreur : {exc}\n")
    print(f"Rapports créés dans : {args.dossier}")
    for nom, resultat in contexte["resultats"].items():
        etat = "dérive détectée" if resultat["derive_detectee"] else "dérive non détectée"
        print(f"  {nom} : {etat} (p = {resultat['p_valeur_ks_bilateral']:.6g})")
    print("Attention : une dérive de température prévue ne démontre pas une baisse de performance.")


if __name__ == "__main__":
    main()
