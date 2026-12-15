"""Contrôle de qualité d'un historique municipal avec Great Expectations.

Le contexte GX, le lot pandas et la copie volontairement corrompue restent en
mémoire. Le CSV d'entrée est uniquement lu ; aucun rapport n'est écrit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

# Cette variable doit être définie avant l'import et l'initialisation de GX.
os.environ["GX_ANALYTICS_ENABLED"] = "False"

import great_expectations as gx
import great_expectations.expectations as gxe
import numpy as np
import pandas as pd
from great_expectations.data_context.types.base import ProgressBarsConfig

RACINE = Path(__file__).resolve().parents[1]
HISTORIQUE = RACINE / "data" / "municipal" / "historique_synthetique.csv"
COLONNES = ("city", "timestamp_utc", "demand_mw_synthetic", "temperature_forecast_c")
VILLES = ("Québec", "Montréal", "Laval", "Gatineau", "Lévis")

# Accepter uniquement des dates ISO comportant un fuseau explicite, puis les
# normaliser en UTC avant le contrôle horaire et l'unicité ville-instant.
FORMAT_DATE = (
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})"
)


def lire_csv(chemin: str | Path) -> pd.DataFrame:
    """Lire le CSV en texte, sans accepter d'en-tête ou de lignes ambiguës."""
    chemin = Path(chemin)
    try:
        with chemin.open("r", encoding="utf-8-sig", newline="") as fichier:
            lecteur = csv.reader(fichier, strict=True)
            en_tete = next(lecteur, None)
            if not en_tete:
                raise ValueError("Le CSV est vide ou ne contient pas d'en-tête.")
            doublons = [nom for nom, nombre in Counter(en_tete).items() if nombre > 1]
            if doublons:
                raise ValueError("Noms de colonnes répétés : " + ", ".join(doublons))
            for ligne in lecteur:
                if len(ligne) != len(en_tete):
                    raise ValueError(
                        f"Nombre de champs incorrect vers la ligne {lecteur.line_num} : "
                        f"{len(ligne)} au lieu de {len(en_tete)}."
                    )
    except csv.Error as erreur:
        raise ValueError(f"CSV mal formé : {erreur}") from erreur
    return pd.read_csv(chemin, dtype=str, encoding="utf-8-sig", on_bad_lines="error")


def valider_dataframe(donnees: pd.DataFrame) -> dict:
    """Évaluer de vraies attentes GX sans modifier le DataFrame fourni.

    Les règles dépendant d'une colonne absente sont omises, mais une attente
    de présence échoue explicitement. Des indicateurs intermédiaires servent
    aux règles GX de conversion, de finitude et de normalisation temporelle.
    """
    if not isinstance(donnees, pd.DataFrame):
        raise TypeError("Le lot à valider doit être un DataFrame pandas.")
    if donnees.columns.has_duplicates:
        raise ValueError("Le lot contient des noms de colonnes répétés.")

    lot = donnees.copy(deep=True).reset_index(drop=True)
    colonnes_presentes = set(lot.columns)
    if "timestamp_utc" in colonnes_presentes:
        texte = lot["timestamp_utc"].astype("string")
        format_valide = texte.str.fullmatch(FORMAT_DATE, na=False)
        dates = pd.to_datetime(texte.where(format_valide), format="ISO8601", utc=True, errors="coerce")
        lot["__gx_date_heure_valide"] = (dates.notna() & (dates == dates.dt.floor("h"))).astype(bool)
        lot["__gx_instant_utc"] = dates.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    for colonne, nom in (("temperature_forecast_c", "temperature"), ("demand_mw_synthetic", "demande")):
        if colonne in colonnes_presentes:
            valeurs = lot[colonne]
            interdites = valeurs.map(lambda x: isinstance(x, (bool, np.bool_, complex, np.complexfloating)))
            nombres = pd.to_numeric(valeurs.where(~interdites), errors="coerce").astype("float64")
            lot[f"__gx_{nom}_numerique"] = nombres
            lot[f"__gx_{nom}_finie"] = np.isfinite(nombres).astype(bool)

    contexte = gx.get_context(mode="ephemeral")
    contexte.enable_analytics(False)
    contexte.variables.progress_bars = ProgressBarsConfig(globally=False)
    source = contexte.data_sources.add_pandas(name="source_municipale")
    actif = source.add_dataframe_asset(name="historique")
    definition = actif.add_batch_definition_whole_dataframe("lot_en_memoire")
    lot_gx = definition.get_batch(batch_parameters={"dataframe": lot})
    suite = gx.ExpectationSuite(name="qualite_historique_municipal")

    def ajouter(nom: str, classe, **parametres) -> None:
        suite.add_expectation(classe(meta={"nom_regle": nom}, **parametres))

    ajouter("lot_non_vide", gxe.ExpectTableRowCountToBeBetween, min_value=1)
    for colonne in COLONNES:
        ajouter(f"colonne_{colonne}_presente", gxe.ExpectColumnToExist, column=colonne)
        if colonne in colonnes_presentes:
            ajouter(f"{colonne}_non_nulle", gxe.ExpectColumnValuesToNotBeNull, column=colonne)
    if "city" in colonnes_presentes:
        ajouter("ville_reconnue", gxe.ExpectColumnValuesToBeInSet, column="city", value_set=list(VILLES))
    if "timestamp_utc" in colonnes_presentes:
        ajouter("date_avec_fuseau_et_heure_pleine", gxe.ExpectColumnValuesToBeInSet,
                column="__gx_date_heure_valide", value_set=[True])
    if {"city", "timestamp_utc"}.issubset(colonnes_presentes):
        ajouter("ville_instant_unique", gxe.ExpectCompoundColumnsToBeUnique,
                column_list=["city", "__gx_instant_utc"], ignore_row_if="any_value_is_missing")
    if "temperature_forecast_c" in colonnes_presentes:
        ajouter("temperature_convertible", gxe.ExpectColumnValuesToNotBeNull, column="__gx_temperature_numerique")
        ajouter("temperature_finie", gxe.ExpectColumnValuesToBeInSet, column="__gx_temperature_finie", value_set=[True])
        ajouter("temperature_entre_moins_70_et_60", gxe.ExpectColumnValuesToBeBetween,
                column="__gx_temperature_numerique", min_value=-70, max_value=60)
    if "demand_mw_synthetic" in colonnes_presentes:
        ajouter("demande_convertible", gxe.ExpectColumnValuesToNotBeNull, column="__gx_demande_numerique")
        ajouter("demande_finie", gxe.ExpectColumnValuesToBeInSet, column="__gx_demande_finie", value_set=[True])
        ajouter("demande_strictement_positive", gxe.ExpectColumnValuesToBeBetween,
                column="__gx_demande_numerique", min_value=0, strict_min=True)

    evaluation = lot_gx.validate(suite, result_format={"result_format": "BASIC", "partial_unexpected_count": 0})
    regles = []
    for resultat in evaluation.results:
        details = resultat.result or {}
        regle = {
            "nom": resultat.expectation_config.meta["nom_regle"],
            "attente_great_expectations": resultat.expectation_config.type,
            "conforme": bool(resultat.success),
        }
        if details.get("unexpected_count") is not None:
            regle["nombre_valeurs_non_conformes"] = int(details["unexpected_count"])
        if details.get("element_count") is not None:
            regle["nombre_valeurs_evaluees"] = int(details["element_count"])
        regles.append(regle)
    regles.sort(key=lambda regle: regle["nom"])
    return {
        "conforme": bool(evaluation.success),
        "nombre_lignes": len(lot),
        "nombre_regles_evaluees": len(regles),
        "nombre_regles_en_echec": sum(not regle["conforme"] for regle in regles),
        "regles": regles,
    }


def creer_copie_corrompue(donnees: pd.DataFrame) -> pd.DataFrame:
    """Injecter différentes anomalies et un doublon dans une copie en mémoire."""
    if not isinstance(donnees, pd.DataFrame):
        raise TypeError("Le lot à corrompre doit être un DataFrame pandas.")
    if donnees.empty or not set(COLONNES).issubset(donnees.columns) or donnees.columns.has_duplicates:
        raise ValueError("La démonstration exige un lot non vide avec les quatre colonnes distinctes.")
    copie = pd.concat([donnees.copy(deep=True), donnees.iloc[[-1, -1]].copy()], ignore_index=True)
    # Les colonnes peuvent avoir un dtype numérique : passer en objet avant les injections.
    for colonne in COLONNES:
        copie[colonne] = copie[colonne].astype(object)
    copie.loc[0, "city"] = "Ville inconnue"
    copie.loc[0, "timestamp_utc"] = "date-invalide"
    copie.loc[0, "temperature_forecast_c"] = 999.0
    copie.loc[0, "demand_mw_synthetic"] = 0.0
    return copie


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Contrôler un historique municipal synthétique avec Great Expectations.")
    parseur.add_argument("--csv", type=Path, default=HISTORIQUE, help="Chemin du CSV à lire, sans modification.")
    args = parseur.parse_args(argv)
    try:
        donnees = lire_csv(args.csv)
        source = valider_dataframe(donnees)
        rapport = {
            "moteur": f"Great Expectations {gx.__version__}",
            "avertissement": "Données synthétiques : ce contrôle ne certifie pas des mesures municipales réelles.",
            "source_lue_sans_modification": str(args.csv),
            "lot_source": source,
            "copie_corrompue_en_memoire": None,
            "demonstration_reussie": False,
        }
        # Ne pas poursuivre la démonstration ni donner un signal positif si le lot est corrompu.
        if source["conforme"]:
            corrompue = valider_dataframe(creer_copie_corrompue(donnees))
            rapport["copie_corrompue_en_memoire"] = corrompue
            rapport["demonstration_reussie"] = not corrompue["conforme"]
        print(json.dumps(rapport, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if rapport["demonstration_reussie"] else 1
    except (OSError, UnicodeError, ValueError, TypeError, pd.errors.ParserError) as erreur:
        print(f"Erreur de lecture ou de validation : {erreur}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
