"""Reconstituer la cible non mesurée à partir des trois instantanés locaux.

Calcul adapté de la méthode de synthèse des sources : total mensuel de référence
x profil provincial / moyenne provinciale sur 720 h x correctif météo.
Une valeur provinciale datée t représente la fin de l'heure précédente ; la
cible et la météo datées t représentent le début de la nouvelle heure.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from .commun import RACINE, FUSEAU, VILLES, dates_utc, nombres, ville_canonique


def reconstituer(province, mensuel, meteo):
    """Retourner (heures, exclusions). Les données d'entrée ne sont pas modifiées."""
    p = province.copy()
    p["timestamp_utc"] = dates_utc(p["timestamp_utc"], "province")
    p["demand_mw"] = nombres(p["demand_mw"], "demande provinciale", manquants=True, positif=True)
    if p["timestamp_utc"].duplicated().any():
        raise ValueError("Heures provinciales dupliquées.")
    p = p.set_index("timestamp_utc")["demand_mw"].sort_index()
    moyenne = p.rolling("720h", min_periods=720).mean()

    m = mensuel.copy()
    m["city"] = m["city"].map(ville_canonique)
    if not m["month"].astype(str).str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").all():
        raise ValueError("Les mois doivent avoir la forme AAAA-MM.")
    if m.duplicated(["city", "month"]).any():
        raise ValueError("Mois municipaux dupliqués.")
    m["consumption_kwh"] = nombres(m["consumption_kwh"], "consommation mensuelle", manquants=True, positif=True)
    if "sectors_present" in m:
        comptes = nombres(m["sectors_present"], "nombre de secteurs")
        if ((comptes < 0) | (comptes > 5) | (comptes != np.floor(comptes))).any():
            raise ValueError("Nombre de secteurs invalide.")
        if ((comptes == 0) != m["consumption_kwh"].isna().to_numpy()).any():
            raise ValueError("Incohérence entre secteurs et total mensuel.")
    m = m.set_index(["city", "month"])

    w = meteo.copy()
    w["timestamp_utc"] = dates_utc(w["timestamp_utc"], "météo")
    w["city"] = w["city"].map(ville_canonique)
    w["temperature_forecast_c"] = nombres(w["temperature_forecast_c"], "température", manquants=True, meteo=True)
    if w.duplicated(["city", "timestamp_utc"]).any():
        raise ValueError("Heures météo dupliquées.")
    groupes = {v: g.set_index("timestamp_utc")["temperature_forecast_c"] for v, g in w.groupby("city")}
    heures, exclus = [], []
    # Toute l'année locale est inspectée, même si une source ne couvre que certains mois.
    for ville in VILLES:
        serie = groupes.get(ville, pd.Series(dtype=float))
        for annee in (2023, 2024, 2025):
            for mois in range(1, 13):
                periode = pd.Period(f"{annee}-{mois:02d}", freq="M")
                debut = pd.Timestamp(periode.start_time, tz=FUSEAU).tz_convert("UTC")
                fin = pd.Timestamp((periode + 1).start_time, tz=FUSEAU).tz_convert("UTC")
                grille = pd.date_range(debut, fin, freq="h", inclusive="left")
                ref = periode - 24
                cle = (ville, str(ref))
                total = m.loc[cle, "consumption_kwh"] if cle in m.index else np.nan
                pv, pm, temp = p.reindex(grille), moyenne.reindex(grille), serie.reindex(grille)
                raisons = []
                if pd.isna(total):
                    raisons.append(f"total municipal de référence {ref} absent")
                for nom, valeurs in (("province", pv), ("moyenne provinciale 720 h", pm), ("météo", temp)):
                    if valeurs.isna().any():
                        raisons.append(f"{nom} : {int(valeurs.isna().sum())} heure(s) manquante(s)")
                if raisons:
                    exclus.append({"city": ville, "month": str(periode), "raisons": raisons})
                    continue
                rdebut = pd.Timestamp(ref.start_time, tz=FUSEAU).tz_convert("UTC")
                rfin = pd.Timestamp((ref + 1).start_time, tz=FUSEAU).tz_convert("UTC")
                nombre_heures = (rfin - rdebut) / pd.Timedelta(hours=1)
                cold = np.clip(18 - temp.to_numpy(), 0, 50)
                heat = np.clip(temp.to_numpy() - 22, 0, 50)
                demande = (total / 1000 / nombre_heures) * (pv.to_numpy() / pm.to_numpy()) * (1 + 0.02*cold + 0.01*heat)
                nombres(demande, "cible synthétique", positif=True)
                heures.append(pd.DataFrame({"city": ville, "timestamp_utc": grille,
                                            "demand_mw_synthetic": demande,
                                            "temperature_forecast_c": temp.to_numpy()}))
    if not heures:
        raise ValueError("Aucun mois complet reconstitué.")
    return pd.concat(heures, ignore_index=True).sort_values(["city", "timestamp_utc"]), exclus


def main():
    parser = argparse.ArgumentParser(description="Reconstruire la cible synthétique depuis les trois CSV locaux, sans téléchargement.")
    parser.add_argument("--ecraser", action="store_true", help="Autoriser le remplacement de l'historique et du bilan d'exclusions uniquement ; les sources restent intactes.")
    args = parser.parse_args()
    dest = RACINE / "data" / "municipal" / "historique_synthetique.csv"
    bilan = RACINE / "data" / "municipal" / "exclusions.json"
    if not args.ecraser and (dest.exists() or bilan.exists()):
        parser.error("Sortie déjà présente. Ajoutez --ecraser pour la remplacer ; les sources ne seront pas modifiées.")
    data = RACINE / "data"
    try:
        resultat, exclus = reconstituer(pd.read_csv(data / "province_horaire.csv"),
                                         pd.read_csv(data / "totaux_mensuels_sources.csv"),
                                         pd.read_csv(data / "temperatures_prevues_sources.csv"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        resultat.to_csv(dest, index=False)
        bilan.write_text(json.dumps({"politique": "Un mois incomplet est exclu intégralement, sans interpolation.",
                                     "exclusions": exclus}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{len(resultat)} heures synthétiques ; {len(exclus)} ville-mois exclus.")
        print(f"Écrit : {dest} et {bilan}. Les trois sources n'ont pas été modifiées.")
    except (OSError, KeyError, ValueError) as exc:
        print(f"Erreur de reconstitution : {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
