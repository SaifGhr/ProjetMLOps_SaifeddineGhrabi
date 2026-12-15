"""Comparer deux jeux synthétiques ; une simulation éventuelle reste en mémoire."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from .validation import HISTORIQUE, enregistrer_rapport, lire_donnees, valider

VARIABLES = ("demand_mw_synthetic", "temperature_forecast_c")


def empreinte(fichier: Path) -> str:
    hachage = hashlib.sha256()
    with fichier.open("rb") as entree:
        for bloc in iter(lambda: entree.read(1024 * 1024), b""):
            hachage.update(bloc)
    return hachage.hexdigest()


def comparer(reference: pd.DataFrame, courant: pd.DataFrame, *, alpha: float = 0.05,
             seuil_ks: float = 0.10, minimum: int = 20,
             decalage_temperature: float | None = None) -> dict:
    """Comparer globalement et par ville, avec correction de Bonferroni.

    La dérive est signalée si p corrigée < alpha ET statistique KS >= seuil_ks.
    La simulation éventuelle décale uniquement la température courante en mémoire.
    """
    if not 0 < alpha < 1 or not 0 <= seuil_ks <= 1 or minimum < 2:
        raise ValueError("Paramètres invalides : 0 < alpha < 1, 0 <= seuil KS <= 1 et minimum >= 2.")
    if decalage_temperature is not None and not math.isfinite(decalage_temperature):
        raise ValueError("Le décalage simulé doit être un nombre fini.")
    for nom, table in (("référence", reference), ("courant", courant)):
        controle = valider(table)
        if not controle["valide"]:
            erreurs = ", ".join(c["nom"] for c in controle["controles"] if c["erreurs"])
            raise ValueError(f"Jeu {nom} invalide : {erreurs}.")
    ref = reference.copy(deep=True)
    cur = courant.copy(deep=True)
    for table in (ref, cur):
        table["city"] = table["city"].astype(str).str.strip()
        for variable in VARIABLES:
            table[variable] = pd.to_numeric(table[variable]).astype(float)
    if decalage_temperature is not None:
        cur["temperature_forecast_c"] += decalage_temperature
    villes_ref = set(ref["city"])
    villes_cur = set(cur["city"])
    communes = sorted(villes_ref & villes_cur)
    compositions = {"absentes_du_courant": sorted(villes_ref - villes_cur),
                    "nouvelles_dans_le_courant": sorted(villes_cur - villes_ref)}
    groupes = [("global", "ensemble", ref, cur)]
    groupes.extend(("ville", ville, ref[ref["city"] == ville], cur[cur["city"] == ville]) for ville in communes)
    essais = [(portee, nom, variable, r[variable].to_numpy(), c[variable].to_numpy())
              for portee, nom, r, c in groupes for variable in VARIABLES]
    nombre_tests = sum(len(a) >= minimum and len(b) >= minimum for _, _, _, a, b in essais)
    resultats = []
    for portee, nom, variable, a, b in essais:
        mesure = {"portee": portee, "groupe": nom, "variable": variable,
                  "n_reference": len(a), "n_courant": len(b)}
        if len(a) < minimum or len(b) < minimum:
            mesure.update({"statut": "donnees_insuffisantes", "minimum_par_jeu": minimum})
        else:
            test = ks_2samp(a, b, alternative="two-sided", method="auto")
            p_corrigee = min(1.0, float(test.pvalue) * nombre_tests)
            statistique = float(test.statistic)
            detectee = p_corrigee < alpha and statistique >= seuil_ks
            mesure.update({"statut": "derive_detectee" if detectee else "aucune_derive_detectee",
                           "ks": statistique, "p_brute": float(test.pvalue), "p_bonferroni": p_corrigee,
                           "distance_wasserstein_unite_variable": float(wasserstein_distance(a, b)),
                           "mediane_reference": float(np.median(a)), "mediane_courante": float(np.median(b))})
        resultats.append(mesure)
    changement_villes = bool(compositions["absentes_du_courant"] or compositions["nouvelles_dans_le_courant"])
    detection = changement_villes or any(r["statut"] == "derive_detectee" for r in resultats)
    incomplet = any(r["statut"] == "donnees_insuffisantes" for r in resultats)
    statut = "derive_detectee" if detection else "donnees_insuffisantes" if incomplet or not nombre_tests else "aucune_derive_detectee"
    if detection:
        action = "Examiner les villes et variables signalées, la qualité, la période et la saison ; décider ensuite si une réévaluation ou un réentraînement est approprié. Aucune promotion automatique."
    elif statut == "donnees_insuffisantes":
        action = "Collecter davantage de lignes comparables par ville et variable avant de conclure."
    else:
        action = "Poursuivre la surveillance ; une absence de signal ne prouve pas l'absence de dérive."
    if detection and incomplet:
        action += " Certains groupes restent toutefois trop petits pour être évalués."
    return {
        "type": "comparaison_distributions_synthetiques",
        "cree_utc": datetime.now(timezone.utc).isoformat(),
        "statut": statut,
        "simulation": {"active": decalage_temperature is not None,
                       "description": "Décalage volontaire de la température courante en mémoire uniquement" if decalage_temperature is not None else "Aucune simulation",
                       "decalage_temperature_c": decalage_temperature},
        "composition_villes": compositions,
        "methode": {"test": "Kolmogorov-Smirnov bilatéral à deux échantillons", "correction": "Bonferroni sur les tests exécutés",
                    "nombre_tests": nombre_tests, "alpha": alpha, "seuil_minimum_ks": seuil_ks,
                    "minimum_par_echantillon": minimum,
                    "regle": "p corrigée < alpha et KS >= seuil ; changement de villes également signalé"},
        "resultats": resultats,
        "action_recommandee": action,
        "limites": "Les observations temporelles peuvent être dépendantes ; les p-valeurs sont indicatives. Comparer des périodes et saisons appropriées. Le résultat ne mesure pas directement la qualité des prévisions.",
    }


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Comparer deux CSV synthétiques sans modifier les données.")
    parseur.add_argument("--reference", type=Path, default=HISTORIQUE)
    parseur.add_argument("--courant", type=Path, required=True)
    parseur.add_argument("--alpha", type=float, default=0.05)
    parseur.add_argument("--seuil-ks", type=float, default=0.10)
    parseur.add_argument("--minimum", type=int, default=20)
    parseur.add_argument("--simuler-decalage-temperature", type=float, metavar="DEGRES_C", help="Simuler explicitement un décalage en mémoire uniquement")
    parseur.add_argument("--rapport", type=Path, help="Créer un JSON sans écraser un fichier existant")
    args = parseur.parse_args(argv)
    try:
        resultat = comparer(lire_donnees(args.reference), lire_donnees(args.courant), alpha=args.alpha,
                           seuil_ks=args.seuil_ks, minimum=args.minimum,
                           decalage_temperature=args.simuler_decalage_temperature)
        resultat["sources"] = {"reference": {"fichier": args.reference.name, "sha256": empreinte(args.reference)},
                               "courant": {"fichier": args.courant.name, "sha256": empreinte(args.courant)}}
        if args.rapport:
            enregistrer_rapport(resultat, args.rapport)
        print(json.dumps(resultat, ensure_ascii=False, indent=2, allow_nan=False))
        return 3 if resultat["statut"] == "donnees_insuffisantes" else 0
    except (OSError, ValueError) as exc:
        print(json.dumps({"niveau": "erreur", "operation": "derive", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
