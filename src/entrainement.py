"""Entraîner deux candidats, sélectionner sur 2024 et tester le seul gagnant en 2025."""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .commun import RACINE, FUSEAU, VILLES, FEATURES, construire_variables, dates_utc, nombres, ville_canonique


def metriques(reel, predit):
    return {"nb_heures": int(len(reel)),
            "mae_mw": float(mean_absolute_error(reel, predit)),
            "rmse_mw": float(np.sqrt(mean_squared_error(reel, predit))),
            "r2": float(r2_score(reel, predit)) if len(reel) > 1 else None}


def charger_historique(chemin):
    df = pd.read_csv(chemin)
    colonnes = {"city", "timestamp_utc", "demand_mw_synthetic", "temperature_forecast_c"}
    if not colonnes.issubset(df.columns):
        raise ValueError("Historique : colonnes nécessaires absentes : " + str(sorted(colonnes - set(df.columns))))
    df["city"] = df["city"].map(ville_canonique)
    df["timestamp_utc"] = dates_utc(df["timestamp_utc"], "historique")
    df["demand_mw_synthetic"] = nombres(df["demand_mw_synthetic"], "cible", positif=True)
    df["temperature_forecast_c"] = nombres(df["temperature_forecast_c"], "météo", meteo=True)
    if df.duplicated(["city", "timestamp_utc"]).any():
        raise ValueError("Doublons ville et heure UTC dans l'historique.")
    df = df.sort_values(["city", "timestamp_utc"]).reset_index(drop=True)
    local = df["timestamp_utc"].dt.tz_convert(FUSEAU)
    df["annee_locale"] = local.dt.year
    df["mois_local"] = local.dt.month
    if not df["annee_locale"].isin([2023, 2024, 2025]).all():
        raise ValueError("L'historique doit se limiter aux années locales 2023 à 2025.")
    for annee in (2023, 2024, 2025):
        absentes = set(VILLES) - set(df.loc[df.annee_locale == annee, "city"])
        if absentes:
            raise ValueError(f"Année {annee}, villes sans données : {sorted(absentes)}")
    return df


def couverture(df):
    # Les heures absentes sont signalées, jamais remplies ni prédites comme évaluation.
    resultats = {}
    for ville in VILLES:
        resultats[ville] = {}
        for annee in (2023, 2024, 2025):
            d = df[(df.city == ville) & (df.annee_locale == annee)]
            debut = pd.Timestamp(f"{annee}-01-01", tz=FUSEAU).tz_convert("UTC")
            fin = pd.Timestamp(f"{annee + 1}-01-01", tz=FUSEAU).tz_convert("UTC")
            attendues = len(pd.date_range(debut, fin, freq="h", inclusive="left"))
            resultats[ville][str(annee)] = {"heures_presentes": len(d), "heures_attendues": attendues,
                                             "heures_absentes": attendues - len(d),
                                             "mois_presents": sorted(map(int, d.mois_local.unique()))}
    return resultats


def evaluer_semaines(predictions):
    """Évaluer les semaines locales lundi-dimanche complètes de 2025."""
    semaines = []
    for ville in VILLES:
        index = predictions[predictions.city == ville].set_index("timestamp_utc").sort_index()
        for debut in pd.date_range("2025-01-06", "2025-12-22", freq="W-MON"):
            a = debut.tz_localize(FUSEAU).tz_convert("UTC")
            b = (debut + pd.Timedelta(days=7)).tz_localize(FUSEAU).tz_convert("UTC")
            attendues = pd.date_range(a, b, freq="h", inclusive="left")
            semaine = index.reindex(attendues)
            if semaine["reel_mw_synthetique"].notna().all():
                score = metriques(semaine["reel_mw_synthetique"], semaine["prediction_mw_synthetique"])
                semaines.append({"city": ville, "debut_local": debut.strftime("%Y-%m-%d"), **score})
    if not semaines:
        raise ValueError("Aucune semaine locale complète dans le test.")
    par_ville = {}
    for ville in VILLES:
        subset = [s for s in semaines if s["city"] == ville]
        if not subset:
            raise ValueError(f"Aucune semaine complète pour {ville}.")
        n = sum(s["nb_heures"] for s in subset)
        par_ville[ville] = {"nb_semaines": len(subset), "nb_heures": n,
                            "mae_mw_ponderee": sum(s["mae_mw"] * s["nb_heures"] for s in subset) / n}
    n = sum(s["nb_heures"] for s in semaines)
    return {"definition": "Semaines locales lundi-dimanche complètes de 2025, sans chevauchement ; jours civils de 23 ou 25 heures conservés.",
            "limite": "Les températures archivées sont des prévisions nominales à 24 h, pas une seule prévision météo émise à J-7. Ce score ne valide pas un horizon météo réel à 7 jours.",
            "nb_semaines_ville": len(semaines), "nb_heures": n,
            "mae_mw_ponderee": sum(s["mae_mw"] * s["nb_heures"] for s in semaines) / n,
            "par_ville": par_ville, "semaines": semaines}


def entrainer(chemin, sortie):
    df = charger_historique(chemin)
    X = construire_variables(df.city, df.timestamp_utc, df.temperature_forecast_c)
    y = df.demand_mw_synthetic
    train, val, test = (df.annee_locale == an for an in (2023, 2024, 2025))
    candidats = {
        "Ridge_StandardScaler": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250, max_leaf_nodes=31, min_samples_leaf=30,
            learning_rate=0.06, l2_regularization=1.0, early_stopping=False, random_state=42),
    }
    validation = {}
    # Aucun calcul d'ajustement n'utilise validation ou test. Le test est consulté après sélection.
    with threadpool_limits(limits=4):
        for nom, modele in candidats.items():
            print(f"Entraînement : {nom}...", flush=True)
            modele.fit(X.loc[train], y.loc[train])
            estimation = modele.predict(X.loc[val])
            validation[nom] = metriques(y.loc[val], estimation)
            validation[nom]["par_ville"] = {
                ville: metriques(y.loc[val & (df.city == ville)], estimation[(df.loc[val, "city"] == ville).to_numpy()])
                for ville in VILLES}
        gagnant = min(candidats, key=lambda n: validation[n]["mae_mw"])
        modele = candidats[gagnant]
        prediction_train = modele.predict(X.loc[train])
        prediction = modele.predict(X.loc[test])
    nombres(prediction, "prévisions du test", positif=True)
    print(f"Sélection sur MAE 2024 : {gagnant}", flush=True)
    score_train = metriques(y.loc[train], prediction_train)
    score_train["par_ville"] = {
        ville: metriques(y.loc[train & (df.city == ville)], prediction_train[(df.loc[train, "city"] == ville).to_numpy()])
        for ville in VILLES}
    seuils = {}
    for ville in VILLES:
        hiver = y.loc[train & (df.city == ville) & df.mois_local.isin([12, 1, 2])]
        if hiver.empty:
            raise ValueError(f"Aucun exemple hivernal d'entraînement pour {ville}.")
        seuils[ville] = float(hiver.quantile(0.95))

    donnees_test = df.loc[test].copy()
    donnees_test["reel_mw_synthetique"] = donnees_test["demand_mw_synthetic"]
    donnees_test["prediction_mw_synthetique"] = prediction
    donnees_test["timestamp_local"] = donnees_test.timestamp_utc.dt.tz_convert(FUSEAU).astype(str)
    sorties = donnees_test[["city", "timestamp_utc", "timestamp_local", "temperature_forecast_c",
                            "reel_mw_synthetique", "prediction_mw_synthetique"]].copy()
    score_test = metriques(sorties.reel_mw_synthetique, sorties.prediction_mw_synthetique)
    score_test["par_ville"] = {v: metriques(g.reel_mw_synthetique, g.prediction_mw_synthetique)
                               for v, g in sorties.groupby("city")}
    score_semaine = evaluer_semaines(sorties)
    mesures = {"avertissement": "Cible municipale synthétique non mesurée : résultat expérimental sans garantie, impropre aux décisions opérationnelles.",
               "fuseau": FUSEAU, "features": FEATURES,
               "decoupage": {"entrainement": "année locale 2023 et avant dans le jeu fourni", "validation": "année locale 2024", "test": "année locale 2025"},
               "couverture": couverture(df), "validation_2024": validation,
               "entrainement_2023_gagnant": score_train,
               "selection": {"critere": "MAE horaire globale minimale sur 2024", "gagnant": gagnant,
                              "ajustement_final": "le gagnant reste entraîné exclusivement sur 2023 ; aucune réutilisation de la validation"},
               "test_2025_gagnant": score_test, "evaluation_semaines_test": score_semaine,
               "seuils_mw_p95_hiver_entrainement": seuils,
               "versions": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}}
    paquet = {"modele": modele, "nom": gagnant, "features": FEATURES, "cities": list(VILLES),
              "thresholds_mw": seuils,
              "description": "Prévision horaire synthétique expérimentale, non mesurée, sans garantie ; entrées météo et calendrier pour cinq villes.",
              "scikit_learn_version": sklearn.__version__,
              "months_train_by_city": {v: sorted(map(int, df.loc[train & (df.city == v), "mois_local"].unique())) for v in VILLES}}
    sortie.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquet, sortie / "modele.joblib", compress=3)
    (sortie / "metriques.json").write_text(json.dumps(mesures, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sorties.to_csv(sortie / "predictions_test.csv", index=False)
    print(f"Entraînement 2023 : {int(train.sum())} heures ; validation 2024 : {int(val.sum())} ; test 2025 : {int(test.sum())}.")
    print(f"Entraînement {gagnant} : MAE {score_train['mae_mw']:.2f} MW ; RMSE {score_train['rmse_mw']:.2f} MW ; R² {score_train['r2']:.3f}")
    for nom, score in validation.items():
        print(f"Validation {nom} : MAE {score['mae_mw']:.2f} MW ; RMSE {score['rmse_mw']:.2f} MW ; R² {score['r2']:.3f}")
    print(f"Test du gagnant : MAE {score_test['mae_mw']:.2f} MW ; RMSE {score_test['rmse_mw']:.2f} MW ; R² {score_test['r2']:.3f}")
    print(f"Semaines complètes : {score_semaine['nb_semaines_ville']} ville-semaines ; MAE {score_semaine['mae_mw_ponderee']:.2f} MW.")
    print(f"Artefacts écrits dans {sortie}")


def main():
    parser = argparse.ArgumentParser(description="Entraîner et évaluer deux modèles horaires sur données synthétiques.")
    parser.add_argument("--donnees", type=lambda p: __import__('pathlib').Path(p), default=RACINE / "data" / "municipal" / "historique_synthetique.csv", help="Chemin du CSV horaire synthétique.")
    parser.add_argument("--sortie", type=lambda p: __import__('pathlib').Path(p), default=RACINE / "artefacts", help="Dossier des trois artefacts produits.")
    parser.add_argument("--ecraser", action="store_true", help="Autoriser le remplacement des trois artefacts existants.")
    args = parser.parse_args()
    if not args.ecraser and any((args.sortie / n).exists() for n in ("modele.joblib", "metriques.json", "predictions_test.csv")):
        parser.error("Artefact déjà présent : utiliser --ecraser, ou choisir un autre dossier --sortie.")
    try:
        entrainer(args.donnees, args.sortie)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Erreur d'entraînement : {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
