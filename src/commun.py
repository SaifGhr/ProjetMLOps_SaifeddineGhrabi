"""Contrats communs : une heure UTC, son calendrier local et sa météo prévue."""
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
FUSEAU = "America/Toronto"
VILLES = {
    "Québec": (46.8139, -71.2080),
    "Montréal": (45.5017, -73.5673),
    "Laval": (45.6066, -73.7124),
    "Gatineau": (45.4765, -75.7013),
    "Lévis": (46.8033, -71.1779),
}
FEATURES = ["temperature_forecast_c", "heure", "jour_semaine", "mois", "hiver"] + [
    "ville_" + ville for ville in VILLES
]


def ville_canonique(valeur):
    def cle(texte):
        return "".join(c for c in unicodedata.normalize("NFKD", texte.casefold().strip())
                       if not unicodedata.combining(c))
    if not isinstance(valeur, str):
        raise ValueError("Nom de ville invalide.")
    villes = {cle(v): v for v in VILLES}
    if cle(valeur) not in villes:
        raise ValueError("Ville inconnue. Choix : " + ", ".join(VILLES))
    return villes[cle(valeur)]


def dates_utc(valeurs, etiquette):
    # Un fuseau explicite évite que pandas interprète une date naïve comme UTC.
    series = pd.Series(valeurs).astype(str)
    if not series.str.contains(r"(?:Z|[+-]\d\d:\d\d)$", regex=True).all():
        raise ValueError(f"{etiquette} : chaque date doit inclure Z ou un décalage UTC.")
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(series, utc=True, errors="raise", format="mixed"))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{etiquette} : dates invalides.") from exc
    if dates.isna().any() or (dates != dates.floor("h")).any():
        raise ValueError(f"{etiquette} : dates manquantes ou non alignées sur l'heure.")
    return dates


def nombres(valeurs, etiquette, *, manquants=False, positif=False, meteo=False):
    if any(isinstance(v, (bool, np.bool_)) for v in valeurs):
        raise ValueError(f"{etiquette} : un booléen n'est pas un nombre valide.")
    try:
        result = pd.to_numeric(pd.Series(valeurs), errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{etiquette} doit être numérique.") from exc
    if np.isinf(result).any() or (not manquants and np.isnan(result).any()):
        raise ValueError(f"{etiquette} : valeurs manquantes ou infinies.")
    present = result[~np.isnan(result)]
    if positif and (present <= 0).any():
        raise ValueError(f"{etiquette} : seules les valeurs strictement positives sont acceptées.")
    if meteo and ((present < -70) | (present > 60)).any():
        raise ValueError(f"{etiquette} : température hors plage plausible [-70, 60] °C.")
    return result


def construire_variables(villes, timestamps, temperatures):
    """Transformer des entrées horaire UTC ; aucun état d'autres heures n'est requis."""
    villes = [ville_canonique(v) for v in villes]
    dates = dates_utc(timestamps, "timestamp_utc")
    temp = nombres(temperatures, "temperature_forecast_c", meteo=True)
    if len(villes) != len(dates) or len(temp) != len(dates):
        raise ValueError("Nombre de villes, dates et températures différent.")
    locales = dates.tz_convert(FUSEAU)
    matrice = pd.DataFrame({"temperature_forecast_c": temp, "heure": locales.hour,
                            "jour_semaine": locales.dayofweek, "mois": locales.month,
                            "hiver": locales.month.isin([12, 1, 2]).astype(int)})
    for ville in VILLES:
        matrice["ville_" + ville] = np.array([int(v == ville) for v in villes])
    return matrice[FEATURES]
