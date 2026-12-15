"""Schéma Feast : météo prévue et calendrier, sans cible de consommation."""
from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64
from feast.value_type import ValueType

VIEW_NAME = "meteo_calendrier"
FLOAT_FEATURES = ["temperature_forecast_c"]
INTEGER_FEATURES = ["heure", "jour_semaine", "mois", "hiver"]
FEATURES = FLOAT_FEATURES + INTEGER_FEATURES


def construire_definitions(repo_path: Path):
    """Fixer la source à ce dépôt, afin de pouvoir le déplacer et le réenregistrer."""
    ville = Entity(name="ville", join_keys=["city"], value_type=ValueType.STRING,
                   description="Ville canonique")
    heure_cible = Entity(name="heure_cible", join_keys=["valid_time_key"],
                         value_type=ValueType.STRING,
                         description="Heure météo cible UTC au format YYYY-MM-DDTHH:MM:SSZ")
    source = FileSource(
        name="meteo_calendrier_parquet",
        path=str(Path(repo_path).resolve() / "data" / "meteo_calendrier.parquet"),
        timestamp_field="forecast_event_timestamp",
        description="Horodatage calculé : heure cible moins 24 h, non vérifié comme publication réelle.",
    )
    vue = FeatureView(
        name=VIEW_NAME,
        entities=[ville, heure_cible],
        ttl=timedelta(hours=48),
        schema=[Field(name=n, dtype=Float64) for n in FLOAT_FEATURES]
               + [Field(name=n, dtype=Int64) for n in INTEGER_FEATURES],
        source=source,
        online=False,
        description="Météo prévue et calendrier de l'heure cible, sur données synthétiques.",
    )
    return ville, heure_cible, vue


# Déclarations également découvrables par « feast apply » depuis ce dépôt.
ville, heure_cible, meteo_calendrier = construire_definitions(Path(__file__).resolve().parent)
