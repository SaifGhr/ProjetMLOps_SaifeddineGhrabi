"""Contrats météo/calendrier et jointure historique Feast en dépôt temporaire."""
from pathlib import Path
import shutil

import pandas as pd
import pytest

pytest.importorskip("feast", reason="Tests Feast : installer requirements-feast.txt dans .venv-features")

from feature_store.municipal_features import FEATURES
from src.feast_demo import (
    PARQUET_NAME, REPO, _requetes, demontrer, enregistrer, preparer, preparer_table,
    recuperer_historique,
)


@pytest.fixture
def entree(tmp_path):
    path = tmp_path / "entree.csv"
    # L'heure d'été saute de 01 h à 03 h en heure locale le 12 mars.
    pd.DataFrame({
        "city": ["Gatineau", "Gatineau", "Montréal"],
        "timestamp_utc": ["2023-03-12T06:00:00Z", "2023-03-12T07:00:00Z", "2023-03-12T06:00:00Z"],
        "temperature_forecast_c": [-2.5, -2.0, 1.25],
        "demand_mw_synthetic": [9001, 9002, 9003],
    }).to_csv(path, index=False)
    return path


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "feature_store"
    path.mkdir()
    shutil.copyfile(REPO / "feature_store.yaml", path / "feature_store.yaml")
    return path


def test_preparation_sans_cible_et_calendrier_local(entree):
    table = preparer_table(entree)
    assert list(table.columns) == ["city", "valid_time_key", "forecast_event_timestamp", *FEATURES]
    assert "demand_mw_synthetic" not in table
    premiere, seconde = table[table.city == "Gatineau"].to_dict("records")
    assert premiere["forecast_event_timestamp"] == pd.Timestamp("2023-03-11T06:00:00Z")
    assert (premiere["heure"], seconde["heure"]) == (1, 3)
    assert (premiere["jour_semaine"], premiere["mois"], premiere["hiver"]) == (6, 3, 0)
    assert premiere["temperature_forecast_c"] == -2.5


def test_cible_absente_ou_illisible_sans_impact(entree):
    source = pd.read_csv(entree)
    source["demand_mw_synthetic"] = "sans lecture"
    source.to_csv(entree, index=False)
    a = preparer_table(entree)
    source.drop(columns="demand_mw_synthetic").to_csv(entree, index=False)
    pd.testing.assert_frame_equal(a, preparer_table(entree))


@pytest.mark.parametrize("colonne,valeur", [
    ("city", "Inconnue"),
    ("timestamp_utc", "2023-03-12T06:00:00"),
    ("timestamp_utc", "2023-03-12T06:30:00Z"),
    ("temperature_forecast_c", "not_a_number"),
    ("temperature_forecast_c", "inf"),
    ("temperature_forecast_c", "61"),
])
def test_refuse_entrees_invalides(entree, colonne, valeur):
    source = pd.read_csv(entree, dtype=str)
    source.loc[0, colonne] = valeur
    source.to_csv(entree, index=False)
    with pytest.raises(ValueError):
        preparer_table(entree)


def test_refuse_doublon_normalise(entree):
    source = pd.read_csv(entree)
    source.loc[1, "timestamp_utc"] = source.loc[0, "timestamp_utc"]
    source.to_csv(entree, index=False)
    with pytest.raises(ValueError, match="Doublon"):
        preparer_table(entree)


def test_requetes_fuseau_et_cible_exacte():
    table = pd.DataFrame({"city": ["montreal"], "valid_time_key": ["2023-03-12T01:00:00-05:00"],
                          "event_timestamp": ["2023-03-11T06:00:00Z"]})
    result = _requetes(table)
    assert result.loc[0, "city"] == "Montréal"
    assert result.loc[0, "valid_time_key"] == "2023-03-12T06:00:00Z"
    table.loc[0, "event_timestamp"] = "2023-03-11 06:00:00"
    with pytest.raises(ValueError, match="fuseau"):
        _requetes(table)
    table.loc[0, "event_timestamp"] = "2023-03-11T06:00:00Z"
    table.loc[0, "valid_time_key"] = "2023-03-12T06:30:00Z"
    with pytest.raises(ValueError, match="alignées"):
        _requetes(table)


def test_anti_ecrasement_parquet(entree, repo):
    preparer(entree, repo)
    path = repo / "data" / PARQUET_NAME
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        preparer(entree, repo)
    assert path.read_bytes() == original
    preparer(entree, repo, ecraser=True)
    assert path.is_file()
    assert len(pd.read_parquet(path)) == 3


def test_feast_reel_point_in_time_et_registre(entree, repo):
    preparer(entree, repo)
    store = enregistrer(repo)
    assert (repo / "data" / "registry.db").is_file()
    assert store.get_feature_view("meteo_calendrier").name == "meteo_calendrier"
    with pytest.raises(FileExistsError):
        enregistrer(repo)
    cible = "2023-03-12T06:00:00Z"
    requetes = pd.DataFrame({
        "city": ["Gatineau"] * 4 + ["Montréal"],
        "valid_time_key": [cible] * 3 + ["2023-03-12T08:00:00Z", cible],
        "event_timestamp": ["2023-03-11T05:59:59Z", "2023-03-11T06:00:00Z",
                            "2023-03-13T06:00:01Z", "2023-03-11T08:00:00Z", "2023-03-11T06:00:00Z"],
    })
    resultat = recuperer_historique(store, requetes)
    assert len(resultat) == 5
    gatineau = resultat[resultat.city == "Gatineau"].sort_values("event_timestamp").reset_index(drop=True)
    assert gatineau.loc[0, FEATURES].isna().all()  # avant événement calculé
    assert gatineau.loc[1, "temperature_forecast_c"] == -2.5
    assert gatineau.loc[1, "heure"] == 1
    assert gatineau.loc[2, FEATURES].isna().all()  # aucune météo d'une autre heure cible
    assert gatineau.loc[3, FEATURES].isna().all()  # au-delà du TTL de 48 h
    montreal = resultat[resultat.city == "Montréal"].iloc[0]
    assert montreal["temperature_forecast_c"] == 1.25
    assert "demand_mw_synthetic" not in resultat
    # Le fournisseur local peut omettre les absences ou dédupliquer :
    # le wrapper restitue toutes les demandes, sans inventer de valeur.
    uniques = requetes.iloc[[0, 1]]
    doubles = pd.concat([uniques, uniques], ignore_index=True)
    doublons = recuperer_historique(store, doubles)
    assert len(doublons) == 4
    assert doublons.iloc[[0, 2]][FEATURES].isna().all(axis=None)
    assert list(doublons.iloc[[1, 3]]["temperature_forecast_c"]) == [-2.5, -2.5]
    absent = recuperer_historique(store, requetes.iloc[[0]])
    assert len(absent) == 1 and absent.iloc[0][FEATURES].isna().all()
    resultat_demo = demontrer(repo)
    assert resultat_demo["avant_evenement"] == "aucune valeur"
    assert resultat_demo["a_evenement"]["temperature_forecast_c"] == -2.5
