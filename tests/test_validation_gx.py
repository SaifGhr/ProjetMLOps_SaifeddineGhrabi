"""Tests de la validation GX facultative ; ignorés si ses dépendances manquent."""
from __future__ import annotations

import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("numpy")
gx = pytest.importorskip("great_expectations")

from src import validation_gx as validation


@pytest.fixture
def lot():
    return pd.DataFrame([
        {"city": "Québec", "timestamp_utc": "2025-01-01T00:00:00Z",
         "demand_mw_synthetic": "100.5", "temperature_forecast_c": "-12"},
        {"city": "Montréal", "timestamp_utc": "2025-01-01 01:00:00+00:00",
         "demand_mw_synthetic": "500", "temperature_forecast_c": "20"},
    ])


def echec(resultat, nom):
    return any(regle["nom"] == nom and not regle["conforme"] for regle in resultat["regles"])


def test_lot_sain_et_immuable(lot):
    avant = lot.copy(deep=True)
    resultat = validation.valider_dataframe(lot)
    assert gx.__version__ == "1.24.1"
    assert resultat["conforme"]
    assert resultat["nombre_lignes"] == 2
    assert resultat["nombre_regles_evaluees"] == 18
    assert resultat["nombre_regles_en_echec"] == 0
    assert all(r["attente_great_expectations"].startswith("expect_") for r in resultat["regles"])
    pd.testing.assert_frame_equal(lot, avant)


@pytest.mark.parametrize("colonne", validation.COLONNES)
def test_colonne_absente(lot, colonne):
    resultat = validation.valider_dataframe(lot.drop(columns=[colonne]))
    assert not resultat["conforme"]
    assert echec(resultat, f"colonne_{colonne}_presente")


@pytest.mark.parametrize(
    "colonne,valeur,regle",
    [
        ("city", None, "city_non_nulle"),
        ("city", "Ville inconnue", "ville_reconnue"),
        ("city", " ", "ville_reconnue"),
        ("timestamp_utc", None, "timestamp_utc_non_nulle"),
        ("timestamp_utc", "2025-01-01T00:00:00", "date_avec_fuseau_et_heure_pleine"),
        ("timestamp_utc", "2025-02-30T00:00:00Z", "date_avec_fuseau_et_heure_pleine"),
        ("timestamp_utc", "2025-01-01T00:30:00Z", "date_avec_fuseau_et_heure_pleine"),
        ("temperature_forecast_c", None, "temperature_forecast_c_non_nulle"),
        ("temperature_forecast_c", "invalide", "temperature_convertible"),
        ("temperature_forecast_c", "inf", "temperature_finie"),
        ("temperature_forecast_c", True, "temperature_convertible"),
        ("temperature_forecast_c", "-70.01", "temperature_entre_moins_70_et_60"),
        ("temperature_forecast_c", "60.01", "temperature_entre_moins_70_et_60"),
        ("demand_mw_synthetic", None, "demand_mw_synthetic_non_nulle"),
        ("demand_mw_synthetic", "invalide", "demande_convertible"),
        ("demand_mw_synthetic", "-inf", "demande_finie"),
        ("demand_mw_synthetic", "0", "demande_strictement_positive"),
        ("demand_mw_synthetic", "-1", "demande_strictement_positive"),
    ],
)
def test_valeurs_incorrectes(lot, colonne, valeur, regle):
    lot.loc[0, colonne] = valeur
    resultat = validation.valider_dataframe(lot)
    assert not resultat["conforme"]
    assert echec(resultat, regle)


def test_bornes_et_decalage_explicite_acceptes(lot):
    lot.loc[0, "temperature_forecast_c"] = "-70"
    lot.loc[1, "temperature_forecast_c"] = "60"
    lot.loc[0, "timestamp_utc"] = "2025-01-01T01:00:00+01:00"
    assert validation.valider_dataframe(lot)["conforme"]


def test_doublon_ville_heure_normalisee(lot):
    doublon = lot.iloc[[0]].copy()
    doublon.loc[doublon.index[0], "timestamp_utc"] = "2025-01-01T01:00:00+01:00"
    resultat = validation.valider_dataframe(pd.concat([lot, doublon], ignore_index=True))
    assert not resultat["conforme"]
    assert echec(resultat, "ville_instant_unique")
    regle = next(r for r in resultat["regles"] if r["nom"] == "ville_instant_unique")
    assert regle["nombre_valeurs_non_conformes"] == 2


def test_lot_vide_et_noms_de_colonnes_doubles(lot):
    resultat = validation.valider_dataframe(lot.iloc[0:0])
    assert not resultat["conforme"]
    assert echec(resultat, "lot_non_vide")
    with pytest.raises(ValueError, match="colonnes répétés"):
        validation.valider_dataframe(pd.concat([lot, lot[["city"]]], axis=1))
    with pytest.raises(TypeError):
        validation.valider_dataframe("pas un tableau")


def test_copie_corrompue_et_source_inchangee(lot):
    avant = lot.copy(deep=True)
    corrompue = validation.creer_copie_corrompue(lot)
    resultat = validation.valider_dataframe(corrompue)
    for regle in ("ville_reconnue", "date_avec_fuseau_et_heure_pleine", "ville_instant_unique",
                  "temperature_entre_moins_70_et_60", "demande_strictement_positive"):
        assert echec(resultat, regle)
    pd.testing.assert_frame_equal(lot, avant)
    with pytest.raises(ValueError):
        validation.creer_copie_corrompue(lot.iloc[0:0])


def test_commande_saine_et_lecture_seule(lot, tmp_path, capsys):
    chemin = tmp_path / "historique.csv"
    lot.to_csv(chemin, index=False)
    avant = chemin.read_bytes()
    assert validation.main(["--csv", str(chemin)]) == 0
    rapport = json.loads(capsys.readouterr().out)
    assert rapport["lot_source"]["conforme"]
    assert not rapport["copie_corrompue_en_memoire"]["conforme"]
    assert rapport["demonstration_reussie"]
    assert chemin.read_bytes() == avant


def test_commande_source_corrompue_arret_immediat(lot, tmp_path, capsys, monkeypatch):
    lot.loc[0, "city"] = "Ville inconnue"
    chemin = tmp_path / "invalide.csv"
    lot.to_csv(chemin, index=False)
    avant = chemin.read_bytes()

    def interdit(_):
        raise AssertionError("La démonstration ne doit pas être exécutée sur une source invalide.")

    monkeypatch.setattr(validation, "creer_copie_corrompue", interdit)
    assert validation.main(["--csv", str(chemin)]) == 1
    rapport = json.loads(capsys.readouterr().out)
    assert not rapport["lot_source"]["conforme"]
    assert rapport["copie_corrompue_en_memoire"] is None
    assert not rapport["demonstration_reussie"]
    assert chemin.read_bytes() == avant


def test_commande_fichier_absent(tmp_path, capsys):
    assert validation.main(["--csv", str(tmp_path / "absent.csv")]) == 2
    assert "Erreur de lecture" in capsys.readouterr().err


@pytest.mark.parametrize("contenu", [
    "city,city\nQuébec,Québec\n",
    "city,timestamp_utc\nQuébec,2025-01-01T00:00:00Z,champ_en_trop\n",
    "city,timestamp_utc\nQuébec\n",
    "",
])
def test_csv_ambigu_rejete(contenu, tmp_path):
    chemin = tmp_path / "ambigu.csv"
    chemin.write_text(contenu, encoding="utf-8")
    with pytest.raises(ValueError):
        validation.lire_csv(chemin)
