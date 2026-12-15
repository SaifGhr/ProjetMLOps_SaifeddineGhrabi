"""Tests de la démonstration, avec rapports réels si Evidently est installé."""
from __future__ import annotations

import hashlib
import importlib.util
import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("numpy")

from src import derive_evidently as derive


def test_selection_fenetres_reelles():
    reference, comparaison = derive.selectionner()
    assert len(reference) == 691  # Des heures manquent, sans remplissage.
    assert len(comparaison) == 672
    assert reference["timestamp_utc"].is_unique
    assert comparaison["timestamp_utc"].is_unique
    assert reference["timestamp_utc"].min() >= pd.Timestamp(derive.DEBUT_REFERENCE)
    assert reference["timestamp_utc"].max() < pd.Timestamp(derive.FIN_REFERENCE)
    assert comparaison["timestamp_utc"].min() >= pd.Timestamp(derive.DEBUT_COMPARAISON)
    assert comparaison["timestamp_utc"].max() < pd.Timestamp(derive.FIN_COMPARAISON)
    assert set(reference.columns) == {"timestamp_utc", derive.TEMPERATURE}


def test_controles_copies_sans_modifier_la_reference():
    reference, _ = derive.selectionner()
    sauvegarde = reference.copy(deep=True)
    negatif, positif = derive.preparer_controles(reference)
    pd.testing.assert_frame_equal(reference, sauvegarde)
    pd.testing.assert_frame_equal(negatif, reference)
    pd.testing.assert_series_equal(positif["timestamp_utc"], reference["timestamp_utc"])
    pd.testing.assert_series_equal(
        positif[derive.TEMPERATURE], reference[derive.TEMPERATURE] + 20.0
    )
    positif.loc[0, derive.TEMPERATURE] = 999.0
    pd.testing.assert_frame_equal(reference, sauvegarde)
    pd.testing.assert_frame_equal(negatif, sauvegarde)


def test_refuse_doublons_et_dates_sans_utc(tmp_path):
    reference, comparaison = derive.selectionner()
    donnees = pd.concat([reference.head(30), comparaison.head(30)], ignore_index=True)
    donnees.insert(0, "city", derive.VILLE)
    source = tmp_path / "source.csv"
    pd.concat([donnees, donnees.iloc[[0]]], ignore_index=True).to_csv(source, index=False)
    with pytest.raises(ValueError, match="double"):
        derive.selectionner(source)
    donnees["timestamp_utc"] = donnees["timestamp_utc"].dt.tz_localize(None)
    donnees.to_csv(source, index=False)
    with pytest.raises(ValueError, match="UTC"):
        derive.selectionner(source)


def test_refuse_valeur_absente_et_fenetre_trop_courte(tmp_path):
    reference, comparaison = derive.selectionner()
    donnees = pd.concat([reference.head(30), comparaison.head(30)], ignore_index=True)
    donnees.insert(0, "city", derive.VILLE)
    source = tmp_path / "source.csv"
    donnees.loc[0, derive.TEMPERATURE] = float("nan")
    donnees.to_csv(source, index=False)
    with pytest.raises(ValueError, match="finie"):
        derive.selectionner(source)
    donnees = donnees.iloc[1:]
    donnees.to_csv(source, index=False)
    with pytest.raises(ValueError, match="Moins de 30"):
        derive.selectionner(source)


@pytest.fixture(scope="module")
def production(tmp_path_factory):
    if importlib.util.find_spec("evidently") is None:
        pytest.skip("Evidently absent de cet environnement")
    destination = tmp_path_factory.mktemp("evidently") / "rapports"
    contexte = derive.generer(dossier=destination)
    return destination, contexte


def test_rapports_reels_et_controles(production):
    dossier, contexte = production
    assert contexte["evidently_version"] == "0.7.23"
    assert contexte["reference"]["nombre_lignes"] == 691
    assert contexte["comparaison_saisonniere"]["nombre_lignes"] == 672
    negatif = contexte["resultats"]["controle_negatif"]
    positif = contexte["resultats"]["controle_positif_simule"]
    assert negatif["p_valeur_ks_bilateral"] == pytest.approx(1.0)
    assert negatif["derive_detectee"] is False
    assert positif["derive_detectee"] is True
    assert positif["p_valeur_ks_bilateral"] < 0.05
    assert "SIMULATION" in positif["description"]
    assert contexte["decalage_simule_c"] == 20.0
    assert "performance" in contexte["limites"]
    assert "autocorrélées" in contexte["limites"]
    assert json.loads((dossier / "contexte.json").read_text(encoding="utf-8")) == contexte
    attendus = {"contexte.json"}
    for resultat in contexte["resultats"].values():
        html = dossier / resultat["rapport_html"]
        fichier_json = dossier / resultat["rapport_json_evidently"]
        attendus.update((html.name, fichier_json.name))
        contenu_html = html.read_text(encoding="utf-8")
        assert "<html" in contenu_html.lower()
        assert resultat["description"] in contenu_html
        assert "autocorrélation" in contenu_html
        donnees_json = json.loads(fichier_json.read_text(encoding="utf-8"))
        assert donnees_json["contexte_cas"]["description"] == resultat["description"]
        assert donnees_json["contexte_cas"]["simulation"] == (resultat is positif)
        assert "performance" in donnees_json["contexte_cas"]["avertissement"]
        metrique = next(
            item for item in donnees_json["metrics"]
            if item["config"].get("column") == derive.TEMPERATURE
        )
        assert float(metrique["value"]) == pytest.approx(resultat["p_valeur_ks_bilateral"])
        assert resultat["derive_detectee"] == (resultat["p_valeur_ks_bilateral"] < 0.05)
    assert {p.name for p in dossier.iterdir()} == attendus


def test_refuse_dossier_existant_sans_rien_modifier(production, tmp_path):
    dossier, _ = production
    empreintes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dossier.iterdir()}
    with pytest.raises(FileExistsError):
        derive.generer(dossier=dossier)
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dossier.iterdir()} == empreintes
    vide = tmp_path / "vide"
    vide.mkdir()
    with pytest.raises(FileExistsError):
        derive.generer(dossier=vide)
    assert not list(vide.iterdir())


def test_erreur_source_avant_creation(tmp_path):
    if importlib.util.find_spec("evidently") is None:
        pytest.skip("Evidently absent de cet environnement")
    destination = tmp_path / "inexistant"
    with pytest.raises(FileNotFoundError):
        derive.generer(source=tmp_path / "source-absente.csv", dossier=destination)
    assert not destination.exists()
