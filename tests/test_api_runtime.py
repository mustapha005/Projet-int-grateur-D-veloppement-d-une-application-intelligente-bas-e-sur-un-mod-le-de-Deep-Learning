"""Vérifier le démarrage automatique sans lancer plusieurs serveurs réels."""
from pathlib import Path
from unittest.mock import Mock, MagicMock

import pytest

from interface.api_runtime import ApiIndisponible, ApiRuntime


def runtime(**kwargs):
    return ApiRuntime(Path(__file__).resolve().parents[1], **kwargs)


def test_reutilise_api_existante(monkeypatch):
    api = runtime()
    monkeypatch.setattr(api, "_health", lambda: {"modele_charge": True})
    demarrer = Mock()
    monkeypatch.setattr(api, "_demarrer", demarrer)
    assert api.assurer_disponible() == "http://127.0.0.1:8000"
    demarrer.assert_not_called()


def test_demarrage_automatique_unique(monkeypatch):
    api = runtime()
    etats = iter([None, {"modele_charge": True}, {"modele_charge": True}])
    monkeypatch.setattr(api, "_health", lambda: next(etats))
    demarrer = Mock()
    monkeypatch.setattr(api, "_demarrer", demarrer)
    assert api.assurer_disponible() == api.url
    assert api.assurer_disponible() == api.url
    demarrer.assert_called_once()


def test_ne_lance_pas_api_externe(monkeypatch):
    api = runtime(url_externe="https://example.invalid/api/")
    demarrer = Mock()
    monkeypatch.setattr(api, "_demarrer", demarrer)
    assert api.assurer_disponible() == "https://example.invalid/api"
    demarrer.assert_not_called()


def test_demarrage_desactive(monkeypatch):
    api = runtime(demarrage_auto=False)
    monkeypatch.setattr(api, "_health", lambda: None)
    with pytest.raises(ApiIndisponible, match="FastAPI est arrêté"):
        api.assurer_disponible()


def test_modele_non_charge_pas_de_deuxieme_serveur(monkeypatch):
    api = runtime()
    monkeypatch.setattr(api, "_health", lambda: {"modele_charge": False})
    demarrer = Mock()
    monkeypatch.setattr(api, "_demarrer", demarrer)
    assert api.assurer_disponible() == api.url
    demarrer.assert_not_called()


def test_demarrage_choisit_port_libre(monkeypatch):
    api = runtime()
    socket = MagicMock()
    socket.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 42319)
    monkeypatch.setattr("interface.api_runtime.socket.socket", Mock(return_value=socket))
    lancement = Mock()
    monkeypatch.setattr("interface.api_runtime.subprocess.Popen", lancement)
    api._demarrer()
    assert api.url == "http://127.0.0.1:42319"
    assert "42319" in lancement.call_args.args[0]
    assert lancement.call_args.kwargs["cwd"] == api.racine
