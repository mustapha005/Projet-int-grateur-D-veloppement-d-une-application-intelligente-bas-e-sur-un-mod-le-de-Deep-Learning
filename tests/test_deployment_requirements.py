"""Tester la sélection de TensorFlow avant de publier sur Streamlit Cloud."""
from pathlib import Path

from packaging.requirements import Requirement
import pytest


@pytest.mark.parametrize("systeme,architecture,python,paquet,version", [
    ("Linux", "x86_64", "3.12", "tensorflow-cpu", "==2.21.0"),
    ("Linux", "x86_64", "3.13", "tensorflow-cpu", "==2.21.0"),
    ("Linux", "x86_64", "3.14", "tensorflow-cpu", "==2.22.1"),
    ("Windows", "AMD64", "3.12", "tensorflow", "==2.21.0"),
    ("Windows", "AMD64", "3.14", "tensorflow", "==2.22.1"),
    ("Darwin", "arm64", "3.12", "tensorflow", "==2.21.0"),
])
def test_tensorflow_selon_environnement(systeme, architecture, python, paquet, version):
    chemin = Path(__file__).resolve().parents[1] / "requirements.txt"
    dependances = [Requirement(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines()
                   if ligne.strip() and not ligne.startswith("#")]
    environnement = {"platform_system": systeme, "platform_machine": architecture,
                      "python_version": python}
    selection = [r for r in dependances if r.name in ("tensorflow", "tensorflow-cpu")
                 and (r.marker is None or r.marker.evaluate(environnement))]
    assert len(selection) == 1
    assert selection[0].name == paquet
    assert str(selection[0].specifier) == version
