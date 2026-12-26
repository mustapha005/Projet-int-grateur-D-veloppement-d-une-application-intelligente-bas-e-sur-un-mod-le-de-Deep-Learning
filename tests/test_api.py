"""Tests d'intégration : vraie inférence, vraie base temporaire."""
import base64
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from backend.app import create_app

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db=tmp_path_factory.mktemp("sqlite")/"test.sqlite3"
    with TestClient(create_app(database=db)) as c:
        yield c

def test_health(client):
    r=client.get("/health")
    assert r.status_code==200 and r.json()["modele_charge"] is True

def test_model_info(client):
    r=client.get("/model-info")
    assert r.status_code==200
    assert len(r.json()["classes"])==3
    assert r.json()["verification_rechargement"] is True

def test_prediction_valide(client):
    path=ROOT/"samples"/"exemple_1.jpg"
    with path.open("rb") as f:
        r=client.post("/predict",files={"file":("exemple.jpg",f,"image/jpeg")})
    assert r.status_code==200,r.text
    obj=r.json()
    assert obj["classe"] in ["normal","defaut_superficiel","defaut_critique"]
    assert 0<=obj["confiance"]<=1 and len(obj["top3"])==3
    assert abs(sum(x["probabilite"] for x in obj["top3"])-1)<1e-5
    assert base64.b64decode(obj["gradcam_base64"]).startswith(b"\x89PNG")
    assert client.post(f"/feedback/{obj['id']}",json={"correcte":True}).status_code==200
    assert client.get("/history").json()[0]["retour"]=="correcte"
    assert "correcte" in client.get("/history.csv").text

@pytest.mark.parametrize("name,content,code",[
    ("vide.jpg",b"",400),("corrompue.jpg",b"not an image",400),
    ("invalide.txt",b"texte",415),("grand.jpg",b"x"*(10*1024*1024+1),413),
])
def test_fichier_invalide(client,name,content,code):
    r=client.post("/predict",files={"file":(name,content,"application/octet-stream")})
    assert r.status_code==code
    assert isinstance(r.json()["detail"],str)

def test_fichier_absent(client):
    assert client.post("/predict").status_code==400

def test_modele_absent(tmp_path):
    with TestClient(create_app(model_dir=tmp_path,database=tmp_path/"test.sqlite3")) as c:
        assert c.get("/health").json()["modele_charge"] is False
        assert c.get("/model-info").status_code==503
        assert c.post("/predict").status_code==503
