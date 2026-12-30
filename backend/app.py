"""API REST du prototype TileInspect, avec chargement unique du modèle."""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from tensorflow import keras

from backend.preprocessing import CLASSES, MAX_BYTES, ImageInvalide, charger_image
from backend.gradcam import construire_gradcam, prediction_gradcam
from backend.database import init_db, ajouter, historique, enregistrer_retour, export_csv

ROOT=Path(__file__).resolve().parents[1]

class Retour(BaseModel):
    correcte: bool

def create_app(model_dir=None, database=None):
    model_dir=Path(model_dir or os.getenv("TILE_MODEL_DIR", ROOT/"models"))
    database=Path(database or os.getenv("TILE_DB_PATH", ROOT/"results"/"predictions.sqlite3"))

    @asynccontextmanager
    async def lifespan(app):
        init_db(database)
        app.state.model=None
        app.state.info=None
        app.state.grad_model=None
        try:
            app.state.info=json.loads((model_dir/"model_info.json").read_text(encoding="utf-8"))
            app.state.model=keras.models.load_model(model_dir/"best_model.keras",compile=False)
            app.state.grad_model=construire_gradcam(app.state.model)
        except Exception as exc:
            logging.getLogger("uvicorn.error").exception("Échec du chargement du modèle TileInspect")
            app.state.erreur=str(exc)
            app.state.model=None
            app.state.grad_model=None
        yield

    app=FastAPI(title="TileInspect — API de classification industrielle",version="1.0.0",lifespan=lifespan,
                description="Prototype pédagogique du groupe 13C ; analyse d'images de tuiles magnétiques.")
    def verifier_modele():
        if app.state.model is None:
            raise HTTPException(503,"Le modèle n’est pas chargé. Vérifiez les fichiers du dossier models.")

    @app.get("/health")
    def health():
        return {"serveur":"operationnel","modele_charge":app.state.model is not None,
                "etat":"ok" if app.state.model is not None else "degrade"}

    @app.get("/model-info")
    def model_info():
        verifier_modele()
        return app.state.info

    @app.post("/predict")
    async def predict(file: UploadFile | None = File(default=None)):
        verifier_modele()
        if file is None or not file.filename:
            raise HTTPException(400,"Aucun fichier n’a été fourni.")
        start=time.perf_counter()
        raw=await file.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise HTTPException(413,"Le fichier dépasse la taille maximale de 10 Mo.")
        if not raw:
            raise HTTPException(400,"Le fichier est vide.")
        if Path(file.filename).suffix.lower() not in {".jpg",".jpeg",".png",".webp",".bmp"}:
            raise HTTPException(415,"Format non supporté. Choisissez JPEG, PNG, WEBP ou BMP.")
        try:
            image=charger_image(raw,app.state.model.input_shape[1:3])
        except ImageInvalide as exc:
            raise HTTPException(415 if "Format" in str(exc) else 400,str(exc)) from exc
        probs,cam=prediction_gradcam(app.state.grad_model,image)
        indices=np.argsort(probs)[::-1]
        pred=CLASSES[int(indices[0])]
        conf=float(probs[indices[0]])
        temps=round((time.perf_counter()-start)*1000,2)
        identifiant=ajouter(database,Path(file.filename).name,pred,conf,temps)
        label=pred.replace("_"," ")
        return {"id":identifiant,"classe":pred,"confiance":conf,
                "top3":[{"classe":CLASSES[int(i)],"probabilite":float(probs[i])} for i in indices],
                "temps_ms":temps,"message":f"Le modèle classe cette image comme « {label} » avec une confiance de {conf:.0%}. Ce résultat doit être interprété en tenant compte des limites du modèle.",
                "gradcam_base64":cam}

    @app.get("/history")
    def get_history():
        return historique(database)

    @app.get("/history.csv")
    def get_history_csv():
        return Response(export_csv(database),media_type="text/csv",
                        headers={"Content-Disposition":"attachment; filename=historique.csv"})

    @app.post("/feedback/{identifiant}")
    def feedback(identifiant:int,retour:Retour):
        if not enregistrer_retour(database,identifiant,retour.correcte):
            raise HTTPException(404,"Prédiction introuvable.")
        return {"message":"Merci, votre retour a été enregistré."}

    return app

app=create_app()
