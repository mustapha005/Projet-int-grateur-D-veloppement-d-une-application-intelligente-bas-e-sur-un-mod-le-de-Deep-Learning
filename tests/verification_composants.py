"""Vérifications locales, sans HTTP ni dépendance pytest.
Les tests FastAPI complets restent dans tests/test_api.py.
"""
from pathlib import Path
import sys, json, tempfile, base64, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from tensorflow import keras
from PIL import Image
from backend.preprocessing import charger_image, ImageInvalide, CLASSES
from backend.gradcam import construire_gradcam, prediction_gradcam
from backend.database import init_db, ajouter, historique, enregistrer_retour, export_csv

def main():
    results=[]
    model=keras.models.load_model(ROOT/"models"/"best_model.keras",compile=False)
    grad=construire_gradcam(model)
    outputs=[]
    for i in (1,2):
        file=ROOT/"samples"/f"exemple_{i}.jpg"
        arr=charger_image(file,model.input_shape[1:3])
        assert arr.shape==model.input_shape[1:] and arr.min()>=0 and arr.max()<=1
        start=time.perf_counter()
        probs,cam=prediction_gradcam(grad,arr)
        ms=round((time.perf_counter()-start)*1000,2)
        assert len(probs)==3 and np.isclose(probs.sum(),1)
        assert np.allclose(probs,model(arr[None,...],training=False).numpy()[0],atol=1e-6)
        decoded=base64.b64decode(cam)
        assert decoded.startswith(b"\x89PNG")
        (ROOT/"results"/f"gradcam_exemple_{i}.png").write_bytes(decoded)
        outputs.append({"fichier":file.name,"classe":CLASSES[int(probs.argmax())],
                        "confiance":float(probs.max()),"temps_inference_gradcam_ms":ms,
                        "probabilites":dict(zip(CLASSES,map(float,probs)))})
    results.append("Chargement du modèle, prétraitement, probabilités, Grad-CAM : OK (2 images)")
    for raw in (b"",b"not an image",b"x"*(10*1024*1024+1)):
        try: charger_image(raw)
        except ImageInvalide: pass
        else: raise AssertionError("Image invalide acceptée")
    results.append("Fichier vide, corrompu, >10 Mo : rejetés par le prétraitement")
    with tempfile.TemporaryDirectory(dir=ROOT/"results") as tmp:
        db=Path(tmp)/"test.sqlite3";init_db(db)
        obj=outputs[0]
        ident=ajouter(db,obj["fichier"],obj["classe"],obj["confiance"],obj["temps_inference_gradcam_ms"])
        assert historique(db)[0]["id"]==ident
        assert enregistrer_retour(db,ident,True)
        assert historique(db)[0]["retour"]=="correcte"
        assert "correcte" in export_csv(db)
    results.append("SQLite : insertion, lecture, retour et CSV OK")
    (ROOT/"results"/"verification_composants.json").write_text(json.dumps({"verifications":results,"predictions":outputs},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"verifications":results,"predictions":outputs},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
