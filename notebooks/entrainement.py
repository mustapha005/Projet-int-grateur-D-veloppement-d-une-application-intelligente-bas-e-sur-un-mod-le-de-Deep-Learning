"""Formation et évaluation reproductibles du projet 13C, depuis le manifeste.
Lancement depuis la racine : python notebooks/entrainement.py
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import sys
import json
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from backend.preprocessing import charger_image, CLASSES, INPUT_SIZE

SEED = 42
BATCH = 24
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CHECKPOINTS = RESULTS / "checkpoints"
N_CLASSES = len(CLASSES)
keras.utils.set_random_seed(SEED)
try:
    tf.config.threading.set_intra_op_parallelism_threads(5)
    tf.config.threading.set_inter_op_parallelism_threads(2)
except RuntimeError:
    pass

def charger_donnees():
    """Le manifeste garantit exactement le même split pour les deux modèles."""
    manifest = pd.read_csv(RESULTS / "manifest_images.csv")
    data = {}
    for split in ("train", "validation", "test"):
        part = manifest[manifest["split"] == split]
        x = np.stack([charger_image(ROOT / "data" / p) for p in part.fichier])
        y = np.array([CLASSES.index(c) for c in part.classe], dtype=np.int32)
        data[split] = (x, keras.utils.to_categorical(y, N_CLASSES), y)
    counts = np.bincount(data["train"][2], minlength=N_CLASSES)
    weights = {i: float(len(data["train"][2]) / (N_CLASSES * c)) for i,c in enumerate(counts)}
    print("Effectifs:", {s:len(v[0]) for s,v in data.items()}, "Poids:", weights, flush=True)
    return data, weights

def compiler(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"),
                 keras.metrics.F1Score(average="macro", name="macro_f1")],
    )

def cnn_reference():
    """Trois blocs convolutifs, puis trois probabilités."""
    inp = keras.Input((*INPUT_SIZE, 3), name="image")
    x = inp
    for filters in (24, 48, 64):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Activation("linear", name="gradcam_features")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    out = layers.Dense(N_CLASSES, activation="softmax", name="probabilites")(x)
    model = keras.Model(inp, out, name="CNN_reference")
    compiler(model, 1e-3)
    return model

def mobilenet_ameliore():
    """Poids ImageNet + augmentation + régularisation, puis fine-tuning."""
    inp = keras.Input((*INPUT_SIZE, 3), name="image")
    x = keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.035, seed=SEED),
        layers.RandomContrast(0.12, seed=SEED),
    ], name="augmentation")(inp)
    # L'entrée commune est [0,1]. MobileNetV2 attend [-1,1].
    x = layers.Rescaling(2.0, offset=-1.0, name="normalisation_mobilenet")(x)
    base = keras.applications.MobileNetV2(input_shape=(*INPUT_SIZE,3),
                                          include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)
    x = layers.Activation("linear", name="gradcam_features")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    out = layers.Dense(N_CLASSES, activation="softmax", name="probabilites")(x)
    model = keras.Model(inp, out, name="MobileNetV2_ameliore")
    compiler(model, 5e-4)
    return model, base

def callbacks(path, patience=3):
    return [
        keras.callbacks.ModelCheckpoint(str(path), monitor="val_macro_f1", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.TerminateOnNaN(),
    ]

def fit(model, data, weights, path, epochs, stage):
    print(f"\n=== {stage} — {epochs} epochs max ===", flush=True)
    x,y,_=data["train"]
    xv,yv,_=data["validation"]
    hist=model.fit(x,y,batch_size=BATCH,epochs=epochs,shuffle=True,
                   validation_data=(xv,yv),class_weight=weights,
                   callbacks=callbacks(path),verbose=2)
    pd.DataFrame(hist.history).assign(etape=stage,epoch=lambda df:df.index+1).to_csv(
        RESULTS/f"historique_{stage}.csv",index=False)
    return keras.models.load_model(path, compile=False)

def mesurer(model, part):
    probs = model.predict(part[0], batch_size=BATCH, verbose=0)
    y, p = part[2], probs.argmax(axis=1)
    report = classification_report(y,p,labels=range(N_CLASSES),target_names=CLASSES,
                                   output_dict=True,zero_division=0)
    return {"accuracy":float(accuracy_score(y,p)), "macro_f1":float(report["macro avg"]["f1-score"]),
            "rappel_defaut_critique":float(report["defaut_critique"]["recall"]),
            "par_classe":{c:{k:float(report[c][k]) for k in ("precision","recall","f1-score","support")} for c in CLASSES},
            "matrice_confusion":confusion_matrix(y,p,labels=range(N_CLASSES)).tolist()}

def entrainer(data,weights):
    CHECKPOINTS.mkdir(parents=True,exist_ok=True)
    # Modèle de référence.
    reference=fit(cnn_reference(),data,weights,CHECKPOINTS/"cnn.keras",12,"cnn")
    val_ref=mesurer(reference,data["validation"])
    print("Validation CNN:",val_ref["macro_f1"],flush=True)
    # Tête de classification, puis dégel des dernières couches convolutionnelles.
    improved,base=mobilenet_ameliore()
    head=fit(improved,data,weights,CHECKPOINTS/"mobilenet_head.keras",8,"mobilenet_head")
    val_head=mesurer(head,data["validation"])
    fine=keras.models.load_model(CHECKPOINTS/"mobilenet_head.keras",compile=False)
    base=next(l for l in fine.layers if isinstance(l,keras.Model) and "mobilenet" in l.name.lower())
    base.trainable=True
    for layer in base.layers:
        layer.trainable=False
    for layer in base.layers[-20:]:
        if not isinstance(layer,layers.BatchNormalization):
            layer.trainable=True
    compiler(fine,1e-5)
    tuned=fit(fine,data,weights,CHECKPOINTS/"mobilenet_fine.keras",6,"mobilenet_fine")
    val_tuned=mesurer(tuned,data["validation"])
    print("Validation MobileNet tête:",val_head["macro_f1"],"fine:",val_tuned["macro_f1"],flush=True)
    if val_tuned["macro_f1"] >= val_head["macro_f1"]:
        mobile,mobile_val,mobile_stage,mobile_path=tuned,val_tuned,"fine-tuning",CHECKPOINTS/"mobilenet_fine.keras"
    else:
        mobile,mobile_val,mobile_stage,mobile_path=head,val_head,"tête gelée",CHECKPOINTS/"mobilenet_head.keras"
    models={"CNN":(reference,val_ref,CHECKPOINTS/"cnn.keras","depuis zéro"),
            "MobileNetV2":(mobile,mobile_val,mobile_path,mobile_stage)}
    return models

def evaluer_et_sauvegarder(models,data):
    # Le choix est figé AVANT la première inférence de test.
    winner=max(models,key=lambda k:models[k][1]["macro_f1"])
    print("Meilleur sur validation:",winner,flush=True)
    detail={}
    records=[]
    for name,(model,val,path,stage) in models.items():
        test=mesurer(model,data["test"])
        detail[name]={"validation":val,"test":test,"variante":stage}
        records.append({"modele":name,"variante":stage,"selectionne":name==winner,
                        "val_accuracy":val["accuracy"],"val_macro_f1":val["macro_f1"],
                        "test_accuracy":test["accuracy"],"test_macro_f1":test["macro_f1"],
                        "test_rappel_defaut_critique":test["rappel_defaut_critique"]})
    pd.DataFrame(records).to_csv(RESULTS/"comparison.csv",index=False)
    (RESULTS/"metriques.json").write_text(json.dumps(detail,ensure_ascii=False,indent=2),encoding="utf-8")
    chosen=models[winner][0]
    MODELS.mkdir(exist_ok=True)
    chosen.save(MODELS/"best_model.keras")
    reloaded=keras.models.load_model(MODELS/"best_model.keras",compile=False)
    before=chosen.predict(data["test"][0][:8],verbose=0)
    after=reloaded.predict(data["test"][0][:8],verbose=0)
    identical=bool(np.allclose(before,after,rtol=1e-6,atol=1e-7))
    assert identical,"Prédictions non identiques après recharge"
    info={"framework":"TensorFlow / Keras","tensorflow_version":tf.__version__,"architecture":winner,
          "variante":models[winner][3],"classes":CLASSES,"taille_entree":[*INPUT_SIZE,3],
          "normalisation":"RGB, orientation EXIF, bilinéaire 160x160, division par 255 ; MobileNetV2 convertit ensuite vers [-1,1] dans le modèle.",
          "selection":"macro-F1 sur la validation uniquement","seed":SEED,
          "metriques":detail[winner]["test"],"comparaison":records,
          "verification_rechargement":identical,"ecart_max_rechargement":float(np.max(np.abs(before-after))),
          "limites":["Prototype pédagogique sur les pièces Magnetic Tile uniquement.",
                     "Regroupement de gravité hypothétique et non normatif.",
                     "Groupes d'acquisition estimés ; identité physique non documentée.",
                     "Confiance softmax non calibrée, ne remplace pas le contrôle qualité.",
                     "Déséquilibre et petit nombre de groupes, particulièrement pour les défauts." ]}
    (MODELS/"model_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    cm=np.array(detail[winner]["test"]["matrice_confusion"])
    fig,ax=plt.subplots(figsize=(7.0,5.8))
    im=ax.imshow(cm,cmap="Blues")
    short=["Normal","Superficiel","Critique"]
    ax.set(xticks=range(3),yticks=range(3),xticklabels=short,yticklabels=short,
           xlabel="Classe prédite",ylabel="Classe réelle",title=f"Matrice de confusion — {winner} (test)")
    for i in range(3):
        for j in range(3):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "#102b4e",fontsize=14,fontweight="bold")
    fig.colorbar(im,ax=ax,shrink=.8);fig.tight_layout()
    fig.savefig(RESULTS/"confusion_matrix.png",dpi=170);plt.close(fig)
    # Comparaison des métriques du test, après sélection.
    fig,ax=plt.subplots(figsize=(8,4.5))
    labels=["Accuracy","Macro-F1","Rappel critique"]
    pos=np.arange(3)
    for i,r in enumerate(records):
        vals=[r["test_accuracy"],r["test_macro_f1"],r["test_rappel_defaut_critique"]]
        ax.bar(pos+(i-.5)*.34,vals,width=.34,label=r["modele"])
        for j,v in enumerate(vals):ax.text(pos[j]+(i-.5)*.34,v+.015,f"{v:.1%}",ha="center",fontsize=9)
    ax.set(xticks=pos,xticklabels=labels,ylim=(0,1.12),ylabel="Score",title="Évaluation finale — jeu de test")
    ax.legend();fig.tight_layout();fig.savefig(RESULTS/"comparaison_modeles.png",dpi=170);plt.close(fig)
    manifest=pd.read_csv(RESULTS/"manifest_images.csv")
    for idx,cls in enumerate(["normal","defaut_critique"],1):
        row=manifest[(manifest.split=="test")&(manifest.classe==cls)].iloc[0]
        shutil.copy2(ROOT/"data"/row.fichier,ROOT/"samples"/f"exemple_{idx}.jpg")
    print(json.dumps({"meilleur":winner,"comparaison":records,"rechargement":identical},ensure_ascii=False,indent=2),flush=True)
    return info

def main():
    data,weights=charger_donnees()
    models=entrainer(data,weights)
    evaluer_et_sauvegarder(models,data)

if __name__=="__main__":
    main()
