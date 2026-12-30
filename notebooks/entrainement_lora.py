"""Réentraînement de MobileNetV2 : transfer learning, LoRA, puis fine-tuning léger.

Lancement depuis la racine (après notebooks/analyse_donnees.py) :
    python notebooks/entrainement_lora.py essai NOM [--variante ...]   # validation seulement
    python notebooks/entrainement_lora.py final NOM                    # test + livraison

Étapes d'un essai :
  1. tête    : backbone ImageNet entièrement gelé, seule la tête apprend ;
  2. lora    : backbone toujours gelé, adaptateurs LoRA de rang r sur ses convolutions 1x1 ;
  3. finetune: LoRA fusionné, derniers blocs dégelés avec un très petit taux (facultatif).

Les masques de défaut du dataset servent uniquement de supervision auxiliaire sur le
train. Le modèle livré ne prend que l'image en entrée. L'essai ne lit jamais le test.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras
from keras import layers
from backend.preprocessing import CLASSES, charger_image

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CHECKPOINTS = RESULTS / "checkpoints"
N = len(CLASSES)
PAS = 16  # la carte de caractéristiques fusionnée a un pas de 16 pixels

VARIANTES = {
    "tete": dict(lora=0, finetune=0),
    "lora": dict(lora=16, finetune=0),
    "lora_finetune": dict(lora=16, finetune=6),
    "lora_sans_masque": dict(lora=16, finetune=0, poids_masque=0.0),
    "finetune_seul": dict(lora=0, finetune=16),
}
DEFAUT = dict(taille=320, lot=16, ep_tete=4, ep_lora=16, lora=16, finetune=0,
              poids_masque=1.0, seed=42)


# --------------------------------------------------------------------------- données
def charger_split(split, taille, masques=False):
    manifest = pd.read_csv(RESULTS / "manifest_images.csv")
    part = manifest[manifest["split"] == split]
    dim = (taille, taille)
    x = np.stack([np.uint8(np.round(charger_image(ROOT / "data" / f, dim)[..., :1] * 255))
                  for f in part.fichier])
    y = np.array([CLASSES.index(c) for c in part.classe], dtype=np.int32)
    if not masques:
        return x, y
    m = np.zeros((len(part), taille, taille, 1), dtype=np.uint8)
    for i, f in enumerate(part.fichier):
        if y[i] == 0:
            continue
        brut = np.asarray(Image.open((ROOT / "data" / f).with_suffix(".png")).convert("L")) > 127
        # Réduction par maximum : un très petit défaut ne doit pas disparaître.
        ys, xs = np.nonzero(brut)
        m[i, ys * taille // brut.shape[0], xs * taille // brut.shape[1], 0] = 255
    return x, y, m


def augmenter(x, y, m):
    """Même transformation géométrique pour l'image et son masque, puis photométrie."""
    n, s = tf.shape(x)[0], tf.cast(tf.shape(x)[1], tf.float32)
    u = lambda a, b: tf.random.uniform([n], a, b)
    angle = u(-0.10, 0.10)
    sx = tf.sign(u(-1, 1)) / u(0.9, 1.15)
    sy = tf.sign(u(-1, 1)) / u(0.9, 1.15)
    c, d = tf.cos(angle), tf.sin(angle)
    a0, a1, b0, b1 = c * sx, -d * sy, d * sx, c * sy
    centre = (s - 1) / 2
    tx = centre - (a0 + a1) * centre + u(-0.05, 0.05) * s
    ty = centre - (b0 + b1) * centre + u(-0.05, 0.05) * s
    z = tf.zeros([n])
    transfo = tf.stack([a0, a1, tx, b0, b1, ty, z, z], axis=1)
    appliquer = lambda img: tf.raw_ops.ImageProjectiveTransformV3(
        images=img, transforms=transfo, output_shape=tf.shape(x)[1:3], fill_value=0.0,
        interpolation="BILINEAR", fill_mode="REFLECT")
    x = appliquer(tf.cast(x, tf.float32) / 255.0)
    m = appliquer(tf.cast(m, tf.float32) / 255.0)
    r = lambda a, b: tf.reshape(u(a, b), [n, 1, 1, 1])
    x = tf.pow(tf.clip_by_value(x, 1e-4, 1.0), r(0.75, 1.33))
    moyenne = tf.reduce_mean(x, axis=(1, 2, 3), keepdims=True)
    x = (x - moyenne) * r(0.75, 1.3) + moyenne + r(-0.10, 0.10)
    x += tf.random.normal(tf.shape(x), stddev=0.01)
    return tf.clip_by_value(x, 0.0, 1.0), y, m


def flux_train(x, y, m, cfg):
    poids = len(y) / (N * np.bincount(y, minlength=N))
    poids = tf.constant(np.sqrt(poids), tf.float32)  # pondération adoucie

    def cibles(x, y, m):
        carte = tf.nn.max_pool2d(m, PAS, PAS, "VALID")
        carte = tf.cast(carte > 0.3, tf.float32)
        par_type = tf.stack([tf.cast(y == k, tf.float32) for k in (1, 2)], axis=1)
        carte = carte * par_type[:, None, None, :]
        # Un défaut dont le masque est vide ne doit pas être appris comme « rien ».
        valide = tf.cast((y == 0) | (tf.reduce_max(carte, axis=(1, 2, 3)) > 0), tf.float32)
        return (tf.repeat(x, 3, axis=-1),
                {"probabilites": tf.one_hot(y, N), "carte_defaut": carte},
                {"probabilites": tf.gather(poids, y), "carte_defaut": valide})

    return (tf.data.Dataset.from_tensor_slices((x, y, m))
            .shuffle(len(y), seed=cfg["seed"]).batch(cfg["lot"], drop_remainder=True)
            .map(augmenter, num_parallel_calls=2).map(cibles, num_parallel_calls=2).prefetch(2))


# --------------------------------------------------------------------------- modèle
def perte_carte(vrai, logits):
    """BCE pondérée (défauts rares) par cellule de la carte."""
    bce = tf.nn.weighted_cross_entropy_with_logits(vrai, logits, pos_weight=5.0)
    return tf.reduce_mean(bce, axis=(1, 2, 3))


def construire(cfg):
    t = cfg["taille"]
    inp = keras.Input((t, t, 3), name="image")
    x = layers.Rescaling(2.0, offset=-1.0, name="normalisation_mobilenet")(inp)
    base = keras.applications.MobileNetV2(input_shape=(t, t, 3), include_top=False,
                                          weights="imagenet")
    # Deux échelles : détail (pas 16) et contexte (pas 32), fusionnées au pas 16.
    extracteur = keras.Model(base.input, [base.get_layer("block_13_expand_relu").output,
                                          base.output], name="mobilenetv2")
    extracteur.trainable = False
    fin, large = extracteur(x, training=False)
    fin = layers.Conv2D(128, 1, use_bias=False, name="lateral_fin")(fin)
    fin = layers.BatchNormalization(name="bn_fin")(fin)
    large = layers.Conv2D(128, 1, use_bias=False, name="lateral_large")(large)
    large = layers.BatchNormalization(name="bn_large")(large)
    large = layers.UpSampling2D(2, interpolation="bilinear", name="agrandir")(large)
    f = layers.Activation("relu", name="fusion_relu")(layers.Add(name="fusion")([fin, large]))
    f = layers.SeparableConv2D(128, 3, padding="same", use_bias=False, name="conv_fusion")(f)
    f = layers.BatchNormalization(name="bn_fusion")(f)
    f = layers.Activation("relu", name="gradcam_features")(f)
    carte = layers.Conv2D(2, 1, name="carte_defaut",
                          bias_initializer=keras.initializers.Constant(-3.0))(f)
    # Le maximum conserve la réponse d'un défaut minuscule que la moyenne diluerait.
    v = layers.Concatenate(name="resume")([
        layers.GlobalAveragePooling2D(name="moyenne")(f), layers.GlobalMaxPooling2D(name="maximum")(f),
        layers.GlobalMaxPooling2D(name="maximum_carte")(carte)])
    v = layers.Dropout(0.4, name="dropout")(v)
    out = layers.Dense(N, activation="softmax", name="probabilites")(v)
    return keras.Model(inp, {"probabilites": out, "carte_defaut": carte}), extracteur


def activer_lora(extracteur, rang, premier="block_6_expand"):
    """W + A·B : W (ImageNet) reste gelé, seuls A et B de rang r sont appris.

    Les blocs 0 à 5 (contours et textures génériques) restent intacts, ce qui évite
    aussi une rétropropagation coûteuse aux grandes résolutions.
    """
    extracteur.trainable = True
    n, actif = 0, False
    for couche in extracteur.layers:
        actif = actif or couche.name == premier
        couche.trainable = False
        if actif and type(couche) is layers.Conv2D and couche.kernel_size == (1, 1):
            couche.trainable = True
            couche.enable_lora(rang, lora_alpha=rang)
            n += 1
    return n


def modele_inference(model):
    return keras.Model(model.input, model.get_layer("probabilites").output, name="MobileNetV2_LoRA")


def degeler_derniers_blocs(extracteur, premier="block_11_expand"):
    extracteur.trainable = True
    actif = False
    for couche in extracteur.layers:
        actif = actif or couche.name == premier
        couche.trainable = actif and not isinstance(couche, layers.BatchNormalization)


def entrainer_etape(model, flux, val, cfg, etape, epoques, lr, historique):
    if epoques == 0:
        return
    pas = epoques * len(flux)
    chauffe = min(len(flux), pas // 5)
    taux = keras.optimizers.schedules.CosineDecay(lr * 0.05, pas - chauffe, alpha=0.02,
                                                  warmup_target=lr, warmup_steps=chauffe)
    model.compile(
        optimizer=keras.optimizers.AdamW(taux, weight_decay=1e-4, clipnorm=1.0,
                                         use_ema=True, ema_momentum=0.98),
        loss={"probabilites": keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
              "carte_defaut": perte_carte},
        loss_weights={"probabilites": 1.0, "carte_defaut": cfg["poids_masque"]})
    n = sum(int(np.prod(v.shape)) for v in model.trainable_variables)
    print(f"\n=== {etape} : {epoques} époques, {n:,} paramètres entraînables ===", flush=True)

    class Suivi(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.t = time.time()

        def on_epoch_end(self, epoch, logs=None):
            ligne = {"etape": etape, "epoch": epoch + 1, "loss": logs["loss"],
                     "duree_s": round(time.time() - self.t, 1), "parametres": n}
            if epoch % 4 == 3 or epoch + 1 == epoques:
                r = mesurer(predire(self.model, val[0]), val[1])
                ligne.update(val_accuracy=r["accuracy"], val_macro_f1=r["macro_f1"],
                             val_rappel_critique=r["rappel_defaut_critique"])
            historique.append(ligne)
            print(ligne, flush=True)

    # Les poids moyennés (EMA) sont évalués puis conservés : pas de choix d'époque.
    model.fit(flux, epochs=epoques, verbose=0,
              callbacks=[keras.callbacks.SwapEMAWeights(swap_on_epoch=True), Suivi()])


# --------------------------------------------------------------------------- mesure
def predire(model, x):
    sortie = []
    for i in range(0, len(x), 32):
        lot = tf.repeat(tf.cast(x[i:i + 32], tf.float32) / 255.0, 3, axis=-1)
        p = model(lot, training=False)
        sortie.append((p["probabilites"] if isinstance(p, dict) else p).numpy())
    return np.concatenate(sortie)


def mesurer(probs, y):
    p = probs.argmax(axis=1)
    r = classification_report(y, p, labels=range(N), target_names=CLASSES,
                              output_dict=True, zero_division=0)
    return {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(r["macro avg"]["f1-score"]),
            "rappel_defaut_critique": float(r["defaut_critique"]["recall"]),
            "par_classe": {c: {k: float(r[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                           for c in CLASSES},
            "matrice_confusion": confusion_matrix(y, p, labels=range(N)).tolist()}


def essai(nom, cfg):
    keras.utils.set_random_seed(cfg["seed"])
    x, y, m = charger_split("train", cfg["taille"], masques=True)
    val = charger_split("validation", cfg["taille"])
    flux = flux_train(x, y, m, cfg)
    model, extracteur = construire(cfg)
    historique = []
    entrainer_etape(model, flux, val, cfg, "tete", cfg["ep_tete"], 2e-3, historique)
    if cfg["lora"]:
        n = activer_lora(extracteur, cfg["lora"])
        print(f"LoRA rang {cfg['lora']} sur {n} convolutions 1x1", flush=True)
        entrainer_etape(model, flux, val, cfg, "lora", cfg["ep_lora"], 1e-3, historique)
    if cfg["finetune"]:
        if cfg["lora"]:
            # Keras fusionne A·B dans W à la sauvegarde : on recharge un modèle ordinaire.
            chemin = CHECKPOINTS / f"{nom}_fusion.weights.h5"
            model.save_weights(chemin)
            model, extracteur = construire(cfg)
            model.load_weights(chemin)
        degeler_derniers_blocs(extracteur)
        entrainer_etape(model, flux, val, cfg, "finetune", cfg["finetune"],
                        1e-4 if cfg["lora"] else 3e-4, historique)
    probs = predire(model, val[0])
    resultat = {"nom": nom, "config": cfg, "validation": mesurer(probs, val[1])}
    np.save(CHECKPOINTS / f"{nom}_val.npy", probs)
    pd.DataFrame(historique).to_csv(CHECKPOINTS / f"{nom}_historique.csv", index=False)
    modele_inference(model).save(CHECKPOINTS / f"{nom}.keras")
    (CHECKPOINTS / f"{nom}.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VALIDATION", nom, json.dumps({k: resultat["validation"][k] for k in
          ("accuracy", "macro_f1", "rappel_defaut_critique", "matrice_confusion")}), flush=True)


def livrer(nom):
    """Évalue une seule fois l'essai retenu sur le test, puis remplace le modèle livré."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Le choix doit déjà être fait sur la validation, entre tous les essais enregistrés.
    essais = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(CHECKPOINTS.glob("*.json"))]
    essais.sort(key=lambda e: -e["validation"]["macro_f1"])
    if essais[0]["nom"] != nom:
        raise SystemExit(f"Le meilleur essai en validation est {essais[0]['nom']}, pas {nom}.")
    retenu = essais[0]
    cfg = retenu["config"]
    model = keras.models.load_model(CHECKPOINTS / f"{nom}.keras", compile=False)
    val = charger_split("validation", cfg["taille"])
    ecart = float(np.abs(predire(model, val[0]) - np.load(CHECKPOINTS / f"{nom}_val.npy")).max())
    if ecart > 1e-4:
        raise SystemExit(f"Le modèle rechargé diffère du modèle entraîné (écart {ecart}).")
    test = mesurer(predire(model, (t := charger_split("test", cfg["taille"]))[0]), t[1])

    architecture = "MobileNetV2 + LoRA"
    ablation = [{"essai": e["nom"], "seed": e["config"]["seed"], **{k: e["validation"][k] for k in
                ("accuracy", "macro_f1", "rappel_defaut_critique")}} for e in essais]
    pd.DataFrame(ablation).to_csv(RESULTS / "essais_validation.csv", index=False)
    comparaison = pd.read_csv(RESULTS / "comparison.csv")
    comparaison = comparaison[comparaison.modele != architecture].assign(selectionne=False)
    v = retenu["validation"]
    comparaison.loc[len(comparaison)] = {
        "modele": architecture, "variante": f"tête + LoRA rang {cfg['lora']}", "selectionne": True,
        "val_accuracy": v["accuracy"], "val_macro_f1": v["macro_f1"], "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"], "test_rappel_defaut_critique": test["rappel_defaut_critique"]}
    comparaison.to_csv(RESULTS / "comparison.csv", index=False)
    lignes = json.loads(comparaison.to_json(orient="records", double_precision=15))
    metriques = json.loads((RESULTS / "metriques.json").read_text(encoding="utf-8"))
    metriques[architecture] = {"validation": v, "test": test, "variante": f"LoRA rang {cfg['lora']}"}
    (RESULTS / "metriques.json").write_text(json.dumps(metriques, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.read_csv(CHECKPOINTS / f"{nom}_historique.csv").to_csv(RESULTS / "historique_lora.csv", index=False)

    model.save(MODELS / "best_model.keras")
    recharge = keras.models.load_model(MODELS / "best_model.keras", compile=False)
    ecart = float(np.abs(predire(recharge, val[0][:8]) - predire(model, val[0][:8])).max())
    ancien = json.loads((MODELS / "model_info.json").read_text(encoding="utf-8"))
    c = cfg["taille"]
    info = {"framework": "TensorFlow / Keras", "tensorflow_version": tf.__version__,
            "architecture": architecture,
            "variante": f"backbone ImageNet gelé, tête à deux échelles, LoRA rang {cfg['lora']} (fusionné)",
            "classes": CLASSES, "taille_entree": [c, c, 3],
            "normalisation": f"RGB, orientation EXIF, bilinéaire {c}x{c}, division par 255 ; "
                             "MobileNetV2 convertit ensuite vers [-1,1] dans le modèle.",
            "selection": "macro-F1 sur la validation uniquement", "seed": cfg["seed"], "config": cfg,
            "metriques": test, "comparaison": lignes, "essais_validation": ablation,
            "verification_rechargement": ecart < 1e-6, "ecart_max_rechargement": ecart,
            "limites": ancien["limites"]}
    (MODELS / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    cm = np.array(test["matrice_confusion"])
    noms = ["Normal", "Superficiel", "Critique"]
    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(N), yticks=range(N), xticklabels=noms, yticklabels=noms, xlabel="Classe prédite",
           ylabel="Classe réelle", title=f"Matrice de confusion — {architecture} (test)")
    for i in range(N):
        for j in range(N):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "#102b4e")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, r in enumerate(lignes):
        vals = [r["test_accuracy"], r["test_macro_f1"], r["test_rappel_defaut_critique"]]
        pos = np.arange(3) + (i - 1) * .27
        ax.bar(pos, vals, width=.25, label=r["modele"], color=["#b8c4ce", "#6f93ad", "#12456b"][i % 3])
        for a, b in zip(pos, vals):
            ax.text(a, b + .015, f"{b:.1%}", ha="center", fontsize=9)
    ax.set(xticks=range(3), xticklabels=["Accuracy", "Macro-F1", "Rappel critique"], ylim=(0, 1.12),
           ylabel="Score", title="Évaluation finale — même jeu de test")
    ax.legend(loc="upper left", ncols=3, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparaison_modeles.png", dpi=170)
    plt.close(fig)
    print("TEST", json.dumps(test, ensure_ascii=False, indent=2), flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("action", choices=["essai", "final"])
    a.add_argument("nom")
    a.add_argument("--variante", choices=list(VARIANTES), default="lora")
    for k, v in DEFAUT.items():
        a.add_argument(f"--{k}", type=type(v), default=None)
    args = a.parse_args()
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    if args.action == "final":
        livrer(args.nom)
        return
    cfg = {**DEFAUT, **VARIANTES[args.variante], "variante": args.variante}
    cfg.update({k: getattr(args, k) for k in DEFAUT if getattr(args, k) is not None})
    essai(args.nom, cfg)


if __name__ == "__main__":
    main()
