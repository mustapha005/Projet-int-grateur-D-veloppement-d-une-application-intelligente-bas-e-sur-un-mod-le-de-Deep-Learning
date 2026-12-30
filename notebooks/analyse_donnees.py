"""Audit reproductible du dataset Magnetic Tile (étape 1, sans entraînement).

Usage : python notebooks/analyse_donnees.py CHEMIN/archive.zip
Le dataset reste dans data/ (exclu de Git). Les groupes sont des estimations
prudentes, car les identifiants physiques des pièces ne sont pas fournis.
"""
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["normal", "defaut_superficiel", "defaut_critique"]
MAP = {
    "Free": "normal", "Uneven": "defaut_superficiel", "Fray": "defaut_superficiel",
    "Crack": "defaut_critique", "Break": "defaut_critique", "Blowhole": "defaut_critique",
}
SEED = 42

def hash_bits(bits):
    return int("".join(str(int(x)) for x in bits.ravel()), 2)

def signatures(im):
    # Deux empreintes perceptuelles, complétées par une comparaison de l'image.
    gris = im.convert("L")
    ph = dctn(np.asarray(gris.resize((32, 32)), dtype=np.float32), norm="ortho")[:8, :8]
    phash = hash_bits(ph > np.median(ph.ravel()[1:]))
    dh = np.asarray(gris.resize((9, 8)), dtype=np.int16)
    dhash = hash_bits(dh[:, 1:] > dh[:, :-1])
    vignette = np.asarray(gris.resize((64, 64)), dtype=np.float32)
    centered = vignette.ravel() - vignette.mean()
    normalized = centered / max(float(np.linalg.norm(centered)), 1e-6)
    return phash, dhash, vignette, normalized

def analyser(archive):
    rows, images, invalides = [], [], []
    zip_hash = hashlib.sha256()
    with open(archive, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            zip_hash.update(block)
    with ZipFile(archive) as z:
        members = [x for x in z.infolist() if not x.is_dir()]
        paths = [PurePosixPath(x.filename) for x in members]
        assert len(set(paths)) == len(paths), "Chemins identiques dans le ZIP."
        masks = {str(p.with_suffix("")) for p in paths if p.suffix.lower() == ".png"}
        for entry, p in zip(members, paths):
            if p.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            if p.is_absolute() or ".." in p.parts or len(p.parts) != 3:
                raise ValueError(f"Chemin inattendu : {p}")
            if p.parts[1] != "Imgs" or not p.parts[0].startswith("MT_"):
                raise ValueError(f"Chemin inattendu : {p}")
            origine = p.parts[0][3:]
            match = re.fullmatch(r"exp(\d+)_num_(\d+)", p.stem)
            if not match or origine not in MAP:
                raise ValueError(f"Nom ou classe inattendue : {p}")
            try:
                raw = z.read(entry)
                with Image.open(io.BytesIO(raw)) as original:
                    original.load()
                    im = original.convert("RGB")
                w, h = im.size
                ph, dh, thumb, norm = signatures(im)
            except Exception as error:
                invalides.append({"fichier": str(p), "erreur": str(error)})
                continue
            destination = ROOT / "data" / Path(*p.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            # Le masque sert uniquement de supervision auxiliaire (entrainement_lora.py).
            masque = p.with_suffix(".png")
            if str(p.with_suffix("")) in masks:
                destination.with_suffix(".png").write_bytes(z.read(str(masque)))
            rows.append({
                "fichier": str(p), "classe_origine": origine, "classe": MAP[origine],
                "exp": int(match[1]), "num": int(match[2]), "largeur": w, "hauteur": h,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "sha256_pixels": hashlib.sha256(f"{w}x{h}:".encode() + im.tobytes()).hexdigest(),
                "masque_present": str(p.with_suffix("")) in masks,
                "phash": ph, "dhash": dh,
            })
            images.append((thumb, norm))
        png_count = sum(p.suffix.lower() == ".png" for p in paths)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["num"])
    # Les séries exp1...exp6 ont des numéros voisins et une acquisition visiblement
    # similaire. En cas d'ambiguïté, on regroupe plus large plutôt que de risquer
    # une fuite de données : écart <= 300 OU poursuite d'une série d'expériences.
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
    for i, j in zip(order, order[1:]):
        a, b = rows[i], rows[j]
        if b["num"] - a["num"] <= 300 or a["exp"] < b["exp"]:
            union(i, j)
    initial_groups = len({find(i) for i in range(len(rows))})
    def groupes_repetes(key):
        lookup = defaultdict(list)
        for i, row in enumerate(rows):
            lookup[row[key]].append(i)
        repeated = [g for g in lookup.values() if len(g) > 1]
        for group in repeated:
            for i in group[1:]:
                union(group[0], i)
        return repeated
    name_duplicates = groupes_repetes("num")
    byte_duplicates = groupes_repetes("sha256")
    pixel_duplicates = groupes_repetes("sha256_pixels")
    # Doublons visuels très proches dans des groupes distincts : on fusionne.
    # Ce seuil volontairement strict ne prouve PAS une identité de pièce physique.
    norms = np.stack([v[1] for v in images])
    correlations = norms @ norms.T
    pairs = []
    for i in range(len(rows)):
        for j in np.flatnonzero(correlations[i, i+1:] >= 0.985) + i + 1:
            a, b = rows[i], rows[j]
            if find(i) == find(int(j)):
                continue
            if (a["phash"] ^ b["phash"]).bit_count() > 8 or (a["dhash"] ^ b["dhash"]).bit_count() > 8:
                continue
            if abs(np.log((a["largeur"]/a["hauteur"]) / (b["largeur"]/b["hauteur"]))) > 0.18:
                continue
            pairs.append({"image_a": a["fichier"], "image_b": b["fichier"],
                          "correlation": round(float(correlations[i, j]), 5)})
            union(i, int(j))
    groups = defaultdict(list)
    for i in order:
        groups[find(i)].append(i)
    group_list = list(groups.values())
    for g, indexes in enumerate(group_list):
        for i in indexes:
            rows[i]["groupe"] = f"G{g+1:04d}"
    # Découpage stratifié approximatif par groupes entiers. Essais déterministes.
    # On minimise l'écart aux proportions cibles de chacune des trois classes.
    sizes = np.array([len(g) for g in group_list])
    vecs = np.array([[sum(rows[i]["classe"] == c for i in g) for c in CLASSES]
                     for g in group_list])
    target = np.array([0.70, 0.15, 0.15])[:, None] * vecs.sum(axis=0)
    rng = np.random.default_rng(SEED)
    best_score, best_split = float("inf"), None
    for _ in range(10000):
        permutation = rng.permutation(len(group_list))
        totals = np.cumsum(sizes[permutation])
        a = int(np.argmin(abs(totals - 0.70 * len(rows))) + 1)
        b = int(np.argmin(abs(totals - 0.85 * len(rows))) + 1)
        split = (permutation[:a], permutation[a:b], permutation[b:])
        observed = np.stack([vecs[s].sum(axis=0) for s in split])
        score = float(np.sum(((observed-target) / np.maximum(target, 1))**2))
        if score < best_score:
            best_score, best_split = score, split
    # Ajustements par échange déterministe de groupes pour améliorer la stratification.
    assign = np.empty(len(group_list), dtype=int)
    for s, indexes in enumerate(best_split):
        assign[indexes] = s
    observed = np.stack([vecs[assign==s].sum(axis=0) for s in range(3)])
    def score(x):
        return float(np.sum(((x-target)/np.maximum(target,1))**2))
    best_score = score(observed)
    for _ in range(30000):
        i, j = rng.integers(len(group_list), size=2)
        a, b = assign[i], assign[j]
        if a == b:
            continue
        candidate = observed.copy()
        candidate[a] += vecs[j] - vecs[i]
        candidate[b] += vecs[i] - vecs[j]
        value = score(candidate)
        if value < best_score:
            assign[i], assign[j] = b, a
            observed, best_score = candidate, value
    names = ["train", "validation", "test"]
    split_stats = {}
    for split_id, split in enumerate(names):
        for g in np.flatnonzero(assign == split_id):
            for i in group_list[g]:
                rows[i]["split"] = split
        split_stats[split] = {"total": int(observed[split_id].sum()),
                              "classes": dict(zip(CLASSES, map(int, observed[split_id]))),
                              "groupes": int(sum(assign == split_id))}
    # Vérification explicite : aucune empreinte exacte/groupe dans deux splits.
    for key in ["groupe", "sha256", "sha256_pixels", "num"]:
        lookup = defaultdict(set)
        for row in rows:
            lookup[row[key]].add(row["split"])
        assert max(map(len, lookup.values())) == 1, f"Fuite détectée : {key}"
    output = ROOT/"results"
    output.mkdir(exist_ok=True)
    counts = Counter(r["classe_origine"] for r in rows)
    grouped = Counter(r["classe"] for r in rows)
    train = split_stats["train"]["classes"]
    ntrain = split_stats["train"]["total"]
    summary = {
        "source_archive": archive.name, "sha256_archive": zip_hash.hexdigest(),
        "images_jpg_valides": len(rows), "masques_png_exclus": png_count,
        "images_invalides": invalides, "images_sans_masque": sum(not r["masque_present"] for r in rows),
        "effectifs_origine": dict(counts), "effectifs_projet": dict(grouped),
        "experiences": dict(Counter(f"exp{r['exp']}" for r in rows)),
        "dimensions": {"largeur_min": min(r["largeur"] for r in rows),
                       "largeur_max": max(r["largeur"] for r in rows),
                       "hauteur_min": min(r["hauteur"] for r in rows),
                       "hauteur_max": max(r["hauteur"] for r in rows)},
        "groupes_noms_repetes": len(name_duplicates),
        "groupes_octets_identiques": len(byte_duplicates),
        "groupes_pixels_identiques": len(pixel_duplicates),
        "groupes_temporels": initial_groups, "fusions_visuelles_intergroupes": len(pairs),
        "groupes_finaux": len(group_list), "taille_max_groupe": max(map(len,group_list)),
        "groupes_classes_mixtes": sum(len({rows[i]["classe"] for i in g})>1 for g in group_list),
        "split_provisoire": split_stats, "seed": SEED,
        "class_weights_train": {c: round(ntrain/(len(CLASSES)*train[c]), 6) for c in CLASSES},
        "limite": "Groupes de pièces estimés par proximité numérique des séries et similarité visuelle ; identité physique non documentée."
    }
    (output/"analyse_donnees.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["fichier", "classe_origine", "classe", "exp", "num", "largeur", "hauteur",
              "sha256", "sha256_pixels", "groupe", "split"]
    with open(output/"manifest_images.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output/"paires_visuelles.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2),encoding="utf-8")
    # Quelques vrais exemples du dataset, sans masque.
    ordre = ["Free", "Uneven", "Fray", "Crack", "Break", "Blowhole"]
    fig, ax = plt.subplots(2, 6, figsize=(15, 6), facecolor="white")
    for col, cls in enumerate(ordre):
        choices = [r for r in rows if r["classe_origine"]==cls]
        for k, r in enumerate(rng.choice(choices, size=2, replace=False)):
            ax[k,col].imshow(Image.open(ROOT/"data"/r["fichier"]).convert("L"), cmap="gray")
            ax[k,col].set_title(f"{cls} ({counts[cls]})" if k==0 else f"exp{r['exp']} · {r['num']}", fontsize=11)
            ax[k,col].axis("off")
    fig.suptitle("Exemples réels — Magnetic Tile Surface Defects", fontsize=17, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output/"exemples_dataset.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # Exemple de prises proches dans une série : les vues Crack 3191 à 3279.
    series = [r for r in rows if 3191<=r["num"]<=3279 and r["classe_origine"]=="Crack"]
    series.sort(key=lambda r:r["exp"])
    if series:
        fig, axes = plt.subplots(1, len(series), figsize=(15, 4), facecolor="white", squeeze=False)
        for ax, r in zip(axes[0],series):
            ax.imshow(Image.open(ROOT/"data"/r["fichier"]).convert("L"), cmap="gray")
            ax.set_title(f"exp{r['exp']} | {r['num']}", fontsize=10)
            ax.axis("off")
        fig.suptitle("Série de vues proches — défaut Crack (groupe commun)", fontsize=16,fontweight="bold")
        fig.tight_layout()
        fig.savefig(output/"serie_vues_crack.png", dpi=150,bbox_inches="tight")
        plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage : python notebooks/analyse_donnees.py CHEMIN/archive.zip")
    analyser(Path(sys.argv[1]).expanduser().resolve())
