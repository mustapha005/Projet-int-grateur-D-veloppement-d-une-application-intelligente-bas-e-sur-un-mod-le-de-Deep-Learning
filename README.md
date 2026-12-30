<p align="center"><img src="docs/menu/banniere.webp" alt="TileInspect : classification d'anomalies industrielles" width="100%"></p>

<p align="center">
<img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
<img alt="TensorFlow 2.21" src="https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white">
<img alt="FastAPI 0.115" src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white">
<img alt="Streamlit 1.67" src="https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white">
<img alt="Accuracy sur le test : 79,31 %" src="https://img.shields.io/badge/accuracy%20test-79%2C31%20%25-C0392B">
</p>

<p align="center">
<a href="#démo"><img src="docs/menu/demo.svg" alt="Démo"></a>
<a href="#résultats"><img src="docs/menu/resultats.svg" alt="Résultats"></a>
<a href="#modèle"><img src="docs/menu/modele.svg" alt="Modèle"></a>
<a href="#données"><img src="docs/menu/donnees.svg" alt="Données"></a>
<a href="#architecture"><img src="docs/menu/architecture.svg" alt="Architecture"></a>
<a href="#api"><img src="docs/menu/api.svg" alt="API"></a>
<a href="#interface"><img src="docs/menu/interface.svg" alt="Interface"></a>
<a href="#installation"><img src="docs/menu/installation.svg" alt="Installation"></a>
<a href="#équipe"><img src="docs/menu/equipe.svg" alt="Équipe"></a>
</p>

TileInspect aide à contrôler des tuiles magnétiques à partir d'une photo. L'application classe la pièce en **normal**, **défaut superficiel** ou **défaut critique**, affiche un niveau de confiance et montre les zones de l'image qui ont pesé dans la réponse.

> [!IMPORTANT]
> C'est un prototype pédagogique. Sur le test, la moitié des défauts est encore classée normale : la décision doit rester humaine.

## Démo

<p align="center"><a href="https://projet-int-grateur-git-bstrwaspk35zlkb9sauvye.streamlit.app/"><img src="docs/menu/application.svg" alt="Ouvrir l'application en ligne"></a></p>
<p align="center"><sub>Application en ligne. Si elle est en veille, le premier affichage prend plus de temps.</sub></p>

<p align="center"><a href="docs/video/demo.mp4"><img src="docs/video/apercu.webp" alt="Aperçu animé : dépôt d'une photo, analyse, carte Grad-CAM, fichier refusé et historique" width="90%"></a></p>
<p align="center"><sub>Extraits de la démonstration. Cliquez sur l'image pour ouvrir la vidéo complète, avec le son (2 min 30).</sub></p>

## Résultats

Les trois modèles sont évalués sur les mêmes 203 images de test.

| Modèle | Accuracy | Macro-F1 | Rappel critique |
|---|:---:|:---:|:---:|
| Repère : toujours « normal » | 70,44 % | 27,55 % | 0,00 % |
| CNN depuis zéro | 40,89 % | 33,96 % | 28,21 % |
| MobileNetV2, tête gelée | 63,55 % | 47,37 % | 48,72 % |
| **MobileNetV2 + LoRA** | **79,31 %** | **66,12 %** | **58,97 %** |

Le macro-F1 donne le même poids à chaque classe. Le rappel critique est la part des défauts critiques reconnus comme tels.

<table>
<tr>
<td width="50%"><img src="docs/results/comparaison.webp" alt="Comparaison des trois modèles sur le test"></td>
<td width="50%"><img src="docs/results/confusion.webp" alt="Matrices de confusion avant et après LoRA"></td>
</tr>
<tr>
<td align="center"><sub>Scores sur le test</sub></td>
<td align="center"><sub>Matrices de confusion, avant et après LoRA</sub></td>
</tr>
</table>

- **Ce qui progresse :** les fausses alarmes passent de 37 à 12 sur 143 tuiles normales, et 23 défauts critiques sur 39 sont reconnus, contre 19 avant.
- **Ce qui ne progresse pas :** 30 défauts sur 60 sont classés normaux, contre 28 avant.

<details open>
<summary><b>Explication visuelle avec Grad-CAM</b></summary>
<br>
<p align="center"><img src="docs/results/gradcam.webp" alt="Deux tuiles et leur carte Grad-CAM" width="90%"></p>

Sur `exemple_2`, la zone chaude tombe sur le petit trou visible à l'œil. Sur `exemple_1`, classée normale, la carte ne désigne rien de précis. Grad-CAM montre ce qui a influencé la réponse, pas le contour certifié du défaut.

</details>

<details>
<summary><b>Résultats par classe</b></summary>
<br>

| Classe | Précision | Rappel | F1 | Images |
|---|:---:|:---:|:---:|:---:|
| Normal | 81,37 % | 91,61 % | 86,18 % | 143 |
| Défaut superficiel | 100,00 % | 33,33 % | 50,00 % | 21 |
| Défaut critique | 65,71 % | 58,97 % | 62,16 % | 39 |

La précision de 100 % sur les défauts superficiels ne repose que sur 7 prédictions.

</details>

<details>
<summary><b>Essais comparés sur la validation</b></summary>
<br>

| Essai | Graine | Accuracy | Macro-F1 | Rappel critique |
|---|:---:|:---:|:---:|:---:|
| **LoRA (retenu)** | 42 | **88,00 %** | **83,35 %** | **79,49 %** |
| LoRA sans masques | 42 | 85,50 % | 81,06 % | 79,49 % |
| LoRA + fine-tuning | 42 | 85,00 % | 78,17 % | 71,79 % |
| Fine-tuning seul | 42 | 84,00 % | 76,24 % | 74,36 % |
| LoRA | 7 | 83,00 % | 73,62 % | 74,36 % |

Avec une autre graine, la même configuration perd près de 10 points de macro-F1. L'ordre entre les variantes n'est donc pas concluant. Seul l'essai retenu a été évalué sur le test.

</details>

## Modèle

```mermaid
flowchart LR
    V0["<b>Modèle initial</b><br/>CNN depuis zéro<br/>160 × 160<br/>40,89 %"]
    V1["<b>Version 1</b><br/>MobileNetV2, tête gelée<br/>160 × 160<br/>63,55 %"]
    V2["<b>Version 2</b><br/>MobileNetV2 + LoRA<br/>320 × 320<br/>79,31 %"]
    V0 -->|transfert d'apprentissage| V1 -->|LoRA, deux échelles| V2
    classDef a fill:#7F8C8D,color:#fff,stroke:none
    classDef b fill:#1A5276,color:#fff,stroke:none
    classDef c fill:#C0392B,color:#fff,stroke:none
    class V0 a
    class V1 b
    class V2 c
```

<p align="center"><sub>Évolution du modèle. Les pourcentages sont l'accuracy sur le test.</sub></p>

<details open>
<summary><b>Version 2 : MobileNetV2 + LoRA (modèle livré)</b></summary>
<br>
<p align="center"><img src="docs/schemas/v2-lora.webp" alt="Architecture du modèle MobileNetV2 + LoRA" width="85%"></p>

- **LoRA de rang 16** : les poids ImageNet restent gelés et une petite correction est apprise, `W' = W + A × B`. Avec la tête, 523 659 paramètres sont entraînés.
- **Entrée en 320 × 320** : la taille d'un défaut double dans chaque dimension.
- **Deux échelles** : le pas 16 garde le détail, le pas 32 apporte le contexte.
- **Moyenne et maximum** : une réponse forte mais minuscule reste visible.
- **Masques de défaut** : ils guident l'apprentissage, sur l'ensemble d'entraînement seulement. L'application n'utilise que la photo.

À la sauvegarde, la correction est fusionnée dans les poids. `models/best_model.keras` (10,7 Mo) est donc un modèle Keras ordinaire.

<p align="center"><img src="docs/results/courbes-v2.webp" alt="Perte d'entraînement et macro-F1 de validation de la version 2" width="80%"></p>

</details>

<details>
<summary><b>Version 1 : MobileNetV2, tête gelée</b></summary>
<br>
<p align="center"><img src="docs/schemas/v1-mobilenetv2.webp" alt="Architecture de MobileNetV2 avec une tête de classification" width="85%"></p>

Seuls les 3 843 poids de la tête sont appris. Dégeler les 20 dernières couches a fait baisser le macro-F1 de validation de 59,89 % à 52,50 %, donc cette étape n'a pas été retenue. En 160 × 160, un défaut critique médian ne fait qu'environ 7 × 7 pixels.

<p align="center"><img src="docs/results/courbes-v1.webp" alt="Macro-F1 pendant l'entraînement du CNN et de MobileNetV2" width="80%"></p>

</details>

<details>
<summary><b>Modèle initial : CNN depuis zéro</b></summary>
<br>
<p align="center"><img src="docs/schemas/v0-cnn.webp" alt="Architecture du CNN" width="85%"></p>

Le réseau compte 43 155 poids, tous appris sur les 941 images d'entraînement. Il sert de point de comparaison.

</details>

## Données

```mermaid
flowchart LR
    Z["Magnetic Tile Defect<br/>1 344 photos + masques"] --> C["6 catégories<br/>regroupées en 3 classes"] --> G["177 groupes<br/>de vues proches"]
    G --> T["Entraînement<br/>941 images"]
    G --> V["Validation<br/>200 images"]
    G --> E["Test<br/>203 images"]
    T --> M["Entraînement<br/>des modèles"] --> V2["Choix sur le macro-F1<br/>de validation"]
    V --> V2 --> R["Évaluation finale<br/>du modèle retenu"]
    E --> R
    classDef d fill:#1E8449,color:#fff,stroke:none
    classDef m fill:#C0392B,color:#fff,stroke:none
    class T,V,E d
    class R m
```

| Classe | Catégories d'origine | Images |
|---|---|:---:|
| Normal | Free | 952 |
| Défaut superficiel | Uneven, Fray | 135 |
| Défaut critique | Blowhole, Break, Crack | 257 |

Ce regroupement par gravité est une hypothèse de l'équipe, pas une norme industrielle. Les vues proches d'une même pièce restent dans le même ensemble, pour ne pas gonfler les scores du test. Ces groupes sont estimés, car l'identité des pièces n'est pas documentée.

<details>
<summary><b>Exemples d'images et répartition</b></summary>
<br>
<p align="center"><img src="docs/results/exemples-dataset.webp" alt="Exemples réels de chaque catégorie" width="85%"></p>
<p align="center"><img src="docs/results/distribution.webp" alt="Nombre d'images par catégorie" width="70%"></p>
</details>

<details>
<summary><b>Préparer les données</b></summary>
<br>

Le jeu de données vient de [Magnetic Tile Defect](https://github.com/abin24/Magnetic-tile-defect-datasets) (copie sur [Kaggle](https://www.kaggle.com/datasets/alex000kim/magnetic-tile-surface-defects)). Référence : *Surface Defect Saliency of Magnetic Tile*, IEEE CASE 2018, DOI 10.1109/COASE.2018.8560423.

```bash
python notebooks/analyse_donnees.py /chemin/vers/archive.zip
```

Le script extrait les photos dans `data/` (exclu de Git), les vérifie et crée `results/manifest_images.csv`. Pour l'entraînement LoRA, les masques PNG de l'archive doivent aussi se trouver dans `data/`, à côté des photos. L'application n'a pas besoin du jeu de données.

</details>

## Architecture

L'interface et le modèle ne communiquent que par HTTP. L'API charge le modèle une seule fois, au démarrage.

```mermaid
flowchart TB
    U(["Opérateur"]) -->|photo| S["Streamlit<br/>3 pages"]
    S -->|"HTTP : photo"| F["FastAPI<br/>6 routes"]
    F -->|"JSON : classe, confiance, carte"| S
    F --> P["Prétraitement partagé"] --> M["MobileNetV2 + LoRA<br/>et Grad-CAM"]
    F <--> D[("SQLite<br/>historique et retours")]
    F --> C["Export CSV"]
    classDef ui fill:#1E8449,color:#fff,stroke:none
    classDef api fill:#1A5276,color:#fff,stroke:none
    classDef ml fill:#C0392B,color:#fff,stroke:none
    class S ui
    class F,P api
    class M ml
```

<details open>
<summary><b>Parcours d'une analyse</b></summary>
<br>

```mermaid
sequenceDiagram
    actor O as Opérateur
    participant S as Streamlit
    participant A as FastAPI
    participant K as Modèle Keras
    participant D as SQLite
    O->>S: Dépose une photo et lance l'analyse
    S->>A: POST /predict
    alt Fichier refusé
        A-->>S: 400, 413 ou 415 avec un message
        S-->>O: Explique le problème
    else Fichier valide
        A->>A: Orientation EXIF, RGB, 320 × 320, division par 255
        A->>K: Image préparée
        K-->>A: Probabilités et carte Grad-CAM
        A->>D: Enregistre le résultat, sans l'image
        A-->>S: Réponse JSON
        S-->>O: Classe, confiance et carte
        O->>S: Correcte ou incorrecte
        S->>A: POST /feedback/{id}
        A->>D: Enregistre le retour
    end
```

</details>

<details>
<summary><b>Cas d'utilisation</b></summary>
<br>

```mermaid
flowchart LR
    O(["Opérateur qualité"]) --- A(["Déposer une photo"])
    O --- B(["Lire la classe et la confiance"])
    O --- C(["Voir la carte Grad-CAM"])
    O --- D(["Signaler une erreur"])
    R(["Responsable d'atelier"]) --- E(["Consulter l'historique"])
    R --- F(["Exporter en CSV"])
    R --- G(["Lire les performances du modèle"])
    classDef acteur fill:#2C3E50,color:#fff,stroke:none
    class O,R acteur
```

</details>

<details>
<summary><b>Base de données</b></summary>
<br>

```mermaid
erDiagram
    PREDICTIONS {
        INTEGER id PK "numéro automatique"
        TEXT date "date et heure"
        TEXT fichier "nom du fichier, sans l'image"
        TEXT classe "classe prédite"
        REAL confiance "probabilité de la classe"
        REAL temps_ms "durée du traitement"
        TEXT retour "correcte, incorrecte ou vide"
    }
```

L'historique est enregistré dans `results/predictions.sqlite3`. Les images ne sont jamais conservées.

</details>

<details>
<summary><b>Organisation du dépôt</b></summary>
<br>

```text
backend/      API, prétraitement, Grad-CAM et base SQLite
interface/    pages Streamlit, styles et démarrage automatique de l'API
models/       modèle livré et ses informations
notebooks/    analyse des données et entraînement
results/      métriques, courbes et manifeste des images
samples/      deux photos de démonstration
tests/        21 cas de test
docs/         visuels de ce README
```

</details>

## API

| Méthode | Route | Rôle |
|:---:|---|---|
| `GET` | `/health` | État du serveur et du modèle |
| `GET` | `/model-info` | Classes, métriques et limites |
| `POST` | `/predict` | Classe, probabilités et carte Grad-CAM |
| `GET` | `/history` | Historique des prédictions |
| `GET` | `/history.csv` | Export CSV |
| `POST` | `/feedback/{id}` | Retour de l'opérateur : `{"correcte": true}` |

```bash
curl -F "file=@samples/exemple_2.jpg" http://127.0.0.1:8000/predict
```

<details>
<summary><b>Exemple de réponse</b></summary>
<br>

```json
{
  "id": 2,
  "classe": "defaut_critique",
  "confiance": 0.8966,
  "top3": [
    {"classe": "defaut_critique", "probabilite": 0.8966},
    {"classe": "normal", "probabilite": 0.0897},
    {"classe": "defaut_superficiel", "probabilite": 0.0137}
  ],
  "temps_ms": 242.08,
  "message": "Le modèle classe cette image comme « defaut critique » avec une confiance de 90%. […]",
  "gradcam_base64": "…"
}
```

Les probabilités sont arrondies ici pour la lecture.

</details>

<details>
<summary><b>Erreurs prévues</b></summary>
<br>

| Code | Situation |
|:---:|---|
| 400 | Fichier absent, vide ou corrompu |
| 404 | Prédiction introuvable |
| 413 | Fichier de plus de 10 Mo |
| 415 | Format autre que JPEG, PNG, WEBP ou BMP |
| 503 | Modèle non chargé |

</details>

<details>
<summary><b>Documentation interactive</b></summary>
<br>
<p align="center"><img src="docs/screenshots/api-docs.webp" alt="Documentation Swagger de l'API" width="85%"></p>
<p align="center"><sub>Disponible sur http://127.0.0.1:8000/docs quand l'API tourne.</sub></p>
</details>

## Interface

<p align="center"><img src="docs/screenshots/inspection-critique.webp" alt="Page Inspection : défaut critique détecté" width="95%"></p>
<p align="center"><sub>Page Inspection : photo, diagnostic, carte Grad-CAM et retour de l'opérateur.</sub></p>

<details>
<summary><b>Tuile normale</b></summary>
<br>
<p align="center"><img src="docs/screenshots/inspection-normal.webp" alt="Page Inspection : tuile normale" width="95%"></p>
</details>

<details>
<summary><b>Fichier refusé</b></summary>
<br>
<p align="center"><img src="docs/screenshots/erreur.webp" alt="Message affiché pour un fichier corrompu" width="95%"></p>
</details>

<details>
<summary><b>Historique et export CSV</b></summary>
<br>
<p align="center"><img src="docs/screenshots/historique.webp" alt="Page Historique" width="95%"></p>
</details>

<details>
<summary><b>Performances du modèle</b></summary>
<br>
<p align="center"><img src="docs/screenshots/modele.webp" alt="Page Modèle" width="95%"></p>
</details>

## Installation

Python 3.12 est conseillé.

```bash
git clone https://github.com/mustapha005/Projet-int-grateur-D-veloppement-d-une-application-intelligente-bas-e-sur-un-mod-le-de-Deep-Learning.git TileInspect
cd TileInspect
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m streamlit run interface/main.py
```

L'interface s'ouvre sur http://127.0.0.1:8501 et démarre l'API elle-même. La première analyse peut attendre le chargement du modèle.

<details>
<summary><b>Windows PowerShell</b></summary>
<br>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python -m streamlit run interface/main.py
```

</details>

<details>
<summary><b>Lancer l'API et l'interface séparément</b></summary>
<br>

Ouvrir deux terminaux à la racine du projet, avec le même environnement activé.

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

```bash
python -m streamlit run interface/main.py
```

`TILE_API_URL` désigne une API déjà hébergée. `TILE_AUTO_START_API=0` désactive le démarrage automatique.

</details>

<details>
<summary><b>Déployer sur Streamlit Community Cloud</b></summary>
<br>

Choisir la branche `main`, le fichier `interface/main.py` et Python 3.12. Le `requirements.txt` à la racine installe seulement ce qui sert à l'inférence. Avec Python 3.14, il sélectionne TensorFlow 2.22.1.

L'historique peut être perdu au redémarrage du service. Ne pas y envoyer d'images confidentielles.

</details>

<details>
<summary><b>Lancer les tests</b></summary>
<br>

```bash
python -m pytest -v
```

Les 21 cas couvrent l'API avec une vraie prédiction (9), son démarrage automatique (6) et les versions à installer selon la machine (6).

</details>

<details>
<summary><b>Refaire l'entraînement</b></summary>
<br>

```bash
python notebooks/entrainement_lora.py essai lora --variante lora
python notebooks/entrainement_lora.py final lora
```

Un essai LoRA demande environ 7 Go de mémoire. L'action `final` refuse un essai qui n'est pas le meilleur en validation. Les autres variantes sont `tete`, `lora_finetune`, `lora_sans_masque` et `finetune_seul`.

`notebooks/entrainement.py` réentraîne les deux premiers modèles. Attention : il remplace `models/best_model.keras` par l'ancien modèle en 160 × 160.

</details>

<details>
<summary><b>Problèmes fréquents</b></summary>
<br>

- **`Router.__init__() got an unexpected keyword argument 'on_startup'`** : une autre version de Starlette est utilisée. Recréer l'environnement sans `--system-site-packages`, puis réinstaller les dépendances. La version attendue est 0.46.2.
- **TensorFlow introuvable sur un Mac Intel** : TensorFlow 2.21 n'est pas publié pour ces machines. Utiliser un Mac Apple Silicon, Windows ou Linux.

</details>

## Limites et suites

| Limite actuelle | Suite proposée |
|---|---|
| La moitié des défauts du test est classée normale | Régler le seuil de décision sur la validation |
| Les résultats varient avec la graine | Répéter les essais et publier moyenne et écart-type |
| Les défauts superficiels sont rares et la base ne couvre qu'un type de pièce | Collecter de nouvelles images |
| La confiance affichée n'est pas calibrée | Calibrer les probabilités |

## Équipe

| Étudiants, groupe 13C | Encadrante | Cadre |
|---|---|---|
| AGRIGAH Aya<br>AARAB Mustapha<br>TOUBANI Badr Eddine | Pre. OUHMIDA Asmae | Framework Deep Learning & Machine Learning<br>SDIA, ENSET Mohammedia, 2026-2027 |

Pour aller plus loin : [rapport de projet](rapport.pdf) (10 pages) et [présentation](presentation.pptx) (10 diapositives).
