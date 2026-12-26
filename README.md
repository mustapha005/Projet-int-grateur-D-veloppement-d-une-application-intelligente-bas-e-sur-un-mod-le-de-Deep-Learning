# TileInspect — Classification d'anomalies industrielles

Projet intégrateur DL & ML, Groupe 13C  
AGRIGAH Aya · AARAB Mustapha · TOUBANI Badr Eddine  
Encadrante : Pre. OUHMIDA Asmae

## Objectif

Analyser une image de tuile magnétique et prédire l'état **normal**, le **défaut superficiel** ou le **défaut critique**. La confiance softmax accompagne la classe ; elle n'est pas une garantie et ne constitue pas une décision industrielle.

## Architecture

Utilisateur → Streamlit → requête HTTP multipart → FastAPI → prétraitement partagé → modèle Keras → classe + confiance + Grad-CAM → JSON → Streamlit. L'API charge le modèle une fois au démarrage. SQLite conserve l'historique et les retours ; l'interface exporte les résultats en CSV. L'interface ne charge jamais TensorFlow ni le modèle.

## Installation (Python 3.12 conseillé)

### macOS (Apple Silicon)

Dans Terminal, vérifier la puce et la version : 

    uname -m
    python3 --version

Le fichier requirements cible Python 3.12 sur Apple Silicon ou Windows x64. Si uname affiche x86_64 sur Mac Intel, TensorFlow 2.21 ne dispose pas de roue macOS Intel dans la liste officielle : utiliser une machine ARM64/Windows/Linux compatible. Consulter https://www.tensorflow.org/install/pip avant toute adaptation de versions. Le projet a été entraîné localement sur Windows x64 CPU, pas sur le MacBook.

    cd ~/school/Groupe13C_ProjetDL
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r backend/requirements.txt

### Windows PowerShell

    cd Groupe13C_ProjetDL
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r backend/requirements.txt

## Lancer l'application

Ouvrir deux terminaux à la racine du projet, avec le même environnement activé.

**Terminal 1** : API

    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

**Terminal 2** : interface

    python -m streamlit run interface/main.py --server.address 127.0.0.1 --server.port 8501

- Interface : http://127.0.0.1:8501
- API Swagger : http://127.0.0.1:8000/docs
- État : http://127.0.0.1:8000/health
- Informations et métriques : http://127.0.0.1:8000/model-info

Choisir un fichier dans samples/, lancer la prédiction, consulter Grad-CAM, l'historique, le téléchargement CSV, puis donner un retour correct/incorrect.

## Dataset et reproductibilité

Source officielle : https://github.com/abin24/Magnetic-tile-defect-datasets.  
Copie Kaggle : https://www.kaggle.com/datasets/alex000kim/magnetic-tile-surface-defects  
Référence : *Surface Defect Saliency of Magnetic Tile*, IEEE CASE 2018, DOI 10.1109/COASE.2018.8560423.

Télécharger archive.zip depuis Kaggle. Il contient 1 344 JPG et 1 344 masques PNG. Seuls les JPG sont utilisés.

    python notebooks/analyse_donnees.py /chemin/vers/archive.zip

Le script extrait les JPG dans data/ (exclu de Git), vérifie leur décodage et crée le manifeste. Pour le rendu, aucun dataset complet n'est nécessaire : le modèle et deux exemples suffisent.

Regroupement pédagogique : Free → normal ; Uneven, Fray → defaut_superficiel ; Crack, Break, Blowhole → defaut_critique. Cette gravité est une hypothèse de l'équipe, pas une norme industrielle.

Les noms expX_num_Y et la similarité des vues suggèrent des acquisitions répétées. Le script regroupe par proximité des numéros (écart ≤300, ou suite d'expériences), fusionne les doublons d'octets/pixels et les paires intergroupes très proches (corrélation et empreintes perceptuelles). Il obtient 177 groupes conservateurs : l'identité physique n'est pas documentée. Le split groupé stratifié, seed 42, comporte 941 train / 200 validation / 203 test. Aucun groupe identifié ne se retrouve dans deux splits. Les deux modèles utilisent exactement ce manifeste.

**Entraîner** (CPU possible, poids ImageNet téléchargés/cachés par Keras) :

    python notebooks/entrainement.py

Le notebook notebooks/entrainement_evaluation.ipynb contient les cellules d'analyse, entraînement et évaluation. Le script utilise backend/preprocessing.py : orientation EXIF, RGB, taille 160 × 160, division par 255. MobileNetV2 applique ensuite une normalisation [-1,1] dans son graphe.

Après entraînement : results/comparison.csv, results/metriques.json, results/confusion_matrix.png, models/model_info.json et models/best_model.keras. Le choix repose exclusivement sur le macro-F1 de validation, puis les deux modèles sont évalués une dernière fois sur le test. Les poids des classes sont calculés uniquement sur le train.

## API et tests

| Méthode | Route | Fonction |
|---|---|---|
| GET | /health | Serveur et modèle |
| GET | /model-info | Classes, métriques et limites |
| POST | /predict | Image multipart (champ file), prédiction et Grad-CAM |
| GET | /history | Historique SQLite |
| GET | /history.csv | Export CSV |
| POST | /feedback/{id} | Retour utilisateur {"correcte": true/false} |

    python -m pytest -v

Pour appeler l'API sans l'interface :

    curl -F "file=@samples/exemple_1.jpg" http://127.0.0.1:8000/predict

Formats acceptés : JPEG, PNG, WEBP et BMP, taille maximale 10 Mo. Les erreurs sont retournées en français. 
L'historique est local dans results/predictions.sqlite3 ; il ne contient pas les images.

## Limites

Prototype pédagogique exclusivement. Le dataset est réduit et déséquilibré, les pièces sont issues du même domaine d'acquisition, les défauts petits sont difficiles à détecter et les labels de gravité sont hypothétiques. Les groupes sont estimés sans identifiants physiques. Grad-CAM explique des zones d'influence, pas la localisation certaine d'un défaut. La confiance doit être calibrée et le modèle validé sur de nouvelles pièces avant tout usage industriel.

## État des vérifications effectuées

L'entraînement complet des deux modèles, l'évaluation et le rechargement du gagnant ont été exécutés. Les fichiers results/verification_composants.json et results/verification_interface.json présentent les vérifications locales réelles : deux inférences Grad-CAM, rejets d'images invalides, SQLite, CSV, retour utilisateur et quatre pages Streamlit via AppTest. Le notebook fournit les étapes reproductibles et les scripts exécutés ; il n’est pas présenté comme un notebook déjà exécuté intégralement.

L'installation propre et les tests d'intégration HTTP restent à réaliser sur une machine autorisant le téléchargement des dépendances. La tentative locale a échoué suite au réseau restreint et à une incompatibilité entre FastAPI 0.115.14 et Starlette 1.10.0 préinstallée (Router.__init__() got an unexpected keyword argument 'on_startup'). Le fichier requirements fixe Starlette 0.46.2 pour cette version de FastAPI, mais cette combinaison n'a pas pu être installée ici.

Une fois l'installation terminée, lancer pytest, ouvrir /docs puis tester les quatre écrans et les fonctions complémentaires. Prendre de vraies captures de la démonstration, à ajouter au rapport. Aucune capture d'écran du parcours HTTP complet n'a été fabriquée.
