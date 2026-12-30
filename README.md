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

### Démarrage automatique dans Streamlit

Si le serveur local n'est pas déjà disponible, Streamlit peut maintenant lancer Uvicorn dans un processus séparé lors du premier appel HTTP. Le modèle est toujours chargé uniquement dans FastAPI. Pour lancer l'application avec une seule commande, après installation des dépendances :

    python -m streamlit run interface/main.py

La première analyse ou consultation des informations peut attendre le chargement du modèle (jusqu'à 90 secondes). `TILE_AUTO_START_API=0` désactive ce démarrage ; `TILE_API_URL` permet de définir l'adresse d'une API déjà hébergée. Dans ce dernier cas, aucun serveur local n'est démarré.

Si vous utilisez Streamlit Community Cloud, choisissez la branche `main`, le fichier `interface/main.py` et Python 3.12. Le `requirements.txt` à la racine installe les dépendances de l'inférence, dont TensorFlow CPU sur Linux. Il n'est pas nécessaire de déployer une deuxième application : Uvicorn écoute sur `127.0.0.1` et choisit un port libre dans le même environnement, mais dans un processus séparé (8000 reste le port du lancement manuel). Après un commit modifiant les dépendances, attendre la reconstruction de l'application ; en cas d'échec, consulter les logs de l'application. La mémoire et l'historique SQLite d'un hébergement temporaire ne sont pas garantis d'être conservés après redémarrage. Ne pas l'utiliser pour des images industrielles confidentielles.

Vérification du 27/12/2026 (ancien modèle) : les 9 tests de l'API et les 6 tests du gestionnaire de démarrage ont réussi. Le lancement automatique a été vérifié en HTTP réel sur un port libre, y compris l'inférence (exemple_2.jpg : défaut critique, confiance 61,10 %), les routes de modèle, l'historique, le CSV et le retour utilisateur. Les quatre pages Streamlit ont été exécutées avec AppTest et le serveur lancé automatiquement : les pages Résultats et Informations sur le modèle répondent sans erreur. Le redéploiement sur Streamlit Community Cloud reste à vérifier après publication du commit.

**Compatibilité Python 3.14 sur Streamlit Cloud :** si l'application a déjà été créée avec Python 3.14, le `requirements.txt` à la racine sélectionne TensorFlow 2.22.1 (version CPU sur Linux x86-64), qui publie des roues CPython 3.14. Pour Python 3.12/3.13, TensorFlow 2.21.0 est conservé. Les poids Keras et les métriques calculées lors de l'entraînement restent inchangés ; l'inférence sur Python 3.14 doit être vérifiée après le redéploiement. La configuration Python 3.12 reste recommandée pour reproduire exactement l'environnement d'entraînement.

## Dataset et reproductibilité

Source officielle : https://github.com/abin24/Magnetic-tile-defect-datasets.  
Copie Kaggle : https://www.kaggle.com/datasets/alex000kim/magnetic-tile-surface-defects  
Référence : *Surface Defect Saliency of Magnetic Tile*, IEEE CASE 2018, DOI 10.1109/COASE.2018.8560423.

Télécharger archive.zip depuis Kaggle. Il contient 1 344 JPG et 1 344 masques PNG. Les masques servent seulement à l'entraînement du modèle LoRA.

    python notebooks/analyse_donnees.py /chemin/vers/archive.zip

Le script extrait les JPG dans data/ (exclu de Git), vérifie leur décodage et crée le manifeste. Pour le rendu, aucun dataset complet n'est nécessaire : le modèle et deux exemples suffisent.

Regroupement pédagogique : Free → normal ; Uneven, Fray → defaut_superficiel ; Crack, Break, Blowhole → defaut_critique. Cette gravité est une hypothèse de l'équipe, pas une norme industrielle.

Les noms expX_num_Y et la similarité des vues suggèrent des acquisitions répétées. Le script regroupe par proximité des numéros (écart ≤300, ou suite d'expériences), fusionne les doublons d'octets/pixels et les paires intergroupes très proches (corrélation et empreintes perceptuelles). Il obtient 177 groupes conservateurs : l'identité physique n'est pas documentée. Le split groupé stratifié, seed 42, comporte 941 train / 200 validation / 203 test. Aucun groupe identifié ne se retrouve dans deux splits. Les deux modèles utilisent exactement ce manifeste.

### Modèle livré : MobileNetV2 + LoRA

Le premier modèle (tête gelée, 160 × 160) plafonnait à 63,55 % d'accuracy. Un défaut critique médian ne couvre que 0,2 à 0,4 % de la tuile, soit environ 7 × 7 pixels à cette taille : il disparaissait dans le réseau. Le réentraînement (`notebooks/entrainement_lora.py`) apporte :

- transfer learning : poids ImageNet de MobileNetV2 gelés, nouvelle tête à deux échelles (pas 16 et 32), moyenne et maximum ;
- LoRA de rang 16 sur les 23 convolutions 1 × 1 des blocs 6 à 16 et la sortie, fusionné dans les poids à la sauvegarde ;
- entrée 320 × 320, augmentation géométrique et photométrique, poids moyennés (EMA) ;
- masques de défaut du dataset en supervision auxiliaire, **sur le train uniquement** ; l'inférence n'utilise que l'image.

Même split et même test de 203 images que les anciens modèles :

| Modèle | Accuracy test | Macro-F1 test | Rappel critique test |
|---|---|---|---|
| CNN depuis zéro | 40,89 % | 33,96 % | 28,21 % |
| MobileNetV2, tête gelée | 63,55 % | 47,37 % | 48,72 % |
| **MobileNetV2 + LoRA** | **79,31 %** | **66,12 %** | **58,97 %** |

Le choix a été fait sur le macro-F1 de validation (`results/essais_validation.csv`), puis seul l'essai retenu a été évalué sur le test. À lire avec prudence : 16 défauts critiques sur 39 et 14 défauts superficiels sur 21 sont encore classés normaux. La même configuration avec une autre graine passe de 83,4 % à 73,6 % de macro-F1 en validation : les écarts entre variantes LoRA ne sont donc pas concluants, contrairement au gain sur l'ancien modèle.

Reproduire (les JPG et les masques PNG de l'archive doivent être dans data/ ; un essai LoRA demande environ 7 Go de mémoire) :

    python notebooks/entrainement_lora.py essai lora --variante lora
    python notebooks/entrainement_lora.py final lora

Variantes : `tete`, `lora`, `lora_finetune`, `lora_sans_masque`, `finetune_seul`. L'action `final` refuse un essai qui n'est pas le meilleur en validation. Sur CPU, le résultat peut varier légèrement d'une exécution à l'autre.

### Anciens modèles de référence

**Entraîner** (CPU possible, poids ImageNet téléchargés/cachés par Keras) :

    python notebooks/entrainement.py

Attention : ce script remplace models/best_model.keras par l'ancien modèle 160 × 160.

Le notebook notebooks/entrainement_evaluation.ipynb contient les cellules d'analyse, entraînement et évaluation. Le script utilise backend/preprocessing.py : orientation EXIF, RGB, taille 160 × 160, division par 255 (l'API lit la taille dans le modèle chargé : 320 × 320 pour le modèle livré). MobileNetV2 applique ensuite une normalisation [-1,1] dans son graphe.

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

L'installation et les tests d'intégration HTTP ont été réalisés le 26/12/2026 sur Windows 11 x64, Python 3.12.0. L'incompatibilité signalée précédemment venait d'un environnement virtuel créé avec `--system-site-packages`, qui héritait de Starlette 1.10.0 installée globalement. Installer la version fixée dans l'environnement du projet résout le problème, la copie locale ayant priorité :

    python -m pip install -r backend/requirements.txt

Si l'erreur `Router.__init__() got an unexpected keyword argument 'on_startup'` apparaît malgré tout, vérifier la version réellement chargée :

    python -c "import starlette; print(starlette.__version__, starlette.__file__)"

Elle doit afficher 0.46.2 et un chemin situé dans .venv. Sinon, recréer l'environnement sans `--system-site-packages`.

Résultats obtenus le 26/12/2026 (ancien modèle) :

- `python -m pytest` : 9 tests réussis, dont la vraie inférence, le Grad-CAM, SQLite, le CSV et les quatre codes d'erreur.
- API démarrée sur 127.0.0.1:8000, modèle chargé (`/health` renvoie `etat: ok`) ; `/docs`, `/model-info`, `/predict`, `/history`, `/history.csv` et `/feedback/{id}` vérifiés en HTTP réel.
- Rejets confirmés en HTTP : image corrompue 400, fichier vide 400, extension non supportée 415, dépassement de 10 Mo 413, identifiant de retour inconnu 404.
- Interface démarrée sur 127.0.0.1:8501, les quatre pages rendues sans erreur, parcours complet exécuté dans un navigateur : dépôt d'une image, prédiction, Grad-CAM affiché, retour utilisateur enregistré, historique et export CSV.
- Les probabilités renvoyées par l'API sont identiques à celles du modèle appelé directement (exemple_1 normal 0,4130 ; exemple_2 defaut_critique 0,6110).

Les captures de la démonstration restent à prendre par l'équipe pour le rapport.

## Interface Streamlit — design actualisé

L'interface TileInspect présente un poste d'inspection compact : une navigation horizontale, une colonne pour la source de l'image, le diagnostic et le retour opérateur, ainsi qu'un comparateur original / Grad-CAM. Les pages Historique et Modèle complètent l'inspection. Les images de samples/ peuvent servir à la démonstration. Le curseur Grad-CAM ajuste uniquement l'intensité de la superposition affichée. Les endpoints FastAPI, le modèle, Grad-CAM, l'historique et le retour opérateur sont inchangés. Les styles se trouvent dans interface/assets/dashboard.css.

Lancement : python -m streamlit run interface/main.py

