# Vidéo de démonstration (2 min 30)

**0:00-0:20 — Aya : contexte**
« Bonjour, nous sommes le groupe 13C. TileInspect est un prototype de contrôle visuel des tuiles magnétiques. Il distingue trois états : normal, défaut superficiel et défaut critique. »

**0:20-0:45 — Mustapha : démarrage**
Afficher deux terminaux ; lancer FastAPI puis Streamlit avec les commandes du README. Ouvrir /health puis /docs.
« L'API charge une seule fois notre modèle Keras. Streamlit est séparé et communique uniquement en HTTP. »

**0:45-1:20 — Badr Eddine : prédiction**
Ouvrir l'accueil, accéder à Prédiction, déposer samples/exemple_2.jpg et lancer l'analyse. 
« L'image est transmise comme fichier multipart. FastAPI applique le même prétraitement que pendant l'entraînement puis retourne les probabilités sous forme JSON. »
Afficher le résultat véritable obtenu : classe, confiance, top 3, temps et Grad-CAM.

**1:20-1:55 — Aya : fonctions complémentaires**
Montrer l'historique SQLite, le bouton d'export CSV et donner un retour correcte/incorrecte. Ouvrir les informations modèle ; présenter les valeurs affichées, et l'importance du rappel des défauts critiques. Ne réciter aucun chiffre autre que les valeurs réellement calculées.

**1:55-2:20 — Mustapha : erreur**
Dans Swagger, envoyer un fichier texte ou un JPG corrompu ; montrer le message d'erreur. Ou arrêter l'API puis réessayer dans Streamlit et montrer l'erreur lisible sans trace Python. Redémarrer l'API.

**2:20-2:30 — Badr Eddine : conclusion**
« Ce prototype illustre l'intégration de Deep Learning dans une application. Le niveau de gravité est une hypothèse pédagogique ; il faut des essais sur de nouvelles pièces et une validation humaine avant un usage industriel. »
