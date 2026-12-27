"""Démarrage facultatif du serveur HTTP, sans importer le modèle dans Streamlit."""
import atexit
import os
import socket
import subprocess
import sys
import threading
import time

import requests


class ApiIndisponible(RuntimeError):
    """Erreur compréhensible à afficher dans l'interface."""


class ApiRuntime:
    def __init__(self, racine, url_externe="", demarrage_auto=True, delai=90):
        self.racine = racine
        self.url_externe = url_externe.rstrip("/")
        self.url = self.url_externe or "http://127.0.0.1:8000"
        self.demarrage_auto = demarrage_auto
        self.delai = delai
        self.processus = None
        self.verrou = threading.Lock()
        atexit.register(self.arreter)

    def _health(self):
        """Reconnaître notre API, même si son modèle est en état dégradé."""
        try:
            # Pour une adresse locale, ne pas passer par un proxy HTTP externe.
            with requests.Session() as session:
                session.trust_env = False
                reponse = session.get(self.url + "/health", timeout=1)
            etat = reponse.json() if reponse.ok else None
            if isinstance(etat, dict) and etat.get("serveur") == "operationnel":
                return etat
        except (requests.RequestException, ValueError):
            pass
        return None

    def _demarrer(self):
        """Un processus Uvicorn séparé, avec un seul worker et un seul modèle."""
        environnement = os.environ.copy()
        environnement.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        environnement.setdefault("TF_NUM_INTRAOP_THREADS", "2")
        environnement.setdefault("TF_NUM_INTEROP_THREADS", "2")
        environnement.setdefault("OMP_NUM_THREADS", "2")
        try:
            # Le mode manuel utilise 8000 ; le mode automatique prend un port libre.
            # Cela évite un conflit si le serveur hébergé emploie déjà le port 8000.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as adresse:
                adresse.bind(("127.0.0.1", 0))
                port = adresse.getsockname()[1]
            self.url = f"http://127.0.0.1:{port}"
            self.processus = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "backend.app:app",
                 "--host", "127.0.0.1", "--port", str(port), "--workers", "1"],
                cwd=self.racine, env=environnement,
            )
        except OSError as erreur:
            raise ApiIndisponible("Impossible de lancer FastAPI. Vérifiez les dépendances du projet.") from erreur

    def assurer_disponible(self):
        """Réutiliser l'API existante ou attendre le démarrage automatique."""
        if self.url_externe:
            # Une API explicitement configurée doit rester la seule destination.
            return self.url
        with self.verrou:
            if self._health() is not None:
                return self.url
            if not self.demarrage_auto:
                raise ApiIndisponible("FastAPI est arrêté. Démarrez le serveur puis réessayez.")

            if self.processus is None or self.processus.poll() is not None:
                self._demarrer()
            fin = time.monotonic() + self.delai
            while time.monotonic() < fin:
                if self._health() is not None:
                    return self.url
                if self.processus.poll() is not None:
                    raise ApiIndisponible(
                        "FastAPI n'a pas démarré. Vérifiez les journaux du serveur et les dépendances."
                    )
                time.sleep(0.5)
            raise ApiIndisponible("Le modèle met trop de temps à démarrer. Réessayez dans quelques secondes.")

    def arreter(self):
        """Ne fermer que le processus que cet objet a lui-même lancé."""
        processus = self.processus
        if processus is not None and processus.poll() is None:
            try:
                # Un Python de venv Windows peut lancer un processus fils : fermer l'arbre
                # du serveur que nous avons démarré, sans toucher aux autres serveurs.
                if os.name == "nt":
                    try:
                        # Pas de PIPE : aucun thread de lecture lors de l'arrêt de Python.
                        subprocess.run(["taskkill", "/PID", str(processus.pid), "/T", "/F"],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=5, check=False)
                    except (OSError, RuntimeError, subprocess.TimeoutExpired):
                        pass
                processus.terminate()
                processus.wait(timeout=5)
            except subprocess.TimeoutExpired:
                processus.kill()
                processus.wait()
            except OSError:
                pass
