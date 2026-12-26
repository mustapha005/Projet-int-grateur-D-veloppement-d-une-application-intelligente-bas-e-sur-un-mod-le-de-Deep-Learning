"""Persistance simple des résultats et des retours utilisateurs (SQLite)."""
import csv
import io
import sqlite3
from pathlib import Path
from contextlib import contextmanager, closing

@contextmanager
def connexion(path):
    with closing(sqlite3.connect(path)) as db:
        with db:
            yield db


def init_db(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connexion(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            fichier TEXT NOT NULL, classe TEXT NOT NULL,
            confiance REAL NOT NULL, temps_ms REAL NOT NULL,
            retour TEXT)""")

def ajouter(path, fichier, classe, confiance, temps_ms):
    with connexion(path) as db:
        cursor = db.execute(
            "INSERT INTO predictions(fichier,classe,confiance,temps_ms) VALUES(?,?,?,?)",
            (fichier, classe, confiance, temps_ms))
        return cursor.lastrowid

def historique(path):
    with connexion(path) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("SELECT * FROM predictions ORDER BY id DESC")]

def enregistrer_retour(path, identifiant, correcte):
    with connexion(path) as db:
        c = db.execute("UPDATE predictions SET retour=? WHERE id=?",
                       ("correcte" if correcte else "incorrecte", identifiant))
        return c.rowcount == 1

def export_csv(path):
    buffer = io.StringIO()
    columns = ["id","date","fichier","classe","confiance","temps_ms","retour"]
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(historique(path))
    return "\ufeff" + buffer.getvalue()

