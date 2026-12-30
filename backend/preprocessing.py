"""Prétraitement partagé par le notebook, l'entraînement et l'API."""
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CLASSES = ["normal", "defaut_superficiel", "defaut_critique"]
INPUT_SIZE = (160, 160)  # taille par défaut ; l'API utilise celle du modèle chargé
MAX_BYTES = 10 * 1024 * 1024
FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}

class ImageInvalide(ValueError):
    """Erreur compréhensible par l'utilisateur."""

def charger_image(source: bytes | str | Path, taille=INPUT_SIZE):
    """Décodage RGB, orientation EXIF, redimensionnement bilinéaire et [0,1]."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    if not raw:
        raise ImageInvalide("Le fichier est vide.")
    if len(raw) > MAX_BYTES:
        raise ImageInvalide("Le fichier dépasse la taille maximale de 10 Mo.")
    try:
        with Image.open(BytesIO(raw)) as original:
            if original.format not in FORMATS:
                raise ImageInvalide("Format d’image non supporté (JPEG, PNG, WEBP ou BMP).")
            original.load()
            im = ImageOps.exif_transpose(original).convert("RGB")
    except ImageInvalide:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageInvalide("Le fichier n’est pas une image valide ou il est corrompu.") from exc
    resized = im.resize(tuple(taille), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0
