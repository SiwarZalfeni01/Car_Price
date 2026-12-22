"""Checks applied to uploaded images (format, size, integrity)."""
from __future__ import annotations

import io

from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE = 32


class InvalidImage(ValueError):
    pass


def read_image(data: bytes) -> Image.Image:
    if not data:
        raise InvalidImage("Fichier image vide.")
    if len(data) > MAX_BYTES:
        raise InvalidImage("Image trop volumineuse (10 Mo maximum).")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise InvalidImage("Le fichier n'est pas une image valide.") from None
    if fmt not in ALLOWED_FORMATS:
        raise InvalidImage(f"Format {fmt} non supporté (JPEG, PNG ou WEBP).")
    if min(img.size) < MIN_SIDE:
        raise InvalidImage(f"Image trop petite (minimum {MIN_SIDE} px de côté).")
    return img.convert("RGB")
