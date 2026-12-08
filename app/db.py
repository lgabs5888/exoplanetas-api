"""Acceso a la base de datos SQLite.

Toda la información vive en la base: las filas cargadas, las predicciones y los modelos.
En la carpeta de almacenamiento solo queda el archivo de la base de datos.
"""
import hashlib
import json
import sqlite3
from contextlib import contextmanager

import numpy as np

from . import config


def iniciar():
    """Crea la carpeta de la base de datos y las tablas (ejecuta db/schema.sql)."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with conectar() as con:
        con.executescript(config.SCHEMA.read_text(encoding="utf-8"))
        # Si el servicio se apagó a mitad de un entrenamiento, esa versión no terminó
        con.execute("UPDATE modelos SET estado = 'error', finalizado_en = datetime('now'),"
                    " mensaje_error = 'El servicio se reinició durante el entrenamiento.'"
                    " WHERE estado = 'entrenando'")


@contextmanager
def conectar():
    """Abre una conexión. Todo lo que se hace dentro del bloque es una sola transacción."""
    con = sqlite3.connect(config.DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def fila_a_dict(fila, json_cols=()):
    if fila is None:
        return None
    d = dict(fila)
    for c in json_cols:
        if d.get(c) is not None:
            d[c] = json.loads(d[c])
    return d


# ---------------------------------------------------------------- flujo de una estrella
def flujo_a_blob(x) -> bytes:
    """Convierte las 3197 mediciones en bytes (float32) para guardarlas en predicciones.flujo."""
    return np.asarray(x, dtype=np.float32).tobytes()


def blob_a_flujo(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def huella(blob: bytes) -> str:
    """SHA-256 en hexadecimal de los bytes del flujo. Sirve para detectar estrellas repetidas."""
    return hashlib.sha256(blob).hexdigest()
