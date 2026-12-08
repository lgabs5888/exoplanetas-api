"""Borra la base de datos para que el sistema empiece vacío.

Uso:  python scripts/reiniciar_bd.py        (pide confirmación)
      python scripts/reiniciar_bd.py --si   (sin preguntar)

Detén la API antes de ejecutarlo. Al volver a iniciarla, se crea la base vacía con db/schema.sql.
"""
import argparse
import pathlib
import sys

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from app import config  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Borra la base de datos para empezar vacía.")
    p.add_argument("--si", action="store_true", help="no pedir confirmación")
    a = p.parse_args()

    archivos = [pathlib.Path(f"{config.DB_PATH}{sufijo}") for sufijo in ("", "-wal", "-shm", "-journal")]
    existentes = [f for f in archivos if f.exists()]
    if not existentes:
        print(f"No hay base de datos en {config.DB_PATH}: ya está vacía.")
        return
    if not a.si:
        respuesta = input(f"Se borrará {config.DB_PATH} con todas las cargas, predicciones y modelos. ¿Continuar? [s/N] ")
        if respuesta.strip().lower() not in ("s", "si", "sí"):
            print("Cancelado.")
            return
    try:
        for f in existentes:
            f.unlink()
    except PermissionError:
        sys.exit("No se pudo borrar la base: detén la API y vuelve a intentarlo.")
    print(f"Base de datos borrada: {config.DB_PATH}. Al iniciar la API se crea vacía.")


if __name__ == "__main__":
    main()
