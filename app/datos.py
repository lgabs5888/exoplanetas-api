"""Cargas de datos desde la interfaz y resumen de lo que hay en la base."""
import threading

from . import db

_lock_carga = threading.Lock()   # dos cargas a la vez podrían registrar la misma estrella


def mensaje_carga(enviadas, cargadas, duplicadas, invalidas):
    return (f"Se enviaron {enviadas} filas para carga: se cargaron exitosamente {cargadas} filas; "
            f"{duplicadas} filas no fueron cargadas por duplicidad; {invalidas} filas eran inválidas.")


def nombre_base(nombre_archivo):
    return (nombre_archivo or "archivo").rsplit(".", 1)[0]


def registrar_carga(nombre_archivo, lectura):
    """Registra las filas válidas y nuevas de una carga, en una sola transacción.

    Una fila válida es duplicada si su huella ya está en la tabla predicciones (cualquier origen)
    o si ya apareció antes en el mismo archivo. Devuelve el resumen de la carga.
    """
    base = nombre_base(nombre_archivo)
    with _lock_carga, db.conectar() as con:
        vistas = {f[0] for f in con.execute("SELECT huella FROM predicciones")}
        nuevas, duplicadas = [], 0
        for numero, x, real in zip(lectura["numeros"], lectura["X"], lectura["y"]):
            blob = db.flujo_a_blob(x)
            huella = db.huella(blob)
            if huella in vistas:
                duplicadas += 1
                continue
            vistas.add(huella)
            nuevas.append((f"{base} - fila {numero}", blob, huella, int(real)))

        cur = con.execute(
            "INSERT INTO cargas (nombre_archivo, filas_enviadas, filas_cargadas, filas_duplicadas, filas_invalidas)"
            " VALUES (?, ?, ?, ?, ?)",
            (nombre_archivo or "archivo.csv", lectura["total"], len(nuevas), duplicadas, lectura["invalidas"]))
        carga_id = cur.lastrowid
        con.executemany(
            "INSERT INTO predicciones (origen, carga_id, identificador, flujo, huella, resultado_real)"
            " VALUES ('carga', ?, ?, ?, ?, ?)", [(carga_id, *fila) for fila in nuevas])
    return {"carga_id": carga_id, "nombre_archivo": nombre_archivo or "archivo.csv",
            "filas_enviadas": lectura["total"], "filas_cargadas": len(nuevas),
            "filas_duplicadas": duplicadas, "filas_invalidas": lectura["invalidas"],
            "motivos_invalidas": lectura["motivos"],
            "mensaje": mensaje_carga(lectura["total"], len(nuevas), duplicadas, lectura["invalidas"])}


def listar_cargas():
    with db.conectar() as con:
        return [dict(f) for f in con.execute("SELECT * FROM cargas ORDER BY id DESC")]


# Filas con valor real (cargas + predicciones validadas), sin repetir huellas: la primera por id
SQL_FILAS_PARA_ENTRENAR = ("FROM predicciones WHERE id IN (SELECT MIN(id) FROM predicciones"
                           " WHERE resultado_real IS NOT NULL GROUP BY huella)")


def resumen():
    with db.conectar() as con:
        c = con.execute(
            "SELECT COALESCE(SUM(origen = 'carga'), 0) AS filas_carga,"
            " COALESCE(SUM(origen = 'prediccion'), 0) AS predicciones,"
            " COALESCE(SUM(origen = 'prediccion' AND resultado_real IS NOT NULL), 0) AS predicciones_validadas"
            " FROM predicciones").fetchone()
        e = con.execute(
            "SELECT COUNT(*) AS filas, COALESCE(SUM(resultado_real), 0) AS positivos,"
            " COALESCE(SUM(origen = 'carga'), 0) AS de_carga, COALESCE(SUM(origen = 'prediccion'), 0) AS validadas "
            + SQL_FILAS_PARA_ENTRENAR).fetchone()
        activo = con.execute("SELECT version FROM modelos WHERE activo = 1").fetchone()
        entrenando = con.execute("SELECT COUNT(*) FROM modelos WHERE estado = 'entrenando'").fetchone()[0]
    return {"filas_carga": c["filas_carga"], "predicciones": c["predicciones"],
            "predicciones_validadas": c["predicciones_validadas"],
            "predicciones_pendientes": c["predicciones"] - c["predicciones_validadas"],
            "filas_para_entrenar": e["filas"], "positivos_para_entrenar": e["positivos"],
            "filas_para_entrenar_de_carga": e["de_carga"], "filas_para_entrenar_validadas": e["validadas"],
            "hay_modelo_activo": activo is not None, "modelo_activo": activo["version"] if activo else None,
            "entrenamiento_en_curso": entrenando > 0}
