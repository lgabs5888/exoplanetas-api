"""Lectura de datos, entrenamiento, modelo activo y predicción. El modelo se guarda dentro de la base (BLOB)."""
import io
import json
import threading
import traceback

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from . import config, datos, db
from .preprocesamiento import N_MEDICIONES, espectro_fourier, limpiar_curvas

COLUMNAS_FLUX = [f"FLUX.{i}" for i in range(1, N_MEDICIONES + 1)]
_cache = {"id": None, "modelo": None}
_lock_entrenamiento = threading.Lock()


class ErrorDatos(ValueError):
    """Datos de entrada con formato inválido."""


# ---------------------------------------------------------------- lectura de datos
def leer_csv(contenido: bytes, requiere_etiqueta=False):
    """Lee un CSV con el formato de Kepler: columnas FLUX.1 ... FLUX.3197 y, opcionalmente, LABEL.

    Devuelve (X, y o None). LABEL se recodifica: 2 -> 1 (con planeta), 1 -> 0.
    """
    try:
        df = pd.read_csv(io.BytesIO(contenido))
    except Exception as e:  # noqa: BLE001
        raise ErrorDatos(f"No se pudo leer el CSV: {e}")
    if df.empty:
        raise ErrorDatos("El CSV no tiene filas.")
    faltan = [c for c in COLUMNAS_FLUX if c not in df.columns]
    if faltan:
        raise ErrorDatos(f"Faltan {len(faltan)} columnas de flujo (por ejemplo {faltan[0]}). "
                         f"Se esperan FLUX.1 a FLUX.{N_MEDICIONES}.")
    X = df[COLUMNAS_FLUX].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ErrorDatos("Hay valores vacíos o no numéricos en las columnas de flujo.")
    y = None
    if "LABEL" in df.columns:
        if not set(df["LABEL"].unique()) <= {1, 2}:
            raise ErrorDatos("La columna LABEL solo puede tener los valores 1 (sin planeta) o 2 (con planeta).")
        y = (df["LABEL"].to_numpy() == 2).astype(int)
    elif requiere_etiqueta:
        raise ErrorDatos("El archivo necesita la columna LABEL.")
    return X, y


TAM_BLOQUE = 500   # filas que se validan a la vez, para no llenar la memoria con archivos grandes


def leer_filas(archivo, con_etiqueta: bool):
    """Lee un CSV de Kepler y valida cada fila por separado.

    `archivo` puede ser un objeto de archivo o bytes. Se lee con todo como texto y cada columna
    FLUX se convierte con `pd.to_numeric(errors="coerce")`. Una fila es inválida si algún FLUX está
    vacío, no es un número o es infinito, o (solo si `con_etiqueta`) si LABEL no es 1 ni 2.
    En las predicciones (`con_etiqueta=False`) la columna LABEL se ignora.

    Lanza ErrorDatos si el archivo completo no sirve (no es un CSV, no tiene filas o le faltan columnas).
    Devuelve un dict con: total, numeros (número de fila de cada fila válida), X (float32),
    y (0/1, solo con etiqueta), invalidas y motivos (los primeros MAX_MOTIVOS).
    """
    if isinstance(archivo, (bytes, bytearray)):
        archivo = io.BytesIO(archivo)
    try:
        lector = pd.read_csv(archivo, dtype=str, keep_default_na=False, chunksize=TAM_BLOQUE)
        bloque = next(lector, None)
    except pd.errors.EmptyDataError:
        raise ErrorDatos("El archivo está vacío.")
    except Exception as e:  # noqa: BLE001
        raise ErrorDatos(f"No es un CSV legible: {e}")
    if bloque is None or bloque.empty:
        raise ErrorDatos("El CSV no tiene filas.")
    bloque.columns = bloque.columns.str.strip()
    faltan = [c for c in COLUMNAS_FLUX if c not in bloque.columns]
    if faltan:
        raise ErrorDatos(f"Faltan {len(faltan)} columnas de flujo (por ejemplo {faltan[0]}). "
                         f"Se esperan FLUX.1 a FLUX.{N_MEDICIONES}.")
    if con_etiqueta and "LABEL" not in bloque.columns:
        raise ErrorDatos("Falta la columna LABEL: en una carga cada fila debe traer su valor real (1 o 2).")

    res = {"total": 0, "numeros": [], "X": [], "y": [], "invalidas": 0, "motivos": []}
    try:
        while bloque is not None:
            bloque.columns = bloque.columns.str.strip()
            _validar_bloque(bloque, con_etiqueta, res)
            bloque = next(lector, None)
    except ErrorDatos:
        raise
    except Exception as e:  # noqa: BLE001
        raise ErrorDatos(f"No es un CSV legible: {e}")
    res["X"] = np.vstack(res["X"]) if res["X"] else np.empty((0, N_MEDICIONES), dtype=np.float32)
    res["y"] = np.asarray(res["y"], dtype=int) if con_etiqueta else None
    return res


def _validar_bloque(bloque, con_etiqueta, res):
    inicio = res["total"]
    res["total"] += len(bloque)
    crudo = bloque[COLUMNAS_FLUX].fillna("")
    X = crudo.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    malas = ~np.isfinite(X)
    if con_etiqueta:
        etiqueta = pd.to_numeric(bloque["LABEL"].fillna("").str.strip(), errors="coerce").to_numpy()
        etiqueta_ok = np.isin(etiqueta, (1, 2))
    validas = []
    for i in range(len(bloque)):
        motivo = None
        if con_etiqueta and not etiqueta_ok[i]:
            motivo = "LABEL debe ser 1 o 2"
        elif malas[i].any():
            j = int(np.argmax(malas[i]))
            if str(crudo.iat[i, j]).strip() == "":
                motivo = f"{COLUMNAS_FLUX[j]} está vacío"
            elif np.isinf(X[i, j]):
                motivo = f"{COLUMNAS_FLUX[j]} es infinito"
            else:
                motivo = f"{COLUMNAS_FLUX[j]} no es un número"
        if motivo is None:
            validas.append(i)
            continue
        res["invalidas"] += 1
        if len(res["motivos"]) < config.MAX_MOTIVOS:
            res["motivos"].append(f"Fila {inicio + i + 1}: {motivo}")
    if validas:
        res["numeros"].extend(inicio + i + 1 for i in validas)
        res["X"].append(X[validas].astype(np.float32))
        if con_etiqueta:
            res["y"].extend((etiqueta[validas] == 2).astype(int).tolist())   # 2 -> 1 (con planeta), 1 -> 0


def caracteristicas(X, sigma=config.SIGMA, ventana=config.VENTANA):
    return espectro_fourier(limpiar_curvas(X, ventana=ventana, sigma=sigma))


# ---------------------------------------------------------------- modelo en la base de datos
def modelo_a_blob(modelo: XGBClassifier) -> bytes:
    """Modelo XGBoost en formato UBJ, listo para guardarlo en modelos.modelo."""
    return bytes(modelo.get_booster().save_raw("ubj"))


def blob_a_modelo(blob: bytes) -> XGBClassifier:
    m = XGBClassifier()
    m.load_model(bytearray(blob))
    return m


COLUMNAS_MODELO = ("id, version, algoritmo, hiperparametros, umbral, metricas, filas_entrenamiento, filas_carga,"
                   " filas_validadas, positivos, estado, activo, mensaje_error, creado_en, finalizado_en")


def modelo_activo():
    """Datos de la versión activa, sin el BLOB del modelo. None si todavía no hay modelo."""
    with db.conectar() as con:
        fila = con.execute(f"SELECT {COLUMNAS_MODELO} FROM modelos WHERE activo = 1").fetchone()
    return db.fila_a_dict(fila, ("hiperparametros", "metricas"))


def _xgb_activo(modelo):
    """Carga desde la base (y guarda en memoria) el modelo XGBoost de la versión activa."""
    if _cache["id"] != modelo["id"]:
        with db.conectar() as con:
            blob = con.execute("SELECT modelo FROM modelos WHERE id = ?", (modelo["id"],)).fetchone()["modelo"]
        _cache["modelo"] = blob_a_modelo(blob)
        _cache["id"] = modelo["id"]
    return _cache["modelo"]


class SinModelo(RuntimeError):
    """Todavía no hay un modelo activo."""


def predecir(X):
    """Clasifica las curvas X con el modelo activo. Devuelve (modelo, probabilidades, resultados)."""
    modelo = modelo_activo()
    if modelo is None:
        raise SinModelo("Primero carga datos y entrena el modelo.")
    hp = modelo["hiperparametros"]
    F = caracteristicas(np.asarray(X, dtype=np.float32), sigma=hp.get("sigma", config.SIGMA),
                        ventana=hp.get("ventana", config.VENTANA))
    prob = _xgb_activo(modelo).predict_proba(F)[:, 1]
    return modelo, prob, (prob >= modelo["umbral"]).astype(int)


# ---------------------------------------------------------------- entrenamiento
def metricas_en_umbral(y, prob, umbral):
    pred = (prob >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"umbral": float(umbral), "recall": float(recall_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "matriz_confusion": {"vn": int(tn), "fp": int(fp), "fn": int(fn), "vp": int(tp)}}


def entrenar(X, y):
    """Valida con CV estratificada, elige el umbral que maximiza F1 y entrena con todas las filas.

    Devuelve (modelo, umbral, metricas, hiperparametros usados)."""
    F = caracteristicas(X)
    peso = float((y == 0).sum() / y.sum())
    hp = {**config.HIPERPARAMETROS, "scale_pos_weight": peso}

    def nuevo():
        return XGBClassifier(**hp, eval_metric="aucpr", n_jobs=-1, random_state=config.SEMILLA)

    oof = np.zeros(len(y))
    cv = StratifiedKFold(config.PLIEGUES, shuffle=True, random_state=config.SEMILLA)
    for tr, va in cv.split(F, y):
        oof[va] = nuevo().fit(F[tr], y[tr]).predict_proba(F[va])[:, 1]
    prec, rec, umb = precision_recall_curve(y, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    umbral = float(umb[int(np.argmax(f1s))])
    metricas = {"validacion_cruzada": {"ap": float(average_precision_score(y, oof)),
                                       **metricas_en_umbral(y, oof, umbral),
                                       "estrellas": int(len(y)), "con_planeta": int(y.sum())}}
    final = nuevo().fit(F, y)
    hp_guardados = {**hp, "sigma": config.SIGMA, "ventana": config.VENTANA,
                    "pliegues": config.PLIEGUES, "semilla": config.SEMILLA}
    return final, umbral, metricas, hp_guardados


class EntrenamientoEnCurso(RuntimeError):
    """Ya hay un entrenamiento corriendo."""


def filas_para_entrenar():
    """Filas con valor real: las cargadas más las predicciones validadas por una persona.

    Nunca incluye lo que generó la IA sin validar. No repite huellas y respeta el orden por id.
    Devuelve (X, y, filas de carga, filas validadas)."""
    with db.conectar() as con:
        filas = con.execute("SELECT origen, flujo, resultado_real " + datos.SQL_FILAS_PARA_ENTRENAR
                            + " ORDER BY id").fetchall()
    if not filas:
        return np.empty((0, N_MEDICIONES), dtype=np.float32), np.empty(0, dtype=int), 0, 0
    X = np.vstack([db.blob_a_flujo(f["flujo"]) for f in filas])
    y = np.array([f["resultado_real"] for f in filas], dtype=int)
    de_carga = sum(f["origen"] == "carga" for f in filas)
    return X, y, de_carga, len(filas) - de_carga


def iniciar_entrenamiento(activar: bool):
    """Crea la versión (v1, v2, ...) en estado 'entrenando' y entrena en un hilo en segundo plano."""
    if not _lock_entrenamiento.acquire(blocking=False):
        raise EntrenamientoEnCurso("Ya hay un entrenamiento en curso. Espera a que termine.")
    try:
        X, y, de_carga, validadas = filas_para_entrenar()
        positivos, negativos = int(y.sum()), int(len(y) - y.sum())
        if positivos < config.PLIEGUES or negativos < config.PLIEGUES:
            raise ErrorDatos(f"Para entrenar se necesitan al menos {config.PLIEGUES} estrellas con planeta y "
                             f"{config.PLIEGUES} sin planeta; hay {positivos} con planeta y {negativos} sin planeta. "
                             "Carga más datos o valida predicciones.")
        hp = {**config.HIPERPARAMETROS, "sigma": config.SIGMA, "ventana": config.VENTANA,
              "pliegues": config.PLIEGUES, "semilla": config.SEMILLA}
        with db.conectar() as con:
            version = f"v{con.execute('SELECT COUNT(*) FROM modelos').fetchone()[0] + 1}"
            cur = con.execute(
                "INSERT INTO modelos (version, algoritmo, hiperparametros, estado, filas_entrenamiento, filas_carga,"
                " filas_validadas, positivos) VALUES (?, 'XGBoost', ?, 'entrenando', ?, ?, ?, ?)",
                (version, json.dumps(hp), len(y), de_carga, validadas, positivos))
            modelo_id = cur.lastrowid
    except Exception:
        _lock_entrenamiento.release()
        raise
    threading.Thread(target=_entrenar_en_segundo_plano, args=(modelo_id, X, y, activar), daemon=True).start()
    return {"modelo_id": modelo_id, "version": version, "estado": "entrenando", "filas_entrenamiento": len(y),
            "filas_carga": de_carga, "filas_validadas": validadas, "positivos": positivos}


def _entrenar_en_segundo_plano(modelo_id, X, y, activar):
    try:
        xgb, umbral, metricas, hp = entrenar(X, y)
        with db.conectar() as con:
            con.execute("UPDATE modelos SET estado = 'listo', umbral = ?, metricas = ?, hiperparametros = ?,"
                        " modelo = ?, finalizado_en = datetime('now') WHERE id = ?",
                        (umbral, json.dumps(metricas), json.dumps(hp), modelo_a_blob(xgb), modelo_id))
            hay_activo = con.execute("SELECT COUNT(*) FROM modelos WHERE activo = 1").fetchone()[0]
            if activar or not hay_activo:          # la primera versión se activa siempre
                con.execute("UPDATE modelos SET activo = 0 WHERE activo = 1")
                con.execute("UPDATE modelos SET activo = 1 WHERE id = ?", (modelo_id,))
    except Exception as e:  # noqa: BLE001  (el modelo activo no cambia)
        traceback.print_exc()
        with db.conectar() as con:
            con.execute("UPDATE modelos SET estado = 'error', mensaje_error = ?, finalizado_en = datetime('now')"
                        " WHERE id = ?", (str(e) or type(e).__name__, modelo_id))
    finally:
        _lock_entrenamiento.release()
