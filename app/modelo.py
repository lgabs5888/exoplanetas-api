"""Lectura de datos, modelo activo y predicción. El modelo se guarda dentro de la base (BLOB)."""
import io

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from . import config, db
from .preprocesamiento import N_MEDICIONES, espectro_fourier, limpiar_curvas

COLUMNAS_FLUX = [f"FLUX.{i}" for i in range(1, N_MEDICIONES + 1)]
_cache = {"id": None, "modelo": None}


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
