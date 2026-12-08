"""Servicio de IA: detección de exoplanetas a partir de curvas de luz de Kepler.

Documentación interactiva (Swagger): http://localhost:8000/docs
"""
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import config, datos, db, modelo
from .preprocesamiento import N_MEDICIONES


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    db.iniciar()
    yield


DESCRIPCION = """
API REST que predice si una estrella tiene un **exoplaneta** a partir de su curva de luz
(3.197 mediciones de brillo del telescopio Kepler de la NASA).

La base de datos empieza vacía y **toda la información se guarda en ella**: las filas de los CSV cargados,
las predicciones y los modelos entrenados. No se trabaja con archivos.

Flujo de uso:

1. **Datos:** cargar un CSV con `LABEL` (`POST /datos/cargas`). Cada fila se valida: las inválidas y las
   duplicadas no se cargan, y la respuesta dice cuántas hubo de cada tipo.
2. **Entrenamiento:** entrenar una versión (`POST /modelo/entrenar`) con las filas cargadas y las
   predicciones validadas por una persona.
3. **Modelo:** revisar las métricas y su evolución por versión (`GET /modelo/metricas`).
4. **Predicciones:** predecir estrellas nuevas (`POST /predicciones` o `POST /predicciones/archivo`).
5. **Validación humana:** ingresar a mano el valor real de cada predicción (`PUT /predicciones/{id}/resultado-real`).
6. Cargar más datos y reentrenar.
"""

TAGS = [
    {"name": "Datos", "description": "Carga de archivos CSV validados fila por fila y resumen de la base."},
    {"name": "Predicciones", "description": "Clasificación de curvas de luz e historial."},
    {"name": "Validación humana", "description": "Una persona ingresa el valor real de cada predicción."},
    {"name": "Entrenamiento", "description": "Entrenamiento del modelo con los datos de la base."},
    {"name": "Modelo", "description": "Métricas de rendimiento y versiones del modelo."},
    {"name": "Sistema", "description": "Estado del servicio."},
]

app = FastAPI(title="Exoplanetas IA - Servicio de predicción", version="2.0.0",
              description=DESCRIPCION, openapi_tags=TAGS, lifespan=ciclo_de_vida)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGENES, allow_methods=["*"], allow_headers=["*"])

SIN_MODELO = "Primero carga datos y entrena el modelo."


# ---------------------------------------------------------------- esquemas
class CurvaDeLuz(BaseModel):
    flux: List[float] = Field(..., min_length=N_MEDICIONES, max_length=N_MEDICIONES,
                              description=f"Las {N_MEDICIONES} mediciones de brillo (FLUX.1 a FLUX.{N_MEDICIONES}), en orden.")
    identificador: Optional[str] = Field(None, max_length=100, description="Nombre opcional de la estrella.")


class ResultadoPrediccion(BaseModel):
    id: int
    identificador: Optional[str]
    probabilidad: float = Field(..., description="Probabilidad de que la estrella tenga un exoplaneta (0 a 1).")
    resultado_ia: int = Field(..., description="Lo que generó la IA: 1 = con planeta, 0 = sin planeta.")
    resultado: str
    umbral: float
    modelo_version: str
    resultado_real: Optional[int] = Field(None, description="Valor real; vacío hasta que una persona lo valida.")


class ResultadoLote(BaseModel):
    total: int = Field(..., description="Filas enviadas en el archivo.")
    predichas: int = Field(..., description="Filas válidas que se predijeron y registraron.")
    invalidas: int = Field(..., description="Filas que no se predijeron por tener valores inválidos.")
    motivos_invalidas: List[str]
    con_planeta: int
    resultados: List[ResultadoPrediccion]


class ValidacionHumana(BaseModel):
    resultado_real: Optional[Literal[0, 1]] = Field(
        ..., description="Valor real que ingresa una persona: 1 = con planeta, 0 = sin planeta, null = quitar la validación.")


class FilaHistorial(BaseModel):
    id: int
    origen: str
    carga_id: Optional[int]
    modelo_id: Optional[int]
    modelo_version: Optional[str]
    identificador: Optional[str]
    probabilidad: Optional[float]
    resultado_ia: Optional[int]
    resultado_real: Optional[int]
    validado_en: Optional[str]
    creado_en: str


class FilaDetalle(FilaHistorial):
    flujo: List[float] = Field(..., description="Las 3.197 mediciones de brillo de la estrella.")


class PaginaHistorial(BaseModel):
    total: int
    limite: int
    desplazamiento: int
    items: List[FilaHistorial]


class VersionModelo(BaseModel):
    id: int
    version: str
    algoritmo: str
    estado: str
    activo: bool
    umbral: Optional[float]
    hiperparametros: dict
    metricas: Optional[dict]
    filas_entrenamiento: Optional[int]
    filas_carga: Optional[int]
    filas_validadas: Optional[int]
    positivos: Optional[int]
    mensaje_error: Optional[str]
    creado_en: str
    finalizado_en: Optional[str]


class ResultadoCarga(BaseModel):
    carga_id: int
    nombre_archivo: str
    filas_enviadas: int
    filas_cargadas: int = Field(..., description="Filas nuevas registradas en la tabla predicciones.")
    filas_duplicadas: int = Field(..., description="Ya estaban en la base o se repetían en el mismo archivo.")
    filas_invalidas: int = Field(..., description="Valores vacíos, no numéricos o infinitos, o LABEL distinto de 1 y 2.")
    motivos_invalidas: List[str] = Field(..., description=f"Motivo de las primeras {config.MAX_MOTIVOS} filas inválidas.")
    mensaje: str


class Carga(BaseModel):
    id: int
    nombre_archivo: str
    filas_enviadas: int
    filas_cargadas: int
    filas_duplicadas: int
    filas_invalidas: int
    cargado_en: str


class ResumenDatos(BaseModel):
    filas_carga: int = Field(..., description="Filas que vienen de archivos cargados.")
    predicciones: int = Field(..., description="Filas generadas por la IA.")
    predicciones_validadas: int = Field(..., description="Predicciones con valor real ingresado por una persona.")
    predicciones_pendientes: int
    filas_para_entrenar: int = Field(..., description="Cargas + predicciones validadas, sin estrellas repetidas.")
    positivos_para_entrenar: int = Field(..., description="Estrellas con planeta entre las filas para entrenar.")
    filas_para_entrenar_de_carga: int
    filas_para_entrenar_validadas: int
    hay_modelo_activo: bool
    modelo_activo: Optional[str]
    entrenamiento_en_curso: bool


class SolicitudEntrenamiento(BaseModel):
    activar: bool = Field(True, description="Si es verdadero, la nueva versión pasa a ser la activa al terminar. "
                                            "La primera versión se activa siempre.")


class RespuestaEntrenamiento(BaseModel):
    modelo_id: int
    version: str
    estado: str
    filas_entrenamiento: int
    filas_carga: int
    filas_validadas: int
    positivos: int
    mensaje: str


# ---------------------------------------------------------------- utilidades
def _texto(pred: int) -> str:
    return "Con planeta" if pred == 1 else "Sin planeta"


def _clasificar_y_guardar(X, ids):
    """Predice con el modelo activo y registra una fila nueva por estrella (resultado_real vacío)."""
    try:
        activo, prob, pred = modelo.predecir(X)
    except modelo.SinModelo:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, SIN_MODELO)
    salida = []
    with db.conectar() as con:
        for i in range(len(X)):
            blob = db.flujo_a_blob(X[i])
            cur = con.execute(
                "INSERT INTO predicciones (origen, modelo_id, identificador, flujo, huella, probabilidad, resultado_ia)"
                " VALUES ('prediccion', ?, ?, ?, ?, ?, ?)",
                (activo["id"], ids[i], blob, db.huella(blob), float(prob[i]), int(pred[i])))
            salida.append(ResultadoPrediccion(id=cur.lastrowid, identificador=ids[i], probabilidad=float(prob[i]),
                                              resultado_ia=int(pred[i]), resultado=_texto(int(pred[i])),
                                              umbral=activo["umbral"], modelo_version=activo["version"]))
    return salida


SELECT_HISTORIAL = ("SELECT p.id, p.origen, p.carga_id, p.modelo_id, m.version AS modelo_version, p.identificador,"
                    " p.probabilidad, p.resultado_ia, p.resultado_real, p.validado_en, p.creado_en"
                    " FROM predicciones p LEFT JOIN modelos m ON m.id = p.modelo_id")


def _version_dict(fila):
    d = db.fila_a_dict(fila, ("hiperparametros", "metricas"))
    d["activo"] = bool(d["activo"])
    return VersionModelo(**d)


# ---------------------------------------------------------------- endpoints
@app.get("/salud", tags=["Sistema"], summary="Estado del servicio y versión activa del modelo")
def salud():
    """Indica si el servicio responde y qué versión del modelo está activa (vacío si todavía no hay)."""
    activo = modelo.modelo_activo()
    return {"estado": "ok", "modelo_activo": activo["version"] if activo else None}


@app.post("/datos/cargas", response_model=ResultadoCarga, status_code=201, tags=["Datos"],
          summary="Cargar un CSV con estrellas etiquetadas")
def cargar_datos(archivo: UploadFile = File(..., description="CSV con LABEL (1 = sin planeta, 2 = con planeta) y FLUX.1 a FLUX.3197.")):
    """Valida el archivo fila por fila y lo compara con la base:

    * fila **inválida** (FLUX vacío, no numérico o infinito, o LABEL distinto de 1 y 2): no se carga;
    * fila **duplicada** (ya está en la base o se repite en el mismo archivo): no se carga;
    * fila **nueva**: se registra en `predicciones` con `origen = 'carga'` y su valor en `resultado_real`.

    El archivo no se guarda en disco: solo sus filas, en la base de datos. Si el archivo completo no sirve
    (no es un CSV, no tiene filas, faltan columnas FLUX o LABEL), responde 422 y no registra nada."""
    try:
        lectura = modelo.leer_filas(archivo.file, con_etiqueta=True)
    except modelo.ErrorDatos as e:
        raise HTTPException(422, str(e))
    return datos.registrar_carga(archivo.filename, lectura)


@app.get("/datos/cargas", response_model=List[Carga], tags=["Datos"], summary="Listar las cargas realizadas")
def listar_cargas():
    """Resumen de cada archivo cargado, de la carga más reciente a la más antigua."""
    return datos.listar_cargas()


@app.get("/datos/resumen", response_model=ResumenDatos, tags=["Datos"], summary="Resumen de la base de datos")
def resumen_datos():
    """Cuántas filas hay de cargas y de predicciones, cuántas validó una persona y con cuántas se entrenaría."""
    return datos.resumen()


@app.post("/predicciones", response_model=ResultadoPrediccion, tags=["Predicciones"],
          summary="Clasificar una curva de luz (JSON)")
def predecir(curva: CurvaDeLuz):
    """Envía las 3.197 mediciones de brillo de una estrella y devuelve si tiene un exoplaneta.
    Se registra una fila nueva con `resultado_ia` lleno y `resultado_real` vacío."""
    X = np.asarray(curva.flux, dtype=np.float64)[None, :]
    if not np.isfinite(X).all():
        raise HTTPException(422, "La curva contiene valores no numéricos o infinitos.")
    return _clasificar_y_guardar(X, [curva.identificador])[0]


@app.post("/predicciones/archivo", response_model=ResultadoLote, tags=["Predicciones"],
          summary="Clasificar varias curvas desde un CSV")
def predecir_archivo(archivo: UploadFile = File(..., description="CSV con columnas FLUX.1 a FLUX.3197 (LABEL se ignora).")):
    """Valida cada fila y registra una predicción por cada estrella válida, con `resultado_ia` lleno y
    `resultado_real` vacío. Las filas inválidas no se predicen y se informan con su motivo.
    Si el archivo trae la columna LABEL, se ignora: el valor real solo lo ingresa una persona.
    Máximo 1000 filas por archivo (`MAX_FILAS_PREDICCION`)."""
    if modelo.modelo_activo() is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, SIN_MODELO)
    try:
        lectura = modelo.leer_filas(archivo.file, con_etiqueta=False)
    except modelo.ErrorDatos as e:
        raise HTTPException(422, str(e))
    if lectura["total"] > config.MAX_FILAS_PREDICCION:
        raise HTTPException(413, f"Máximo {config.MAX_FILAS_PREDICCION} filas por archivo; llegaron {lectura['total']}.")
    base = datos.nombre_base(archivo.filename)
    res = _clasificar_y_guardar(lectura["X"], [f"{base} - fila {n}" for n in lectura["numeros"]]) if lectura["numeros"] else []
    return ResultadoLote(total=lectura["total"], predichas=len(res), invalidas=lectura["invalidas"],
                         motivos_invalidas=lectura["motivos"], con_planeta=sum(r.resultado_ia for r in res),
                         resultados=res)


@app.get("/predicciones", response_model=PaginaHistorial, tags=["Predicciones"],
         summary="Historial de la tabla predicciones")
def historial(origen: Optional[Literal["carga", "prediccion"]] = Query(None, description="Solo filas cargadas o solo predicciones."),
              estado: Optional[Literal["pendiente", "validada"]] = Query(
                  None, description="Solo predicciones sin valor real (pendiente) o con valor real (validada)."),
              limite: int = Query(20, ge=1, le=200), desplazamiento: int = Query(0, ge=0)):
    """Lista las filas de la tabla `predicciones`, de la más reciente a la más antigua, sin el flujo.
    Cada fila trae `resultado_ia` (lo que generó la IA) y `resultado_real` (el valor real) y la versión
    del modelo que la predijo. El filtro `estado` se aplica a las predicciones."""
    condiciones, parametros = [], []
    if origen:
        condiciones.append("p.origen = ?")
        parametros.append(origen)
    if estado:
        condiciones.append("p.origen = 'prediccion'")
        condiciones.append("p.resultado_real IS NULL" if estado == "pendiente" else "p.resultado_real IS NOT NULL")
    where = f" WHERE {' AND '.join(condiciones)}" if condiciones else ""
    with db.conectar() as con:
        total = con.execute(f"SELECT COUNT(*) FROM predicciones p{where}", parametros).fetchone()[0]
        filas = con.execute(f"{SELECT_HISTORIAL}{where} ORDER BY p.id DESC LIMIT ? OFFSET ?",
                            (*parametros, limite, desplazamiento)).fetchall()
    return PaginaHistorial(total=total, limite=limite, desplazamiento=desplazamiento,
                           items=[FilaHistorial(**dict(f)) for f in filas])


@app.get("/predicciones/{prediccion_id}", response_model=FilaDetalle, tags=["Predicciones"],
         summary="Detalle de una fila, con los 3.197 valores del flujo")
def detalle_prediccion(prediccion_id: int):
    """Devuelve una fila de la tabla `predicciones` (cargada o predicha) con las 3.197 mediciones de brillo
    guardadas, además de `resultado_ia` y `resultado_real`."""
    with db.conectar() as con:
        fila = con.execute(f"{SELECT_HISTORIAL} WHERE p.id = ?", (prediccion_id,)).fetchone()
        blob = con.execute("SELECT flujo FROM predicciones WHERE id = ?", (prediccion_id,)).fetchone()
    if fila is None:
        raise HTTPException(404, "Fila no encontrada.")
    return FilaDetalle(**dict(fila), flujo=db.blob_a_flujo(blob["flujo"]).astype(float).tolist())


@app.put("/predicciones/{prediccion_id}/resultado-real", response_model=FilaHistorial, tags=["Validación humana"],
         summary="Ingresar a mano el valor real de una predicción")
def validar_prediccion(prediccion_id: int, validacion: ValidacionHumana):
    """Una persona indica si la estrella realmente tiene planeta (`1`) o no (`0`). No es obligatorio.
    Con `null` se borra la validación. Las predicciones validadas se usan en el siguiente entrenamiento.
    Solo se aplica a filas con `origen = 'prediccion'`: las filas cargadas ya traen su valor real."""
    with db.conectar() as con:
        fila = con.execute("SELECT origen FROM predicciones WHERE id = ?", (prediccion_id,)).fetchone()
        if fila is None:
            raise HTTPException(404, "Predicción no encontrada.")
        if fila["origen"] != "prediccion":
            raise HTTPException(409, "Las filas cargadas ya traen su valor real.")
        con.execute("UPDATE predicciones SET resultado_real = ?,"
                    " validado_en = CASE WHEN ? IS NULL THEN NULL ELSE datetime('now') END WHERE id = ?",
                    (validacion.resultado_real, validacion.resultado_real, prediccion_id))
        fila = con.execute(f"{SELECT_HISTORIAL} WHERE p.id = ?", (prediccion_id,)).fetchone()
    return FilaHistorial(**dict(fila))


@app.post("/modelo/entrenar", response_model=RespuestaEntrenamiento, status_code=202, tags=["Entrenamiento"],
          summary="Entrenar una nueva versión del modelo")
def entrenar(solicitud: Optional[SolicitudEntrenamiento] = None):
    """Entrena una nueva versión (`v1`, `v2`, ...) en segundo plano con las filas que tienen valor real:
    las cargadas más las predicciones validadas por una persona, sin estrellas repetidas.
    Nunca usa lo que generó la IA sin validar.

    Usa los hiperparámetros del notebook 03, `scale_pos_weight` = negativos / positivos, validación cruzada
    estratificada de 5 pliegues para las métricas y el umbral que maximiza F1, y entrena el modelo final con
    todas las filas. Consulta el avance con `GET /modelo/versiones/{modelo_id}`.

    Responde 422 si hay menos de 5 estrellas con planeta o menos de 5 sin planeta, y 409 si ya hay un
    entrenamiento en curso."""
    activar = True if solicitud is None else solicitud.activar
    try:
        r = modelo.iniciar_entrenamiento(activar)
    except modelo.EntrenamientoEnCurso as e:
        raise HTTPException(409, str(e))
    except modelo.ErrorDatos as e:
        raise HTTPException(422, str(e))
    return RespuestaEntrenamiento(**r, mensaje=f"Entrenamiento de {r['version']} iniciado con "
                                  f"{r['filas_entrenamiento']} filas. Consulta GET /modelo/versiones/{r['modelo_id']}.")


@app.get("/modelo/metricas", tags=["Modelo"], summary="Métricas del modelo activo y evolución por versión")
def metricas():
    """Devuelve:

    * las métricas de validación cruzada del modelo activo y las filas con que se entrenó;
    * `monitoreo`: `resultado_ia` frente a `resultado_real` en las predicciones del modelo activo que una
      persona validó (vp, fp, fn, vn);
    * `evolucion`: cada versión lista, en orden, con su AP, recall, precisión, F1, umbral y filas usadas,
      para ver cómo varían las métricas de una versión a otra."""
    activo = modelo.modelo_activo()
    if activo is None:
        raise HTTPException(503, SIN_MODELO)
    with db.conectar() as con:
        filas = con.execute("SELECT resultado_ia, resultado_real FROM predicciones WHERE origen = 'prediccion'"
                            " AND modelo_id = ? AND resultado_real IS NOT NULL", (activo["id"],)).fetchall()
        listas = con.execute("SELECT id, version, activo, umbral, metricas, filas_entrenamiento, filas_carga,"
                             " filas_validadas, positivos, finalizado_en FROM modelos WHERE estado = 'listo'"
                             " ORDER BY id").fetchall()
    monitoreo = None
    if filas:
        y = np.array([f["resultado_real"] for f in filas]); p = np.array([f["resultado_ia"] for f in filas])
        vp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
        fn, vn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
        monitoreo = {"predicciones_validadas": len(filas), "vp": vp, "fp": fp, "fn": fn, "vn": vn,
                     "aciertos": vp + vn,
                     "recall": vp / (vp + fn) if vp + fn else None,
                     "precision": vp / (vp + fp) if vp + fp else None}
    evolucion = []
    for f in listas:
        cv = (db.fila_a_dict(f, ("metricas",))["metricas"] or {}).get("validacion_cruzada", {})
        evolucion.append({"id": f["id"], "version": f["version"], "activo": bool(f["activo"]),
                          "ap": cv.get("ap"), "recall": cv.get("recall"), "precision": cv.get("precision"),
                          "f1": cv.get("f1"), "umbral": f["umbral"], "filas_entrenamiento": f["filas_entrenamiento"],
                          "filas_carga": f["filas_carga"], "filas_validadas": f["filas_validadas"],
                          "positivos": f["positivos"], "finalizado_en": f["finalizado_en"]})
    return {"version": activo["version"], "algoritmo": activo["algoritmo"], "umbral": activo["umbral"],
            "hiperparametros": activo["hiperparametros"], "metricas": activo["metricas"],
            "filas_entrenamiento": activo["filas_entrenamiento"], "filas_carga": activo["filas_carga"],
            "filas_validadas": activo["filas_validadas"], "positivos": activo["positivos"],
            "monitoreo": monitoreo, "evolucion": evolucion}


@app.get("/modelo/versiones", response_model=List[VersionModelo], tags=["Modelo"],
         summary="Listar versiones del modelo")
def versiones():
    """Todas las versiones, de la más reciente a la más antigua. No incluye el modelo guardado (BLOB)."""
    with db.conectar() as con:
        filas = con.execute(f"SELECT {modelo.COLUMNAS_MODELO} FROM modelos ORDER BY id DESC").fetchall()
    return [_version_dict(f) for f in filas]


@app.get("/modelo/versiones/{modelo_id}", response_model=VersionModelo, tags=["Modelo"],
         summary="Estado de una versión (sirve para seguir un entrenamiento)")
def version(modelo_id: int):
    """Estado de una versión: `entrenando`, `listo` o `error`, con sus métricas y filas usadas al terminar.
    La interfaz lo consulta cada pocos segundos mientras entrena. No incluye el modelo guardado (BLOB)."""
    with db.conectar() as con:
        fila = con.execute(f"SELECT {modelo.COLUMNAS_MODELO} FROM modelos WHERE id = ?", (modelo_id,)).fetchone()
    if fila is None:
        raise HTTPException(404, "Versión no encontrada.")
    return _version_dict(fila)


@app.put("/modelo/versiones/{modelo_id}/activar", response_model=VersionModelo, tags=["Modelo"],
         summary="Activar una versión del modelo")
def activar(modelo_id: int):
    """Hace activa la versión indicada (por ejemplo, para volver a una anterior). Debe estar en estado `listo`."""
    with db.conectar() as con:
        fila = con.execute("SELECT estado FROM modelos WHERE id = ?", (modelo_id,)).fetchone()
        if fila is None:
            raise HTTPException(404, "Versión no encontrada.")
        if fila["estado"] != "listo":
            raise HTTPException(409, "Solo se puede activar una versión en estado 'listo'.")
        con.execute("UPDATE modelos SET activo = 0 WHERE activo = 1")
        con.execute("UPDATE modelos SET activo = 1 WHERE id = ?", (modelo_id,))
        fila = con.execute(f"SELECT {modelo.COLUMNAS_MODELO} FROM modelos WHERE id = ?", (modelo_id,)).fetchone()
    return _version_dict(fila)
