"""Rutas y parámetros del servicio. Las rutas se pueden cambiar con variables de entorno."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ALMACENAMIENTO = Path(os.environ.get("EXO_ALMACENAMIENTO", RAIZ / "almacenamiento"))
DB_PATH = Path(os.environ.get("EXO_DB", ALMACENAMIENTO / "exoplanetas.db"))
SCHEMA = RAIZ / "db" / "schema.sql"

CORS_ORIGENES = os.environ.get("EXO_CORS", "*").split(",")

# Hiperparámetros de XGBoost elegidos en el notebook 03 del repositorio exoplanetas-ia
HIPERPARAMETROS = {
    "n_estimators": 400,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.3,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
}
SIGMA = 2          # suavizado gaussiano de la curva
VENTANA = 101      # ventana de la mediana móvil que quita la tendencia
PLIEGUES = 5       # validación cruzada estratificada
SEMILLA = 42

MAX_FILAS_PREDICCION = 1000   # filas por archivo en POST /predicciones/archivo
MAX_MOTIVOS = 20              # motivos de filas inválidas que se devuelven
