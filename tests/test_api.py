"""Pruebas de la API. Usan una base de datos temporal (vacía al empezar) y curvas sintéticas."""
import io
import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

os.environ["EXO_ALMACENAMIENTO"] = tempfile.mkdtemp()
os.environ["EXO_DB"] = os.path.join(os.environ["EXO_ALMACENAMIENTO"], "prueba.db")

from fastapi.testclient import TestClient  # noqa: E402

from app import db, modelo  # noqa: E402
from app.main import app  # noqa: E402

N = 3197
COLUMNAS = [f"FLUX.{i}" for i in range(1, N + 1)]
rng = np.random.default_rng(0)


def curva(con_planeta):
    """Curva sintética: variación lenta + ruido y, si tiene planeta, tránsitos periódicos."""
    t = np.arange(N)
    x = 1000 + 20 * np.sin(t / 400) + rng.normal(0, 3, N)
    if con_planeta:
        x[(t % rng.integers(150, 400)) < 6] -= 60
    return np.round(x, 2)


def tabla(n_pos, n_neg, con_label=True):
    df = pd.DataFrame([curva(True) for _ in range(n_pos)] + [curva(False) for _ in range(n_neg)], columns=COLUMNAS)
    if con_label:
        df.insert(0, "LABEL", [2] * n_pos + [1] * n_neg)
    return df


def a_csv(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


def test_base_empieza_vacia(cliente):
    assert cliente.get("/salud").json()["modelo_activo"] is None
    assert cliente.get("/modelo/versiones").json() == []
    assert cliente.get("/predicciones").json()["total"] == 0
    assert cliente.get("/modelo/metricas").status_code == 503


def test_predecir_sin_modelo_da_503(cliente):
    r = cliente.post("/predicciones", json={"flux": curva(True).tolist()})
    assert r.status_code == 503 and r.json()["detail"] == "Primero carga datos y entrena el modelo."
    r = cliente.post("/predicciones/archivo", files={"archivo": ("p.csv", a_csv(tabla(1, 1, False)), "text/csv")})
    assert r.status_code == 503


def test_flujo_y_huella():
    x = curva(False)
    blob = db.flujo_a_blob(x)
    assert len(blob) == N * 4
    assert np.allclose(db.blob_a_flujo(blob), x.astype(np.float32))
    assert db.huella(blob) == db.huella(db.flujo_a_blob(x)) and len(db.huella(blob)) == 64


def test_no_quedan_endpoints_de_archivos(cliente):
    assert cliente.post("/modelo/reentrenar", json={"archivo_id": 1}).status_code == 404
    assert cliente.get("/entrenamiento/archivos").status_code == 404


def test_modelo_guardado_en_la_base_predice(cliente):
    df = tabla(12, 68)
    X, y = df[COLUMNAS].to_numpy(np.float32), (df["LABEL"].to_numpy() == 2).astype(int)
    xgb, umbral, metricas, hp = modelo.entrenar(X, y)
    with db.conectar() as con:
        con.execute("INSERT INTO modelos (version, algoritmo, hiperparametros, umbral, metricas, modelo, estado, activo)"
                    " VALUES ('v1', 'XGBoost', ?, ?, ?, ?, 'listo', 1)",
                    (json.dumps(hp), umbral, json.dumps(metricas), modelo.modelo_a_blob(xgb)))

    r = cliente.post("/predicciones", json={"flux": curva(True).tolist(), "identificador": "estrella-prueba"})
    assert r.status_code == 200
    p = r.json()
    assert p["modelo_version"] == "v1" and p["resultado_ia"] in (0, 1) and p["resultado_real"] is None

    detalle = cliente.get(f"/predicciones/{p['id']}").json()
    assert detalle["origen"] == "prediccion" and len(detalle["flujo"]) == N
    assert detalle["resultado_real"] is None and detalle["identificador"] == "estrella-prueba"
    assert "modelo" not in cliente.get("/modelo/versiones").json()[0]


def test_prediccion_longitud_incorrecta(cliente):
    assert cliente.post("/predicciones", json={"flux": [1.0] * 10}).status_code == 422
