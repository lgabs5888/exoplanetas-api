"""Pruebas de la API. Usan una base de datos temporal (vacía al empezar) y curvas sintéticas."""
import io
import os
import tempfile
import time

import numpy as np
import pandas as pd
import pytest

os.environ["EXO_ALMACENAMIENTO"] = tempfile.mkdtemp()
os.environ["EXO_DB"] = os.path.join(os.environ["EXO_ALMACENAMIENTO"], "prueba.db")

from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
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


def cargar(cliente, nombre, contenido):
    return cliente.post("/datos/cargas", files={"archivo": (nombre, contenido, "text/csv")})


# Carga inicial: 80 estrellas, 12 con tránsitos periódicos
CARGA_1 = tabla(12, 68)


def carga_2():
    """20 filas nuevas + 3 que ya están en la carga 1 + 2 repetidas en el mismo archivo + 5 inválidas."""
    nuevas = tabla(3, 17)
    malas = tabla(0, 5).astype(object)
    malas.loc[0, "FLUX.845"] = ""
    malas.loc[1, "FLUX.10"] = "abc"
    malas.loc[2, "FLUX.7"] = "inf"
    malas.loc[3, "LABEL"] = 3
    malas.loc[4, "LABEL"] = ""
    return pd.concat([nuevas, CARGA_1.iloc[[0, 5, 10]], nuevas.iloc[[1, 2]], malas], ignore_index=True)


def esperar(cliente, modelo_id):
    """Espera a que termine el entrenamiento en segundo plano."""
    for _ in range(600):
        v = cliente.get(f"/modelo/versiones/{modelo_id}").json()
        if v["estado"] != "entrenando":
            return v
        time.sleep(0.5)
    raise AssertionError("El entrenamiento no terminó a tiempo.")


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


def test_base_empieza_vacia(cliente):
    assert cliente.get("/salud").json()["modelo_activo"] is None
    assert cliente.get("/modelo/versiones").json() == []
    assert cliente.get("/predicciones").json()["total"] == 0
    assert cliente.get("/modelo/metricas").status_code == 503
    r = cliente.post("/modelo/entrenar", json={"activar": True})
    assert r.status_code == 422 and "al menos 5" in r.json()["detail"]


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


def test_carga_valida(cliente):
    r = cargar(cliente, "carga_1.csv", a_csv(CARGA_1))
    assert r.status_code == 201
    c = r.json()
    assert (c["filas_enviadas"], c["filas_cargadas"], c["filas_duplicadas"], c["filas_invalidas"]) == (80, 80, 0, 0)
    assert c["mensaje"] == ("Se enviaron 80 filas para carga: se cargaron exitosamente 80 filas; "
                            "0 filas no fueron cargadas por duplicidad; 0 filas eran inválidas.")
    fila = cliente.get("/predicciones", params={"limite": 1}).json()["items"][0]
    assert fila["origen"] == "carga" and fila["resultado_ia"] is None and fila["resultado_real"] in (0, 1)
    assert fila["identificador"] == "carga_1 - fila 80"


def test_segunda_carga_con_duplicadas_e_invalidas(cliente):
    r = cargar(cliente, "carga_2.csv", a_csv(carga_2()))
    assert r.status_code == 201
    c = r.json()
    assert (c["filas_enviadas"], c["filas_cargadas"], c["filas_duplicadas"], c["filas_invalidas"]) == (30, 20, 5, 5)
    assert c["motivos_invalidas"] == ["Fila 26: FLUX.845 está vacío", "Fila 27: FLUX.10 no es un número",
                                      "Fila 28: FLUX.7 es infinito", "Fila 29: LABEL debe ser 1 o 2",
                                      "Fila 30: LABEL debe ser 1 o 2"]
    assert c["mensaje"] == ("Se enviaron 30 filas para carga: se cargaron exitosamente 20 filas; "
                            "5 filas no fueron cargadas por duplicidad; 5 filas eran inválidas.")

    # al repetir el archivo, todas las filas válidas son duplicadas
    c = cargar(cliente, "carga_2.csv", a_csv(carga_2().iloc[:25])).json()
    assert (c["filas_cargadas"], c["filas_duplicadas"], c["filas_invalidas"]) == (20, 5, 0)


def test_repetir_la_misma_carga(cliente):
    c = cargar(cliente, "carga_1.csv", a_csv(CARGA_1)).json()
    assert (c["filas_enviadas"], c["filas_cargadas"], c["filas_duplicadas"]) == (80, 0, 80)


def test_archivos_que_no_sirven(cliente):
    antes = len(cliente.get("/datos/cargas").json())
    r = cargar(cliente, "x.csv", b"LABEL,a,b\n1,1,2\n")                                    # sin columnas FLUX
    assert r.status_code == 422 and "FLUX.1" in r.json()["detail"]
    assert cargar(cliente, "x.csv", a_csv(tabla(2, 2, con_label=False))).status_code == 422   # sin LABEL
    assert cargar(cliente, "x.csv", a_csv(tabla(0, 0))).status_code == 422                   # sin filas
    assert cargar(cliente, "x.csv", b"").status_code == 422                                   # vacío
    assert cargar(cliente, "x.csv", b"\x00\xff\xfe binario").status_code == 422              # no es un CSV
    assert len(cliente.get("/datos/cargas").json()) == antes


def test_lista_de_cargas_y_resumen(cliente):
    cargas = cliente.get("/datos/cargas").json()
    assert [c["filas_cargadas"] for c in cargas] == [0, 20, 20, 80]       # la más reciente primero
    res = cliente.get("/datos/resumen").json()
    assert res["filas_carga"] == 120 and res["filas_para_entrenar"] == 120
    assert res["positivos_para_entrenar"] == 12 + 3 + 3
    assert res["predicciones"] == 0 and not res["hay_modelo_activo"]


def test_entrenamiento_y_version_activa(cliente):
    r = cliente.post("/modelo/entrenar", json={"activar": True})
    assert r.status_code == 202
    e = r.json()
    assert e["version"] == "v1" and e["estado"] == "entrenando"
    assert (e["filas_entrenamiento"], e["filas_carga"], e["filas_validadas"], e["positivos"]) == (120, 120, 0, 18)
    assert cliente.post("/modelo/entrenar", json={"activar": True}).status_code == 409   # ya hay uno en curso

    v = esperar(cliente, e["modelo_id"])
    assert v["estado"] == "listo", v["mensaje_error"]
    assert v["activo"] and v["filas_entrenamiento"] == 120 and v["positivos"] == 18 and 0 < v["umbral"] < 1
    cv = v["metricas"]["validacion_cruzada"]
    assert cv["estrellas"] == 120 and cv["con_planeta"] == 18 and 0 <= cv["ap"] <= 1 + 1e-9
    assert v["hiperparametros"]["n_estimators"] == 400 and v["hiperparametros"]["scale_pos_weight"] == 102 / 18
    assert "modelo" not in v and "modelo" not in cliente.get("/modelo/versiones").json()[0]
    assert cliente.get("/salud").json()["modelo_activo"] == "v1"
    assert cliente.get("/datos/resumen").json()["hay_modelo_activo"]


def test_prediccion_con_modelo_de_la_base(cliente):
    r = cliente.post("/predicciones", json={"flux": curva(True).tolist(), "identificador": "estrella-prueba"})
    assert r.status_code == 200
    p = r.json()
    assert p["modelo_version"] == "v1" and p["resultado_ia"] in (0, 1) and p["resultado_real"] is None

    detalle = cliente.get(f"/predicciones/{p['id']}").json()
    assert detalle["origen"] == "prediccion" and len(detalle["flujo"]) == N
    assert detalle["resultado_real"] is None and detalle["identificador"] == "estrella-prueba"


def test_version_sin_activar(cliente):
    r = cliente.post("/modelo/entrenar", json={"activar": False})
    v = esperar(cliente, r.json()["modelo_id"])
    assert v["version"] == "v2" and v["estado"] == "listo" and not v["activo"]
    assert cliente.get("/salud").json()["modelo_activo"] == "v1"
    assert cliente.put(f"/modelo/versiones/{v['id']}/activar").json()["activo"]
    assert cliente.get("/salud").json()["modelo_activo"] == "v2"
    assert cliente.put("/modelo/versiones/999/activar").status_code == 404


def test_prediccion_longitud_incorrecta(cliente):
    assert cliente.post("/predicciones", json={"flux": [1.0] * 10}).status_code == 422


# Lote para predecir: 6 estrellas (2 con planeta) y una de ellas con un valor inválido.
# Trae LABEL, pero en las predicciones se ignora: el valor real solo lo ingresa una persona.
LOTE = tabla(2, 4).astype(object)
LOTE.loc[3, "FLUX.20"] = "abc"


def test_prediccion_csv_con_filas_invalidas(cliente):
    r = cliente.post("/predicciones/archivo", files={"archivo": ("lote.csv", a_csv(LOTE), "text/csv")})
    assert r.status_code == 200
    p = r.json()
    assert (p["total"], p["predichas"], p["invalidas"]) == (6, 5, 1)
    assert p["motivos_invalidas"] == ["Fila 4: FLUX.20 no es un número"]
    assert [x["identificador"] for x in p["resultados"]] == [f"lote - fila {i}" for i in (1, 2, 3, 5, 6)]
    assert all(x["resultado_real"] is None and x["resultado_ia"] in (0, 1) for x in p["resultados"])
    assert p["con_planeta"] == sum(x["resultado_ia"] for x in p["resultados"])


def test_validacion_humana(cliente):
    pendientes = cliente.get("/predicciones", params={"estado": "pendiente", "limite": 5}).json()["items"]
    assert len(pendientes) == 5 and all(f["origen"] == "prediccion" for f in pendientes)
    reales = {f"lote - fila {i}": int(LOTE.loc[i - 1, "LABEL"] == 2) for i in (1, 2, 3, 5, 6)}
    for f in pendientes:
        r = cliente.put(f"/predicciones/{f['id']}/resultado-real", json={"resultado_real": reales[f["identificador"]]})
        assert r.status_code == 200
        assert r.json()["resultado_real"] == reales[f["identificador"]] and r.json()["validado_en"]

    # con null se borra la validación, y se puede volver a ingresar
    uno = pendientes[0]["id"]
    r = cliente.put(f"/predicciones/{uno}/resultado-real", json={"resultado_real": None}).json()
    assert r["resultado_real"] is None and r["validado_en"] is None
    cliente.put(f"/predicciones/{uno}/resultado-real", json={"resultado_real": reales[pendientes[0]["identificador"]]})

    carga = cliente.get("/predicciones", params={"origen": "carga", "limite": 1}).json()["items"][0]
    r = cliente.put(f"/predicciones/{carga['id']}/resultado-real", json={"resultado_real": 1})
    assert r.status_code == 409 and r.json()["detail"] == "Las filas cargadas ya traen su valor real."
    assert cliente.put("/predicciones/99999/resultado-real", json={"resultado_real": 1}).status_code == 404
    assert cliente.put(f"/predicciones/{uno}/resultado-real", json={"resultado_real": 2}).status_code == 422

    m = cliente.get("/modelo/metricas").json()["monitoreo"]     # las 5 las predijo v2, el modelo activo
    assert m["predicciones_validadas"] == 5 and m["vp"] + m["fp"] + m["fn"] + m["vn"] == 5


def test_historial_con_filtros(cliente):
    def total(**params):
        return cliente.get("/predicciones", params=params).json()["total"]
    assert total(origen="carga") == 120
    assert total(origen="prediccion") == 6
    assert total(estado="validada") == 5 and total(estado="pendiente") == 1
    assert total() == 126
    pagina = cliente.get("/predicciones", params={"limite": 2, "desplazamiento": 2}).json()
    todas = cliente.get("/predicciones", params={"limite": 4}).json()["items"]
    assert [f["id"] for f in pagina["items"]] == [f["id"] for f in todas[2:4]]
    fila = cliente.get("/predicciones", params={"estado": "validada", "limite": 1}).json()["items"][0]
    assert fila["modelo_version"] == "v2" and fila["resultado_ia"] in (0, 1) and fila["resultado_real"] in (0, 1)
    assert "flujo" not in fila


def test_reentrenamiento_cuenta_las_filas_validadas(cliente):
    res = cliente.get("/datos/resumen").json()
    assert (res["predicciones"], res["predicciones_validadas"], res["predicciones_pendientes"]) == (6, 5, 1)
    assert res["filas_para_entrenar"] == 125 and res["filas_para_entrenar_validadas"] == 5

    e = cliente.post("/modelo/entrenar", json={"activar": True}).json()
    assert (e["version"], e["filas_entrenamiento"], e["filas_carga"], e["filas_validadas"]) == ("v3", 125, 120, 5)
    v = esperar(cliente, e["modelo_id"])
    assert v["estado"] == "listo" and v["activo"] and v["metricas"]["validacion_cruzada"]["estrellas"] == 125


def test_metricas_con_evolucion(cliente):
    m = cliente.get("/modelo/metricas").json()
    assert m["version"] == "v3" and m["filas_entrenamiento"] == 125 and m["filas_validadas"] == 5
    assert m["monitoreo"] is None                       # v3 todavía no tiene predicciones validadas
    evolucion = m["evolucion"]
    assert [v["version"] for v in evolucion] == ["v1", "v2", "v3"]
    assert [v["filas_entrenamiento"] for v in evolucion] == [120, 120, 125]
    assert all(v[k] is not None for v in evolucion for k in ("ap", "recall", "precision", "f1", "umbral"))
    assert [v["activo"] for v in evolucion] == [False, False, True]
