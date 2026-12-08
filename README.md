# Exoplanetas IA — Servicio de IA (API REST)

Servicio web que predice si una estrella tiene un exoplaneta a partir de su **curva de luz** (3.197 mediciones de brillo del telescopio Kepler). La base de datos empieza **vacía**: el sistema se alimenta cargando archivos CSV desde la interfaz, entrena el modelo con esos datos, predice estrellas nuevas y permite que una persona valide cada predicción para usarla en el siguiente entrenamiento.

Proyecto final de **Taller de Sistemas Inteligentes**. Está compuesto por tres repositorios:

| Repositorio | Contenido |
|---|---|
| [exoplanetas-ia](https://github.com/lgabs5888/exoplanetas-ia) | Notebooks de investigación (CRISP-ML(Q), fases 1 a 4) y script que genera los archivos de carga |
| **exoplanetas-api** (este) | Servicio de IA: API REST, base de datos y entrenamiento del modelo |
| [exoplanetas-web](https://github.com/lgabs5888/exoplanetas-web) | Aplicación web que consume todos los endpoints |

## Regla principal: no se trabaja con archivos

Todos los registros se guardan en la base de datos:

- El CSV que se carga **no se guarda en disco**: cada fila válida y nueva se registra en la tabla `predicciones`.
- El **modelo entrenado también se guarda en la base**, en la columna `modelos.modelo` (BLOB en el formato nativo de XGBoost).
- En `almacenamiento/` solo queda el archivo de la base de datos (`exoplanetas.db`).

## Flujo de uso

```mermaid
flowchart LR
    A["Base vacía"] --> B["Cargar CSV<br/>POST /datos/cargas"]
    B --> C["Entrenar<br/>POST /modelo/entrenar"]
    C --> D["Ver métricas<br/>GET /modelo/metricas"]
    D --> E["Predecir<br/>POST /predicciones/archivo"]
    E --> F["Validar a mano<br/>PUT /predicciones/{id}/resultado-real"]
    F --> G["Cargar más datos"]
    G --> H["Reentrenar"]
    H --> D
```

1. **Base vacía.** Mientras no haya un modelo, predecir responde `503`: "Primero carga datos y entrena el modelo".
2. **Cargar datos.** Se envía un CSV con `LABEL` y `FLUX.1` a `FLUX.3197`. Cada fila se valida y se compara con la base:
   - fila **inválida** (un FLUX vacío, no numérico o infinito, o `LABEL` distinto de 1 y 2): no se carga, se cuenta y se informa su motivo;
   - fila **duplicada** (su huella ya está en la base o se repite en el mismo archivo): no se carga y se cuenta;
   - fila **nueva**: se registra con `origen = 'carga'` y su valor en `resultado_real`.

   La respuesta incluye el mensaje completo, por ejemplo: *"Se enviaron 1777 filas para carga: se cargaron exitosamente 1697 filas; 30 filas no fueron cargadas por duplicidad; 50 filas eran inválidas."*
3. **Entrenar.** El modelo se entrena **solo** con las filas cargadas **más** las predicciones validadas por una persona. Nunca usa lo que generó la IA sin validar.
4. **Ver métricas.** Métricas de validación cruzada de la versión activa y su evolución de una versión a otra.
5. **Predecir.** Cada estrella registra una fila nueva con `origen = 'prediccion'`, `resultado_ia` lleno y `resultado_real` vacío.
6. **Validar.** Una persona puede ingresar a mano el valor real de cada predicción (no es obligatorio).
7. **Cargar más y reentrenar.** La nueva versión usa las cargas y las predicciones validadas, y se puede comparar con la anterior.

## Arquitectura

```mermaid
flowchart LR
    WEB["Aplicación web<br/>(exoplanetas-web)"] <-- "API REST (JSON / CSV)" --> API["Servicio de IA<br/>FastAPI + XGBoost"]
    API <--> DB[("SQLite<br/>cargas, predicciones<br/>y modelos (BLOB)")]
```

- **Lenguaje:** Python 3.10+ con FastAPI.
- **Modelo:** XGBoost sobre el espectro de Fourier de la curva limpia, con los hiperparámetros que elegí en el notebook 03 de exoplanetas-ia (`app/config.py`). El preprocesamiento (`app/preprocesamiento.py`) es una copia exacta de `src/preprocesamiento.py` del repositorio de investigación.
- **Base de datos:** SQLite. El esquema está en [`db/schema.sql`](db/schema.sql) y se crea solo al iniciar la API.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/datos/cargas` | Carga un CSV con `LABEL`; valida fila por fila y responde cuántas filas se cargaron, cuántas eran duplicadas e inválidas, y los motivos |
| `GET` | `/datos/cargas` | Cargas anteriores, la más reciente primero |
| `GET` | `/datos/resumen` | Filas cargadas, predicciones validadas y pendientes, filas y positivos para entrenar, y si hay modelo activo |
| `POST` | `/modelo/entrenar` | Entrena una nueva versión en segundo plano (`{"activar": true}`); responde `202` |
| `GET` | `/modelo/versiones` | Versiones del modelo con sus métricas y filas usadas |
| `GET` | `/modelo/versiones/{id}` | Estado de una versión (`entrenando`, `listo` o `error`) |
| `PUT` | `/modelo/versiones/{id}/activar` | Activa una versión (por ejemplo, para volver a una anterior) |
| `GET` | `/modelo/metricas` | Métricas del modelo activo, monitoreo (IA frente a valor real) y evolución por versión |
| `POST` | `/predicciones` | Clasifica una curva enviada como JSON (`{"flux": [3197 valores]}`) |
| `POST` | `/predicciones/archivo` | Clasifica las filas válidas de un CSV (máximo 1000) e informa las inválidas |
| `PUT` | `/predicciones/{id}/resultado-real` | Validación humana: `{"resultado_real": 1}`, `0` o `null` |
| `GET` | `/predicciones` | Historial paginado de la tabla `predicciones`, con filtros `origen` y `estado` |
| `GET` | `/predicciones/{id}` | Una fila con los 3.197 valores del flujo |
| `GET` | `/salud` | Estado del servicio y versión activa |

**Documentación Swagger:**
- Interactiva: `http://localhost:8000/docs`. Cada endpoint tiene su resumen y descripción en español y se puede probar desde ahí.
- Alternativa: `http://localhost:8000/redoc`.
- Archivo: [`docs/openapi.yaml`](docs/openapi.yaml) y [`docs/openapi.json`](docs/openapi.json). Se regeneran con `python scripts/exportar_openapi.py`.

### Errores principales

| Código | Cuándo |
|---|---|
| `422` | El archivo completo no sirve (no es un CSV legible, no tiene filas, faltan `FLUX.1` a `FLUX.3197` o falta `LABEL` en una carga). No se registra nada. También al entrenar con menos de 5 estrellas con planeta o menos de 5 sin planeta |
| `409` | Ya hay un entrenamiento en curso, o se intenta validar una fila cargada ("Las filas cargadas ya traen su valor real") |
| `503` | Se intenta predecir sin modelo activo: "Primero carga datos y entrena el modelo" |
| `413` | Más de 1000 filas en un archivo de predicción |

## Instalación y ejecución

```bash
git clone https://github.com/lgabs5888/exoplanetas-api.git
cd exoplanetas-api
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

La API queda en `http://localhost:8000`. Al iniciar, crea la base vacía en `almacenamiento/exoplanetas.db`.

En Windows, `iniciar.ps1` levanta la API (puerto 8000) y la web (puerto 5500) en dos ventanas.

**Empezar de cero:** con la API detenida, borro la base y al volver a iniciar se crea vacía:

```bash
python scripts/reiniciar_bd.py        # pide confirmación
python scripts/reiniciar_bd.py --si   # sin preguntar
```

**Pruebas automáticas:**

```bash
pytest
```

Las pruebas usan una base temporal y un CSV sintético generado en la prueba (80 estrellas, 12 con tránsitos periódicos). Cubren la base vacía, la carga válida, la segunda carga con duplicadas e inválidas, los archivos rechazados, el entrenamiento, la predicción, la validación humana, el reentrenamiento con las filas validadas, el historial con filtros y la evolución de métricas.

## Base de datos

![Diagrama de la base de datos](docs/diagrama_bd.png)

```mermaid
erDiagram
    CARGAS ||--o{ PREDICCIONES : "registra filas"
    MODELOS ||--o{ PREDICCIONES : "predice"

    CARGAS {
        INTEGER id PK
        TEXT nombre_archivo
        INTEGER filas_enviadas
        INTEGER filas_cargadas
        INTEGER filas_duplicadas
        INTEGER filas_invalidas
        TEXT cargado_en
    }
    PREDICCIONES {
        INTEGER id PK
        TEXT origen "carga | prediccion"
        INTEGER carga_id FK
        INTEGER modelo_id FK
        TEXT identificador
        BLOB flujo "3197 float32"
        TEXT huella "SHA-256 del flujo"
        REAL probabilidad
        INTEGER resultado_ia "0 | 1 | NULL"
        INTEGER resultado_real "0 | 1 | NULL"
        TEXT validado_en
        TEXT creado_en
    }
    MODELOS {
        INTEGER id PK
        TEXT version UK "v1, v2, ..."
        TEXT algoritmo
        TEXT hiperparametros "JSON"
        REAL umbral
        TEXT metricas "JSON"
        INTEGER filas_entrenamiento
        INTEGER filas_carga
        INTEGER filas_validadas
        INTEGER positivos
        BLOB modelo "XGBoost UBJ"
        TEXT estado "entrenando | listo | error"
        INTEGER activo "solo uno = 1"
        TEXT mensaje_error
        TEXT creado_en
        TEXT finalizado_en
    }
```

- **`cargas`:** el resumen de cada archivo enviado (filas enviadas, cargadas, duplicadas e inválidas). El archivo no se guarda.
- **`predicciones`:** una sola tabla para todas las estrellas, con dos columnas de resultado:
  - `resultado_ia`: lo que genera la IA. Vacío en las filas cargadas.
  - `resultado_real`: el valor real. En las filas cargadas viene del `LABEL` (2 → 1 con planeta, 1 → 0 sin planeta); en las predicciones lo ingresa una persona y queda la fecha en `validado_en`.

  El `flujo` se guarda como BLOB de 3197 valores `float32` y la `huella` es el SHA-256 de esos bytes: con ella detecto las estrellas duplicadas. Un índice único impide repetir una estrella cargada.
- **`modelos`:** cada versión, con sus hiperparámetros, umbral, métricas, filas usadas y el modelo entrenado como BLOB. Un índice único parcial garantiza que solo haya una versión activa.

**Generación:** el script [`db/schema.sql`](db/schema.sql) se ejecuta automáticamente al iniciar la API (`app/db.py`). Para crear la base a mano:

```bash
sqlite3 almacenamiento/exoplanetas.db < db/schema.sql
```

## Entrenamiento

1. `POST /modelo/entrenar` con `{"activar": true}`. Responde `202` y el entrenamiento corre en segundo plano (con unas 5000 filas tarda entre uno y dos minutos).
2. Tomo las filas con `resultado_real` (cargas y predicciones validadas), sin repetir huellas y ordenadas por id. Necesito al menos 5 estrellas con planeta y 5 sin planeta.
3. Aplico el mismo preprocesamiento del notebook (`limpiar_curvas` + `espectro_fourier`), los hiperparámetros del notebook 03 y `scale_pos_weight` = negativos / positivos.
4. Con validación cruzada estratificada de 5 pliegues obtengo las predicciones fuera de pliegue, elijo el umbral que maximiza F1 y calculo AP, recall, precisión, F1 y la matriz de confusión.
5. Entreno el modelo final con todas las filas y lo guardo en la base. La versión queda en `listo`; si algo falla, queda en `error` y el modelo activo no cambia.
6. La primera versión se activa siempre. Las siguientes, solo si `activar` es verdadero; si no, se pueden activar después con `PUT /modelo/versiones/{id}/activar`.

Solo se permite un entrenamiento a la vez. `GET /modelo/metricas` devuelve en `evolucion` el AP, recall, precisión, F1, umbral y filas de cada versión, para ver cómo varían las métricas.

## Ejemplo con curl

```bash
# 1. Cargar datos
curl -F "archivo=@carga_1_inicial_60.csv" http://localhost:8000/datos/cargas

# 2. Entrenar y seguir el avance
curl -X POST -H "Content-Type: application/json" -d '{"activar": true}' http://localhost:8000/modelo/entrenar
curl http://localhost:8000/modelo/versiones/1

# 3. Predecir un CSV
curl -F "archivo=@predecir_lote_20.csv" http://localhost:8000/predicciones/archivo

# 4. Validar a mano la predicción 3395
curl -X PUT -H "Content-Type: application/json" -d '{"resultado_real": 1}' http://localhost:8000/predicciones/3395/resultado-real

# 5. Predicciones pendientes de validar y métricas con su evolución
curl "http://localhost:8000/predicciones?estado=pendiente&limite=10"
curl http://localhost:8000/modelo/metricas
```

Los archivos de carga (`carga_1_inicial_60.csv`, `carga_2_nuevos_30.csv`, `predecir_lote_20.csv`, ...) se generan con `scripts/dividir_datos.py` del repositorio [exoplanetas-ia](https://github.com/lgabs5888/exoplanetas-ia#archivos-de-carga-para-el-sistema). No se suben a Git.
