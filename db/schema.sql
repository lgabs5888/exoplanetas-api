-- Esquema de la base de datos del servicio de IA (SQLite).
-- Se ejecuta automáticamente al iniciar la API. También se puede crear a mano:
--   sqlite3 almacenamiento/exoplanetas.db < db/schema.sql
--
-- Toda la información vive en la base de datos: las filas de los CSV cargados,
-- las predicciones y los modelos entrenados. No se guardan archivos en disco.

PRAGMA foreign_keys = ON;

-- Cada archivo CSV enviado desde la interfaz. El archivo no se guarda:
-- solo el resumen de la validación fila por fila.
CREATE TABLE IF NOT EXISTS cargas (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre_archivo    TEXT    NOT NULL,
    filas_enviadas    INTEGER NOT NULL,
    filas_cargadas    INTEGER NOT NULL,     -- filas nuevas registradas en la tabla predicciones
    filas_duplicadas  INTEGER NOT NULL,     -- ya existían en la base o se repetían en el archivo
    filas_invalidas   INTEGER NOT NULL,     -- valores vacíos, texto, infinitos o LABEL distinto de 1 y 2
    cargado_en        TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Versiones del modelo. El modelo entrenado se guarda dentro de la base (BLOB).
CREATE TABLE IF NOT EXISTS modelos (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    version              TEXT    NOT NULL UNIQUE,                 -- v1, v2, v3...
    algoritmo            TEXT    NOT NULL,
    hiperparametros      TEXT    NOT NULL,                        -- JSON
    umbral               REAL,                                    -- umbral de decisión (máximo F1)
    metricas             TEXT,                                    -- JSON de la validación cruzada
    filas_entrenamiento  INTEGER,                                 -- total de filas usadas
    filas_carga          INTEGER,                                 -- filas que vienen de archivos cargados
    filas_validadas      INTEGER,                                 -- predicciones validadas por una persona
    positivos            INTEGER,                                 -- estrellas con planeta usadas
    modelo               BLOB,                                    -- modelo XGBoost en formato UBJ
    estado               TEXT    NOT NULL CHECK (estado IN ('entrenando', 'listo', 'error')),
    activo               INTEGER NOT NULL DEFAULT 0 CHECK (activo IN (0, 1)),
    mensaje_error        TEXT,
    creado_en            TEXT    NOT NULL DEFAULT (datetime('now')),
    finalizado_en        TEXT
);

-- Solo una versión activa a la vez
CREATE UNIQUE INDEX IF NOT EXISTS ux_modelos_un_activo ON modelos(activo) WHERE activo = 1;

-- Una fila por estrella: las que llegan en un archivo cargado (origen = 'carga')
-- y las que se envían a predecir (origen = 'prediccion').
--   resultado_ia   = lo que genera la IA (vacío en las filas cargadas)
--   resultado_real = el valor real: viene en la carga (LABEL) o lo ingresa una persona
CREATE TABLE IF NOT EXISTS predicciones (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    origen          TEXT    NOT NULL CHECK (origen IN ('carga', 'prediccion')),
    carga_id        INTEGER REFERENCES cargas(id),
    modelo_id       INTEGER REFERENCES modelos(id),
    identificador   TEXT,                                          -- archivo y número de fila
    flujo           BLOB    NOT NULL,                              -- 3197 valores float32
    huella          TEXT    NOT NULL,                              -- SHA-256 del flujo, para detectar duplicados
    probabilidad    REAL,                                          -- solo en predicciones
    resultado_ia    INTEGER CHECK (resultado_ia IN (0, 1)),        -- 1 = con planeta
    resultado_real  INTEGER CHECK (resultado_real IN (0, 1)),      -- 1 = con planeta
    validado_en     TEXT,                                          -- cuándo una persona ingresó el valor real
    creado_en       TEXT    NOT NULL DEFAULT (datetime('now')),
    CHECK (
        (origen = 'carga' AND carga_id IS NOT NULL AND resultado_ia IS NULL AND resultado_real IS NOT NULL)
        OR
        (origen = 'prediccion' AND modelo_id IS NOT NULL AND resultado_ia IS NOT NULL)
    )
);

-- Una estrella cargada no se puede repetir
CREATE UNIQUE INDEX IF NOT EXISTS ux_predicciones_huella_carga ON predicciones(huella) WHERE origen = 'carga';
CREATE INDEX IF NOT EXISTS ix_predicciones_huella ON predicciones(huella);
CREATE INDEX IF NOT EXISTS ix_predicciones_origen ON predicciones(origen);
CREATE INDEX IF NOT EXISTS ix_predicciones_modelo ON predicciones(modelo_id);
CREATE INDEX IF NOT EXISTS ix_predicciones_fecha  ON predicciones(creado_en);
