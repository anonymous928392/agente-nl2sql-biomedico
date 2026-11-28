"""Herramientas que el agente puede usar sobre la base SQLite.

La base se abre en modo solo lectura y además se instala un autorizador de
SQLite que rechaza cualquier operación distinta de leer, así que aunque el LLM
genere un DELETE o un DROP la base no se modifica.
"""

import re
import sqlite3
import time
from pathlib import Path

import pandas as pd
from smolagents import Tool

FILAS_MAX_MOSTRAR = 30
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)
OPERACIONES_MAX = 5_000_000  # corta consultas desbocadas (p. ej. productos cartesianos)

_PERMITIDAS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
_PALABRAS_ESCRITURA = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b", re.I
)


def _autorizador(accion, *_):
    return sqlite3.SQLITE_OK if accion in _PERMITIDAS else sqlite3.SQLITE_DENY


def conectar_solo_lectura(db_path):
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.set_authorizer(_autorizador)
    conn.set_progress_handler(lambda: 1, OPERACIONES_MAX)
    return conn


def consultar_df(db_path, consulta):
    """Ejecuta una consulta de lectura y devuelve un DataFrame. Lanza ValueError si no es válida."""
    consulta = consulta.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", consulta, re.I):
        raise ValueError("Solo se permiten consultas de lectura que empiecen por SELECT o WITH.")
    if _PALABRAS_ESCRITURA.search(re.sub(r"'[^']*'", "''", consulta)):
        raise ValueError("La consulta contiene instrucciones de escritura o administración, no permitidas.")
    conn = conectar_solo_lectura(db_path)
    try:
        return pd.read_sql_query(consulta, conn)
    except Exception as e:
        raise ValueError(f"Error de SQLite: {e}") from e
    finally:
        conn.close()


def df_a_texto(df, max_filas=FILAS_MAX_MOSTRAR):
    if df.empty:
        return "La consulta no devolvió filas."
    texto = df.head(max_filas).to_markdown(index=False)
    extra = f"\n({len(df)} filas en total, se muestran {max_filas})" if len(df) > max_filas else f"\n({len(df)} filas)"
    return texto + extra


class DescribirEsquema(Tool):
    name = "describir_esquema"
    description = (
        "Devuelve las tablas de la base de datos con sus columnas, tipos, llaves foráneas y los valores "
        "posibles de las columnas categóricas. Úsala antes de escribir SQL para no inventar nombres."
    )
    inputs = {}
    output_type = "string"

    def __init__(self, db_path, **kwargs):
        super().__init__(**kwargs)
        self.db_path = db_path

    def forward(self):
        conn = sqlite3.connect(f"file:{Path(self.db_path).as_posix()}?mode=ro", uri=True)
        partes = []
        tablas = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        for t in tablas:
            n = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            partes.append(f"Tabla {t} ({n} filas)")
            for _, col, tipo, _, _, pk in conn.execute(f"PRAGMA table_info({t})"):
                linea = f"  - {col} {tipo}{' PK' if pk else ''}"
                if tipo == "TEXT" and not col.startswith(("nombre", "fecha")):
                    valores = [r[0] for r in conn.execute(f"SELECT DISTINCT {col} FROM {t} ORDER BY 1 LIMIT 15")]
                    linea += f"  valores: {valores}"
                elif col.startswith("fecha"):
                    mn, mx = conn.execute(f"SELECT MIN({col}), MAX({col}) FROM {t}").fetchone()
                    linea += f"  rango: {mn} a {mx}"
                partes.append(linea)
            for fk in conn.execute(f"PRAGMA foreign_key_list({t})"):
                partes.append(f"  * {fk[3]} -> {fk[2]}.{fk[4]}")
        conn.close()
        partes.append(
            "Unidades: equipos.costo_adquisicion en millones de COP; mantenimientos.costo en miles de COP; "
            "horas_inactividad en horas."
        )
        return "\n".join(partes)


class EjecutarSQL(Tool):
    name = "ejecutar_sql"
    description = (
        "Ejecuta UNA sola consulta SQL de solo lectura (SELECT o WITH) en SQLite y devuelve un DataFrame de pandas "
        "con el resultado. Usa print() para ver el resultado. Si la consulta tiene un error, lanza una excepción con "
        "el mensaje de SQLite para que corrijas la consulta en el siguiente paso."
    )
    inputs = {"consulta": {"type": "string", "description": "Una sola consulta SQL de SQLite (solo SELECT/WITH)."}}
    output_type = "object"

    def __init__(self, db_path, **kwargs):
        super().__init__(**kwargs)
        self.db_path = db_path
        self.historial = []  # [{consulta, ok, error, filas, segundos}]

    def forward(self, consulta: str):
        t0 = time.time()
        try:
            df = consultar_df(self.db_path, consulta)
        except ValueError as e:
            self.historial.append({"consulta": consulta, "ok": False, "error": str(e),
                                   "filas": 0, "segundos": time.time() - t0})
            raise
        self.historial.append({"consulta": consulta, "ok": True, "error": None,
                               "filas": len(df), "segundos": time.time() - t0})
        return df


class Graficar(Tool):
    name = "graficar"
    description = (
        "Ejecuta una consulta SQL de solo lectura y grafica el resultado. La primera columna se usa como eje X "
        "(categorías o fechas) y la segunda como eje Y (valor numérico). Devuelve la ruta del PNG generado."
    )
    inputs = {
        "consulta": {"type": "string", "description": "Consulta SQL que devuelve exactamente 2 columnas: etiqueta y valor."},
        "tipo": {"type": "string", "description": "'barras' o 'lineas'.", "nullable": True},
        "titulo": {"type": "string", "description": "Título de la gráfica.", "nullable": True},
    }
    output_type = "string"

    def __init__(self, db_path, carpeta_salida, **kwargs):
        super().__init__(**kwargs)
        self.db_path = db_path
        self.carpeta = Path(carpeta_salida)
        self.generadas = []

    def forward(self, consulta: str, tipo: str = "barras", titulo: str = ""):
        # Figure sin pyplot: no cambia el backend del notebook donde corre el agente
        from matplotlib.figure import Figure

        df = consultar_df(self.db_path, consulta)
        if df.shape[1] < 2 or df.empty:
            raise ValueError("La consulta debe devolver al menos una fila y dos columnas (etiqueta, valor).")
        x, y = df.columns[0], df.columns[1]
        if not pd.api.types.is_numeric_dtype(df[y]):
            raise ValueError(f"La segunda columna ('{y}') debe ser numérica.")

        fig = Figure(figsize=(8, 4.5))
        ax = fig.subplots()
        if (tipo or "barras").lower().startswith("lin"):
            ax.plot(df[x].astype(str), df[y], marker="o", color="#2a78d6")
        else:
            ax.bar(df[x].astype(str), df[y], color="#2a78d6")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(titulo or f"{y} por {x}")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelrotation=35)
        for etiqueta in ax.get_xticklabels():
            etiqueta.set_horizontalalignment("right")
        fig.tight_layout()
        self.carpeta.mkdir(parents=True, exist_ok=True)
        ruta = self.carpeta / f"grafica_{len(self.generadas) + 1:02d}_{int(time.time())}.png"
        fig.savefig(ruta, dpi=120)
        self.generadas.append(str(ruta))
        return f"Gráfica guardada en {ruta} ({len(df)} puntos)."


class DetectarAnomalias(Tool):
    name = "detectar_anomalias"
    description = (
        "Ejecuta una consulta SQL de solo lectura y marca como anómalas las filas cuyo valor en la columna "
        "indicada está fuera del rango de Tukey [Q1 - k*IQR, Q3 + k*IQR]. La consulta debe devolver el "
        "identificador de cada fila y la columna numérica. Devuelve los umbrales y las filas anómalas como texto."
    )
    inputs = {
        "consulta": {"type": "string", "description": "Consulta SQL que incluya la columna numérica a analizar."},
        "columna": {"type": "string", "description": "Nombre de la columna numérica a analizar."},
        "k": {"type": "number", "description": "Multiplicador del IQR (por defecto 3, más estricto que 1.5).", "nullable": True},
    }
    output_type = "string"

    def __init__(self, db_path, **kwargs):
        super().__init__(**kwargs)
        self.db_path = db_path

    def forward(self, consulta: str, columna: str, k: float = 3.0):
        df = consultar_df(self.db_path, consulta)
        if columna not in df.columns:
            raise ValueError(f"La columna '{columna}' no está en el resultado. Columnas: {list(df.columns)}")
        serie = pd.to_numeric(df[columna], errors="coerce")
        q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - (k or 3.0) * iqr, q3 + (k or 3.0) * iqr
        anom = df[(serie < lo) | (serie > hi)]
        cabecera = (f"n={len(df)}, Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
                    f"rango normal=[{lo:.2f}, {hi:.2f}], anomalías={len(anom)}\n")
        return cabecera + (df_a_texto(anom) if len(anom) else "No se encontraron anomalías.")


def crear_herramientas(db_path, carpeta_figuras):
    return {
        "esquema": DescribirEsquema(db_path),
        "sql": EjecutarSQL(db_path),
        "graficar": Graficar(db_path, carpeta_figuras),
        "anomalias": DetectarAnomalias(db_path),
    }
