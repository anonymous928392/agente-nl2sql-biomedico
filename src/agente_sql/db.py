"""Generación de la base de datos sintética de mantenimiento de equipos biomédicos.

Todos los datos son ficticios y se generan con semilla fija, así que la base
es reproducible y no contiene información de pacientes ni de personas reales.
"""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH_DEFAULT = Path(__file__).resolve().parents[2] / "data" / "hospital_mantenimiento.db"

SCHEMA = """
CREATE TABLE sedes (
    id_sede INTEGER PRIMARY KEY,
    nombre TEXT NOT NULL,
    ciudad TEXT NOT NULL,
    nivel_complejidad INTEGER NOT NULL      -- 1 (baja) a 4 (alta)
);

CREATE TABLE equipos (
    id_equipo INTEGER PRIMARY KEY,
    nombre TEXT NOT NULL,
    tipo TEXT NOT NULL,
    marca TEXT NOT NULL,
    clase_riesgo TEXT NOT NULL,             -- I, IIa, IIb, III
    id_sede INTEGER NOT NULL REFERENCES sedes(id_sede),
    fecha_instalacion TEXT NOT NULL,        -- YYYY-MM-DD
    costo_adquisicion REAL NOT NULL,        -- millones de COP
    estado TEXT NOT NULL                    -- activo, en_reparacion, dado_de_baja
);

CREATE TABLE tecnicos (
    id_tecnico INTEGER PRIMARY KEY,
    nombre TEXT NOT NULL,
    especialidad TEXT NOT NULL,
    es_externo INTEGER NOT NULL             -- 1 = contratista externo, 0 = planta
);

CREATE TABLE mantenimientos (
    id_mantenimiento INTEGER PRIMARY KEY,
    id_equipo INTEGER NOT NULL REFERENCES equipos(id_equipo),
    id_tecnico INTEGER NOT NULL REFERENCES tecnicos(id_tecnico),
    fecha TEXT NOT NULL,                    -- YYYY-MM-DD
    tipo TEXT NOT NULL,                     -- preventivo, correctivo, calibracion
    horas_inactividad REAL NOT NULL,
    costo REAL NOT NULL,                    -- miles de COP
    resultado TEXT NOT NULL                 -- exitoso, pendiente_repuesto, fallido
);
"""

SEDES = [
    (1, "Clínica Central", "Medellín", 4),
    (2, "Hospital del Norte", "Bello", 3),
    (3, "Unidad Envigado", "Envigado", 2),
    (4, "Hospital Oriente", "Rionegro", 3),
    (5, "Centro Itagüí", "Itagüí", 2),
    (6, "Sede Sabaneta", "Sabaneta", 1),
]

# tipo -> (clase de riesgo, rango de costo en millones COP, marcas)
TIPOS_EQUIPO = {
    "monitor de signos vitales": ("IIb", (15, 45), ["Mindray", "Philips", "Nihon Kohden"]),
    "ventilador mecánico": ("III", (80, 180), ["Dräger", "Hamilton", "Mindray"]),
    "bomba de infusión": ("IIb", (8, 20), ["B. Braun", "Baxter", "Mindray"]),
    "desfibrilador": ("III", (25, 60), ["Zoll", "Philips", "Mindray"]),
    "electrocardiógrafo": ("IIa", (10, 30), ["GE", "Schiller", "Philips"]),
    "ecógrafo": ("IIa", (90, 300), ["GE", "Samsung", "Mindray"]),
    "autoclave": ("IIa", (40, 120), ["Tuttnauer", "Matachana"]),
    "incubadora neonatal": ("IIb", (60, 140), ["Dräger", "GE"]),
    "electrobisturí": ("IIb", (20, 55), ["Valleylab", "ERBE"]),
    "báscula clínica": ("I", (1, 4), ["Seca", "Detecto"]),
}

TECNICOS = [
    (1, "Ana Restrepo", "electrónica biomédica", 0),
    (2, "Carlos Gómez", "electrónica biomédica", 0),
    (3, "Diana Ospina", "metrología", 0),
    (4, "Esteban Mejía", "equipos de soporte vital", 0),
    (5, "Felipe Zapata", "imagenología", 1),
    (6, "Gloria Arango", "metrología", 0),
    (7, "Héctor Cardona", "esterilización", 1),
    (8, "Isabel Londoño", "equipos de soporte vital", 0),
    (9, "Jorge Vélez", "electrónica biomédica", 1),
    (10, "Karen Muñoz", "imagenología", 0),
    (11, "Luis Henao", "esterilización", 0),
    (12, "María Salazar", "electrónica biomédica", 1),
]

ESPECIALIDAD_POR_TIPO = {
    "ventilador mecánico": "equipos de soporte vital",
    "desfibrilador": "equipos de soporte vital",
    "incubadora neonatal": "equipos de soporte vital",
    "ecógrafo": "imagenología",
    "autoclave": "esterilización",
    "báscula clínica": "metrología",
}


def _fecha_aleatoria(rng, inicio, fin):
    return inicio + timedelta(days=rng.randint(0, (fin - inicio).days))


def construir_base(db_path=DB_PATH_DEFAULT, semilla=42, sobrescribir=True):
    """Crea la base SQLite sintética y devuelve su ruta."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        if not sobrescribir:
            return db_path
        db_path.unlink()

    rng = random.Random(semilla)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO sedes VALUES (?,?,?,?)", SEDES)
    conn.executemany("INSERT INTO tecnicos VALUES (?,?,?,?)", TECNICOS)

    # las sedes de mayor complejidad tienen más equipos
    equipos = []
    id_equipo = 1
    tipos = list(TIPOS_EQUIPO)
    for id_sede, _, _, nivel in SEDES:
        for _ in range(10 + nivel * 7):
            tipo = rng.choice(tipos)
            clase, (cmin, cmax), marcas = TIPOS_EQUIPO[tipo]
            instalacion = _fecha_aleatoria(rng, date(2014, 1, 1), date(2024, 6, 30))
            estado = rng.choices(["activo", "en_reparacion", "dado_de_baja"], [0.85, 0.08, 0.07])[0]
            equipos.append((
                id_equipo, f"{tipo.capitalize()} {id_equipo:03d}", tipo, rng.choice(marcas), clase,
                id_sede, instalacion.isoformat(), round(rng.uniform(cmin, cmax), 1), estado,
            ))
            id_equipo += 1
    conn.executemany("INSERT INTO equipos VALUES (?,?,?,?,?,?,?,?,?)", equipos)

    # los equipos antiguos acumulan más correctivos
    tecnicos_por_esp = {}
    for t in TECNICOS:
        tecnicos_por_esp.setdefault(t[2], []).append(t[0])

    mantenimientos = []
    id_m = 1
    for eq in equipos:
        eid, _, tipo, _, clase, _, instal, costo_adq, _ = eq
        antiguedad = 2025 - int(instal[:4])
        esp = ESPECIALIDAD_POR_TIPO.get(tipo, "electrónica biomédica")
        n_prev = 4 if clase in ("IIb", "III") else 2
        n_cal = 2 if tipo in ("monitor de signos vitales", "electrocardiógrafo", "báscula clínica",
                              "bomba de infusión", "desfibrilador") else 0
        n_corr = rng.randint(0, 2) + antiguedad // 3
        eventos = (["preventivo"] * n_prev + ["calibracion"] * n_cal + ["correctivo"] * n_corr)
        for tipo_m in eventos:
            fecha = _fecha_aleatoria(rng, max(date(2024, 1, 1), date.fromisoformat(instal)), date(2025, 12, 31))
            if tipo_m == "calibracion":
                tecnico = rng.choice(tecnicos_por_esp["metrología"])
                horas = round(rng.uniform(0.5, 3), 1)
                costo = round(rng.uniform(150, 450), 0)
            elif tipo_m == "preventivo":
                tecnico = rng.choice(tecnicos_por_esp[esp])
                horas = round(rng.uniform(1, 6), 1)
                costo = round(rng.uniform(200, 900) * (1 + costo_adq / 300), 0)
            else:
                tecnico = rng.choice(tecnicos_por_esp[esp])
                horas = round(rng.uniform(4, 72), 1)
                costo = round(rng.uniform(500, 4000) * (1 + costo_adq / 150), 0)
            if tipo_m == "correctivo":
                resultado = rng.choices(["exitoso", "pendiente_repuesto", "fallido"], [0.75, 0.18, 0.07])[0]
            else:
                resultado = rng.choices(["exitoso", "pendiente_repuesto"], [0.97, 0.03])[0]
            mantenimientos.append((id_m, eid, tecnico, fecha.isoformat(), tipo_m, horas, costo, resultado))
            id_m += 1

    # anomalías inyectadas: correctivos con costo e inactividad muy por encima de lo normal
    for eid in rng.sample(range(1, len(equipos) + 1), 6):
        fecha = _fecha_aleatoria(rng, date(2024, 1, 1), date(2025, 12, 31))
        mantenimientos.append((id_m, eid, rng.choice([1, 2, 9, 12]), fecha.isoformat(), "correctivo",
                               round(rng.uniform(300, 700), 1), round(rng.uniform(60000, 120000), 0),
                               "pendiente_repuesto"))
        id_m += 1

    conn.executemany("INSERT INTO mantenimientos VALUES (?,?,?,?,?,?,?,?)", mantenimientos)
    conn.commit()
    conn.close()
    return db_path


if __name__ == "__main__":
    ruta = construir_base()
    con = sqlite3.connect(ruta)
    for t in ["sedes", "equipos", "tecnicos", "mantenimientos"]:
        print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
