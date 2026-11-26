"""Descarga carreras con FastF1 y las guarda en DuckDB (data/f1.duckdb).

Uso:  python -m f1lab.ingest 2023 2024      (desde la raíz, con src/ en el PYTHONPATH)

Tablas:
- races:   una fila por carrera (year, round, event, location, total_laps)
- laps:    una fila por piloto y vuelta. Las duraciones/instantes van en SEGUNDOS (float, NULL si NaT)
- weather: una fila por medición (~1/min) de cada carrera
- skipped: carreras que no se pudieron cargar y por qué (para no fallar en silencio)
"""
import sys
from pathlib import Path

import duckdb
import fastf1
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]   # src/f1lab/ingest.py -> sube 2 niveles = raíz del proyecto
DB_PATH = ROOT / 'data' / 'f1.duckdb'
CACHE = ROOT / 'data' / 'cache'

# Columnas de session.laps que guardamos (ver diccionario de datos del README)
LAP_COLS = ['Driver', 'Team', 'LapNumber', 'LapTime', 'Stint', 'Compound', 'TyreLife', 'FreshTyre',
            'PitInTime', 'PitOutTime', 'TrackStatus', 'IsAccurate', 'Time', 'LapStartTime', 'Position']
WEATHER_COLS = ['Time', 'AirTemp', 'TrackTemp', 'Humidity', 'Rainfall']

SCHEMA = """
CREATE TABLE IF NOT EXISTS races (year INT, round INT, event VARCHAR, location VARCHAR, total_laps INT);
CREATE TABLE IF NOT EXISTS laps (
    year INT, round INT, Driver VARCHAR, Team VARCHAR, LapNumber DOUBLE, LapTime DOUBLE, Stint DOUBLE,
    Compound VARCHAR, TyreLife DOUBLE, FreshTyre BOOLEAN, PitInTime DOUBLE, PitOutTime DOUBLE,
    TrackStatus VARCHAR, IsAccurate BOOLEAN, Time DOUBLE, LapStartTime DOUBLE, Position DOUBLE);
CREATE TABLE IF NOT EXISTS weather (
    year INT, round INT, Time DOUBLE, AirTemp DOUBLE, TrackTemp DOUBLE, Humidity DOUBLE, Rainfall BOOLEAN);
CREATE TABLE IF NOT EXISTS skipped (year INT, round INT, event VARCHAR, reason VARCHAR);
"""


def _seconds(df):
    """Convierte todas las columnas timedelta a segundos (float). NaT -> NaN -> NULL en DuckDB."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].dt.total_seconds()
    return df


def connect(path=DB_PATH):
    """Abre (o crea) la base de datos y se asegura de que las tablas existen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def save_race(con, year, rnd, race, laps, weather):
    """Guarda una carrera REEMPLAZANDO la anterior si ya estaba (borrar + insertar en una transacción)."""
    con.execute('BEGIN')
    try:
        for table in ['races', 'laps', 'weather', 'skipped']:
            con.execute(f'DELETE FROM {table} WHERE year = ? AND round = ?', [year, rnd])
        # register da un nombre SQL al DataFrame. Nombre distinto a la tabla: con "laps" leería la propia tabla
        # BY NAME casa columnas por nombre, no por orden
        for table, df in [('races', race), ('laps', laps), ('weather', weather)]:
            con.register('incoming', df)
            con.execute(f'INSERT INTO {table} BY NAME SELECT * FROM incoming')
            con.unregister('incoming')
        con.execute('COMMIT')
    except Exception:
        con.execute('ROLLBACK')   # si algo falla, la base queda como estaba (ni media carrera ni duplicados)
        raise


def load_race(year, rnd):
    """Descarga una carrera con FastF1 y devuelve (race, laps, weather) listos para DuckDB."""
    session = fastf1.get_session(year, rnd, 'R')
    session.load(laps=True, telemetry=False, weather=True, messages=False)   # sin telemetría: 10x más rápido
    laps = _seconds(session.laps[LAP_COLS])
    laps.insert(0, 'round', rnd)
    laps.insert(0, 'year', year)
    weather = _seconds(session.weather_data[WEATHER_COLS])
    weather.insert(0, 'round', rnd)
    weather.insert(0, 'year', year)
    race = pd.DataFrame([{'year': year, 'round': rnd, 'event': session.event['EventName'],
                          'location': session.event['Location'], 'total_laps': int(laps['LapNumber'].max())}])
    if laps.empty:
        raise ValueError('session without laps')
    return race, laps, weather


def ingest(years, con=None):
    load_dotenv(ROOT / '.env')   # F1_USERNAME / F1_PASSWORD de F1TV
    CACHE.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=CACHE)
    con = con or connect()
    for year in years:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for rnd, name in zip(schedule['RoundNumber'], schedule['EventName']):
            try:
                race, laps, weather = load_race(year, int(rnd))
                save_race(con, year, int(rnd), race, laps, weather)
                print(f'OK   {year} R{rnd:02d} {name}: {len(laps)} laps', flush=True)
            except Exception as e:   # una carrera rota no debe parar la descarga, pero queda registrada
                con.execute('DELETE FROM skipped WHERE year = ? AND round = ?', [year, int(rnd)])
                con.execute('INSERT INTO skipped VALUES (?, ?, ?, ?)', [year, int(rnd), name, repr(e)[:300]])
                print(f'SKIP {year} R{rnd:02d} {name}: {e!r}', flush=True)
    return con


if __name__ == '__main__':
    ingest([int(y) for y in sys.argv[1:]] or [2023, 2024])
