"""Fase 1 · Comparador de vueltas: el código de notebooks/01_comparador.ipynb como funciones."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'data' / 'cache'
STEP = 5           # metros entre puntos de la rejilla común
N_MINI = 25        # mini-sectores para el mapa "quién va más rápido"
CHANNELS = ['Speed', 'Throttle', 'Brake']


@dataclass
class Comparison:
    driver_a: str
    driver_b: str
    lap_time_a: float      # s
    lap_time_b: float      # s
    aligned: pd.DataFrame  # una fila cada STEP m: tiempo, canales y delta (A - B)
    corners: pd.DataFrame  # resumen por curva

    @property
    def lap_diff(self):
        # positivo = A más lento
        return self.lap_time_a - self.lap_time_b


def align(tel_a, tel_b, step=STEP):
    """Pone dos telemetrías en una rejilla de distancia común; delta = tiempo A - tiempo B en cada metro.

    tel_* necesita Distance (m), Seconds (desde el inicio de la vuelta) y los CHANNELS.
    """
    lap_length = tel_a['Distance'].max()   # la vuelta de A es la referencia
    # cada vuelta "mide" distinto (Distance se integra de la velocidad): escalamos B a la longitud de A
    dist_b = tel_b['Distance'] / tel_b['Distance'].max() * lap_length
    grid = np.append(np.arange(0, lap_length, step), lap_length)   # el último punto cae justo en meta
    out = pd.DataFrame({'Distance': grid})
    for name, tel, dist in [('a', tel_a, tel_a['Distance']), ('b', tel_b, dist_b)]:
        out[f'time_{name}'] = np.interp(grid, dist, tel['Seconds'])
        for ch in CHANNELS:
            # Brake es bool: a float para interpolar (queda entre 0 y 1)
            out[f'{ch.lower()}_{name}'] = np.interp(grid, dist, tel[ch].astype(float))
        if 'X' in tel and name == 'a':   # trazada de A para dibujar el mapa
            out['X'] = np.interp(grid, dist, tel['X'])
            out['Y'] = np.interp(grid, dist, tel['Y'])
    out['delta'] = out['time_a'] - out['time_b']   # sube = A pierde, baja = A gana
    # mini-sector de cada punto y quién es más rápido en él
    out['mini'] = np.minimum((grid / lap_length * N_MINI).astype(int), N_MINI - 1)
    lost_by_a = out['delta'].diff().fillna(0).groupby(out['mini']).sum()
    out['a_faster'] = out['mini'].map(lost_by_a <= 0)
    return out


def corner_segments(apex, lap_length):
    """Cada curva posee el tramo entre los puntos medios con sus vecinas: la vuelta queda repartida sin huecos."""
    apex = np.asarray(apex, dtype=float)
    mids = (apex[:-1] + apex[1:]) / 2
    return np.concatenate([[0], mids]), np.concatenate([mids, [lap_length]])


def corner_summary(aligned, corners):
    """Por curva: velocidad mínima, primer metro de frenada antes del vértice y tiempo perdido por A.

    corners necesita Corner (etiqueta) y apex (m). time_lost_a positivo = A pierde en esa curva.
    """
    lap_length = aligned['Distance'].iloc[-1]
    start, end = corner_segments(corners['apex'], lap_length)
    d, delta = aligned['Distance'].to_numpy(), aligned['delta'].to_numpy()
    rows = []
    for c, s, e in zip(corners.itertuples(), start, end):
        seg = aligned[(d >= s) & (d < e)]
        approach = seg[seg['Distance'] <= c.apex]   # solo la entrada a la curva
        row = {'corner': c.Corner, 'apex_m': c.apex, 'start_m': s, 'end_m': e}
        for name in 'ab':
            row[f'min_speed_{name}'] = seg[f'speed_{name}'].min()
            braking = approach[approach[f'brake_{name}'] >= 0.5]
            row[f'brake_m_{name}'] = braking['Distance'].iloc[0] if len(braking) else np.nan   # NaN = sin frenar
        row['time_lost_a'] = np.interp(e, d, delta) - np.interp(s, d, delta)
        rows.append(row)
    return pd.DataFrame(rows)


def _lap_telemetry(lap):
    # get_telemetry() cubre la vuelta de meta a meta (get_car_data() acaba ~0,1 s antes y falsea el delta final)
    tel = lap.get_telemetry()
    tel['Seconds'] = tel['Time'].dt.total_seconds()
    return tel


def compare_laps(year, gp, session='Q', driver_a='NOR', driver_b='LEC'):
    """Compara la vuelta más rápida de dos pilotos en una sesión. Descarga con FastF1 (necesita .env de F1TV)."""
    import fastf1
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    CACHE.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=CACHE)
    ses = fastf1.get_session(year, gp, session)
    ses.load(weather=False, messages=False)

    laps = [ses.laps.pick_drivers(d).pick_fastest() for d in (driver_a, driver_b)]
    if any(lap is None or pd.isna(lap['LapTime']) for lap in laps):
        raise ValueError(f'sin vuelta válida para {driver_a} o {driver_b} en {year} {gp} {session}')
    aligned = align(*(_lap_telemetry(lap) for lap in laps))

    info = ses.get_circuit_info().corners
    corners = pd.DataFrame({'Corner': 'T' + info['Number'].astype(str) + info['Letter'].fillna(''),
                            'apex': info['Distance'].to_numpy()})
    return Comparison(driver_a, driver_b,
                      laps[0]['LapTime'].total_seconds(), laps[1]['LapTime'].total_seconds(),
                      aligned, corner_summary(aligned, corners))
