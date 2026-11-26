"""Simulador de estrategias Monte Carlo.

Tiempo de carrera de una estrategia = suma vuelta a vuelta de
    base + fuel * vuelta + offset[compuesto] + deg[compuesto] * edad_neumático
más la pérdida de cada parada. La suma de cada stint tiene fórmula cerrada (n vueltas con edad 1..n):
    n * offset + deg * n(n+1)/2
así que simular miles de carreras es solo aritmética con arrays, sin bucles por vuelta.

Incertidumbre (Monte Carlo): en cada carrera simulada se sortea
- un juego de parámetros del bootstrap de degradation.py (fuel, deg y offsets van juntos: son coherentes entre sí)
- si hay safety car / VSC y cuándo. Parar con la pista neutralizada cuesta menos, y si el SC llega cerca de la
  parada prevista, el equipo adelanta o retrasa la parada a esa vuelta (regla simple, ver REACT).
Todas las estrategias se evalúan con los MISMOS sorteos (números aleatorios comunes): así las diferencias
entre estrategias se deben a la estrategia, no a la suerte de cada una.

Simplificaciones: sin tráfico, adelantamientos, lluvia ni vueltas lentas detrás del SC; neumáticos nuevos en
cada stint; degradación lineal (sin "cliff"); sin límite de juegos de neumáticos.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from f1lab.degradation import MIN_LAPS, bootstrap, fit_circuit
from f1lab.features import DRY

NEUTRAL = ('4', '6')   # códigos de TrackStatus: 4 safety car, 6 VSC
PRIOR_LAPS = 200       # suavizado de la prob. de SC hacia la media global (2 carreras por circuito son pocas)
REACT = 5              # si hay SC/VSC hasta 5 vueltas antes o después de la parada prevista, se para en el SC
MIN_STINT = 5          # stint mínimo al generar candidatas
WINDOW_S = 1.0         # ventana óptima: vueltas de parada cuyo tiempo esperado está a < 1 s del mejor


# ---------- parámetros estimados de los datos ----------

def pit_stops(laps):
    """Una fila por parada con su pérdida: (vuelta de entrada + salida) del que para, menos la mediana de
    esas mismas dos vueltas de los pilotos que no paran en ellas. Funciona igual en verde y con SC: con SC
    todos van lentos, y lo que queda es lo que realmente cuesta parar."""
    df = laps.sort_values(['year', 'round', 'Driver', 'LapNumber']).copy()
    nxt = df.groupby(['year', 'round', 'Driver'])
    df['next_time'] = nxt['LapTime'].shift(-1)
    df['next_lap'] = nxt['LapNumber'].shift(-1)
    df['next_status'] = nxt['TrackStatus'].shift(-1).fillna('')
    df['next_pit'] = nxt['PitInTime'].shift(-1).notna() | nxt['PitOutTime'].shift(-1).notna()
    df['pair'] = df['LapTime'] + df['next_time']
    consecutive = df['next_lap'] == df['LapNumber'] + 1
    status = df['TrackStatus'].fillna('') + df['next_status']
    stop = df['PitInTime'].notna() & consecutive & ~status.str.contains('5')   # roja: cambio gratis, fuera
    normal = consecutive & df['PitInTime'].isna() & df['PitOutTime'].isna() & ~df['next_pit']
    ref = df[normal].groupby(['year', 'round', 'LapNumber'])['pair'].median().rename('ref')
    out = df[stop].join(ref, on=['year', 'round', 'LapNumber'])
    out['loss'] = out['pair'] - out['ref']
    out['neutral'] = status[stop].apply(lambda s: any(c in s for c in NEUTRAL))
    return out[['year', 'round', 'Driver', 'LapNumber', 'loss', 'neutral']].dropna()


def neutral_laps(laps):
    """Por carrera y vuelta: True si algún piloto tuvo SC o VSC en esa vuelta."""
    flag = laps['TrackStatus'].fillna('').apply(lambda s: any(c in s for c in NEUTRAL))
    return flag.groupby([laps['year'], laps['round'], laps['LapNumber']]).any()


def sc_stats(laps):
    """Por carrera: nº de neutralizaciones (rachas de vueltas con SC/VSC), vueltas y duración de cada una."""
    rows = []
    for (year, rnd), s in neutral_laps(laps).groupby(level=[0, 1]):
        s = s.droplevel([0, 1]).sort_index()
        starts = s & ~s.shift(1, fill_value=False)                 # vuelta neutral cuya anterior no lo era
        run_id = starts.cumsum()[s]                                # número de racha de cada vuelta neutral
        rows.append({'year': year, 'round': rnd, 'laps': len(s), 'events': int(starts.sum()),
                     'durations': run_id.value_counts().tolist()})
    return pd.DataFrame(rows)


@dataclass
class Circuit:
    """Todo lo que el simulador necesita de un circuito."""
    name: str
    total_laps: int
    base: float          # tiempo de vuelta "de referencia" sin combustible ni desgaste (s)
    params: dict         # fuel, deg_X, off_X, life_X (estimación puntual)
    draws: pd.DataFrame  # bootstrap de params: una fila por sorteo
    pit_loss: float      # pérdida de una parada en verde (s)
    sc_ratio: float      # pérdida con SC/VSC / pérdida en verde
    sc_rate: float       # prob. de que empiece una neutralización en una vuelta dada
    sc_len: list         # duraciones observadas (vueltas) para sortear
    compounds: tuple = tuple(DRY)   # compuestos con datos suficientes en este circuito (no extrapolar)


def build_circuit(clean, laps, races, circuit, exclude=None, n_boot=200, seed=0):
    """Estima los parámetros de un circuito. exclude=race_id deja fuera una carrera (validación honesta).

    clean: vueltas limpias (features.clean); laps: vueltas crudas de carreras en seco (para paradas y SC).
    """
    races = races.assign(race_id=races['year'].astype(str) + '-' + races['round'].astype(str).str.zfill(2))
    laps = laps.merge(races[['year', 'round', 'race_id', 'location']], on=['year', 'round'])
    if exclude is not None:
        clean, laps = clean[clean['race_id'] != exclude], laps[laps['race_id'] != exclude]
    mine = clean[clean['circuit'] == circuit]
    if mine.empty:
        raise ValueError(f'no training data for {circuit}')
    # Compuesto con pocos datos en este circuito: se usa el valor del resto de circuitos (mediana)
    fallback = pd.DataFrame({c: fit_circuit(g) for c, g in clean.groupby('circuit')}).T.median()
    params = pd.Series(fit_circuit(mine)).fillna(fallback)
    draws = bootstrap(mine, n=n_boot, seed=seed).fillna(params)
    shape = params['fuel'] * mine['lap_number'] + mine['compound'].map(
        {c: params[f'off_{c}'] for c in DRY}) + mine['compound'].map({c: params[f'deg_{c}'] for c in DRY}) * mine['tyre_life']
    stops = pit_stops(laps).merge(races[['year', 'round', 'location']], on=['year', 'round'])
    green = stops[~stops['neutral']].groupby('location')['loss'].median()
    ratio = (stops[stops['neutral']]['loss'] / stops[stops['neutral']]['location'].map(green)).median()
    sc = sc_stats(laps).merge(races[['year', 'round', 'location']], on=['year', 'round'])
    global_rate = sc['events'].sum() / sc['laps'].sum()
    here = sc[sc['location'] == circuit]
    return Circuit(
        name=circuit,
        total_laps=int(races.loc[races['location'] == circuit, 'total_laps'].max()),
        base=float((mine['lap_time'] - shape).median()),
        params=params.to_dict(), draws=draws,
        pit_loss=float(green.get(circuit, green.median())), sc_ratio=float(ratio),
        sc_rate=float((here['events'].sum() + PRIOR_LAPS * global_rate) / (here['laps'].sum() + PRIOR_LAPS)),
        sc_len=[d for ds in sc['durations'] for d in ds],
        # un compuesto sin apenas vueltas aquí tendría deg y offset prestados de otros circuitos: fuera
        compounds=tuple(k for k in DRY if (mine['compound'] == k).sum() >= MIN_LAPS),
    )


# ---------- estrategias ----------

def validate(compounds, stops, total_laps):
    """Regla de seco: al menos 2 compuestos distintos. Paradas crecientes y dentro de la carrera."""
    if len(set(compounds)) < 2:
        raise ValueError('dry race: must use at least two different compounds')
    if len(stops) != len(compounds) - 1:
        raise ValueError('need one stop between each pair of stints')
    if list(stops) != sorted(set(stops)) or not all(1 <= s < total_laps for s in stops):
        raise ValueError('stops must be increasing laps inside the race')


def stint_lengths(stops, total_laps):
    """Paradas al final de las vueltas `stops` -> vueltas de cada stint. Ej.: (20,), 50 -> [20, 30]."""
    edges = np.concatenate([np.zeros_like(stops[..., :1]), stops,
                            np.full_like(stops[..., :1], total_laps)], axis=-1)
    return np.diff(edges, axis=-1)


def race_time(c: Circuit, compounds, stops, p=None, pit_cost=None):
    """Tiempo total (s) de una estrategia. p y pit_cost pueden ser arrays (una entrada por simulación)."""
    p = c.params if p is None else p
    stops = np.asarray(stops)
    n = stint_lengths(stops, c.total_laps)
    L = c.total_laps
    total = c.base * L + p['fuel'] * L * (L + 1) / 2   # igual para todas las estrategias
    for i, comp in enumerate(compounds):
        ni = n[..., i]
        total = total + ni * p[f'off_{comp}'] + p[f'deg_{comp}'] * ni * (ni + 1) / 2
    if pit_cost is None:
        pit_cost = c.pit_loss * (len(compounds) - 1)
    return total + pit_cost


def candidates(c: Circuit, max_stops=2):
    """Todas las estrategias de 1 y 2 paradas que cumplen la regla, con stints de MIN_STINT vueltas como
    mínimo y sin pasar de la edad máxima vista en los datos para ese compuesto (no extrapolar)."""
    out = []
    L = c.total_laps
    for k in range(2, max_stops + 2):
        for comps in product(c.compounds, repeat=k):
            if len(set(comps)) < 2:
                continue
            for stops in product(range(MIN_STINT, L - MIN_STINT + 1), repeat=k - 1):
                n = stint_lengths(np.array(stops), L)
                if list(stops) != sorted(set(stops)) or n.min() < MIN_STINT:
                    continue
                if all(ni <= c.params[f'life_{comp}'] for ni, comp in zip(n, comps)):
                    out.append((comps, stops))
    return out


def best_per_sequence(c: Circuit, strategies):
    """Para cada juego de compuestos, sus mejores vueltas de parada (sin SC, parámetros medios) y la
    ventana: rango de cada parada entre las combinaciones a menos de WINDOW_S del mejor.

    En este modelo lineal el ORDEN de los stints no cambia el tiempo (el combustible es igual para todas las
    estrategias y cada stint suma lo mismo vaya donde vaya), así que M-H y H-M empatan: se agrupan.
    """
    df = pd.DataFrame(strategies, columns=['compounds', 'stops'])
    df['time'] = [race_time(c, comps, stops) for comps, stops in strategies]
    df['set'] = df['compounds'].map(lambda x: tuple(sorted(x)))
    rows = []
    for _, g in df.groupby('set'):
        best = g.loc[g['time'].idxmin()]
        same = g[g['compounds'] == best['compounds']]   # la ventana, con el mismo orden que la mejor
        near = np.array(same.loc[same['time'] <= best['time'] + WINDOW_S, 'stops'].tolist())
        rows.append({'compounds': best['compounds'], 'stops': best['stops'], 'time': best['time'],
                     'window': [(int(lo), int(hi)) for lo, hi in zip(near.min(0), near.max(0))]})
    return pd.DataFrame(rows).sort_values('time', ignore_index=True)


def label(compounds, stops):
    return '-'.join(x[0] for x in compounds) + ' @' + ','.join(str(int(s)) for s in stops)


# ---------- Monte Carlo ----------

def sample_neutral(c: Circuit, n_sims, rng):
    """Matriz (n_sims, total_laps) de booleanos: True = vuelta con SC/VSC."""
    L = c.total_laps
    neutral = np.zeros((n_sims, L), dtype=bool)
    starts = rng.random((n_sims, L)) < c.sc_rate
    lengths = rng.choice(c.sc_len, size=(n_sims, L))
    for i, lap in zip(*np.nonzero(starts)):    # pocas neutralizaciones por carrera: el bucle es barato
        neutral[i, lap:lap + lengths[i, lap]] = True
    return neutral


def monte_carlo(c: Circuit, strategies, n_sims=2000, seed=0):
    """Distribución de tiempos (n_sims x estrategias), con los mismos sorteos para todas."""
    rng = np.random.default_rng(seed)
    draws = c.draws.iloc[rng.integers(len(c.draws), size=n_sims)].reset_index(drop=True)
    p = {k: draws[k].to_numpy() for k in draws.columns}
    neutral = sample_neutral(c, n_sims, rng)
    L = c.total_laps
    rows = np.arange(n_sims)
    out = {}
    for comps, stops in strategies:
        validate(comps, list(stops), L)
        actual = np.empty((n_sims, len(stops)), dtype=int)
        cost = np.zeros(n_sims)
        prev = np.zeros(n_sims, dtype=int)
        for j, s in enumerate(stops):
            # ¿hay SC/VSC entre s-REACT y s+REACT? -> parar en la primera vuelta neutral de esa ventana
            lo, hi = max(s - REACT, 1), min(s + REACT, L - 1)
            win = neutral[:, lo - 1:hi]                     # columna 0 = vuelta lo (las vueltas empiezan en 1)
            moved = np.where(win.any(1), lo + win.argmax(1), s)
            moved = np.where(moved > prev, moved, s)        # nunca antes de la parada anterior
            actual[:, j] = moved
            is_neutral = neutral[rows, moved - 1]
            cost += np.where(is_neutral, c.pit_loss * c.sc_ratio, c.pit_loss)
            prev = moved
        out[label(comps, stops)] = race_time(c, comps, actual, p=p, pit_cost=cost)
    return pd.DataFrame(out)


def real_strategies(laps, year, rnd):
    """Estrategia real de cada piloto que terminó todas las vueltas: compuestos por stint y vueltas de parada."""
    race = laps[(laps['year'] == year) & (laps['round'] == rnd)]
    total = race['LapNumber'].max()
    rows = []
    for drv, g in race.sort_values('LapNumber').groupby('Driver'):
        if g['LapNumber'].max() < total:
            continue   # doblado o abandono: su estrategia no es comparable
        comps = tuple(g.groupby('Stint')['Compound'].agg(lambda s: s.mode()[0]))
        stops = tuple(int(x) for x in g.loc[g['PitInTime'].notna() & (g['LapNumber'] < total), 'LapNumber'])
        if len(stops) == len(comps) - 1 and set(comps) <= set(DRY):
            rows.append({'driver': drv, 'position': g['Position'].iloc[-1], 'compounds': comps, 'stops': stops})
    return pd.DataFrame(rows).sort_values('position', ignore_index=True)
