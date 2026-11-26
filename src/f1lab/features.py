"""Limpieza de vueltas y variables para el modelo de degradación.

Entrada: las tablas de ingest.py (laps, weather, races). Salida: una fila por vuelta LIMPIA con
lap_time, lap_number, tyre_life, compound, track_temp, circuit, driver, race_id.
"""
import pandas as pd

DRY = ['SOFT', 'MEDIUM', 'HARD']   # compuestos de seco; INTERMEDIATE y WET son de lluvia
OUTLIER = 1.07                     # vuelta > 107 % de la mediana de su stint = error, tráfico o daño


def load(con):
    """Lee las tres tablas de DuckDB como DataFrames de pandas."""
    laps = con.sql('SELECT * FROM laps').df()
    weather = con.sql('SELECT * FROM weather').df()
    races = con.sql('SELECT * FROM races').df()
    return laps, weather, races


def wet_races(laps, weather):
    """Carreras (year, round) con lluvia DURANTE la carrera o con algún neumático de mojado.

    weather_data cubre toda la sesión, también la previa: en Spielberg 2023 y 2024 solo llovió antes de la
    salida. Por eso solo cuentan las mediciones entre el inicio de la primera vuelta y el final de la última.
    """
    window = laps.groupby(['year', 'round']).agg(t0=('LapStartTime', 'min'), t1=('Time', 'max'))
    w = weather.join(window, on=['year', 'round'])
    rain = w.loc[(w['Rainfall'] == True) & w['Time'].between(w['t0'], w['t1']), ['year', 'round']]
    wet_tyres = laps.loc[laps['Compound'].isin(['INTERMEDIATE', 'WET']), ['year', 'round']]
    return set(map(tuple, pd.concat([rain, wet_tyres]).drop_duplicates().to_numpy()))


def add_track_temp(laps, weather):
    """Añade TrackTemp a cada vuelta: la medición de clima más cercana en el tiempo al final de la vuelta."""
    # merge_asof exige la columna de unión ordenada y sin nulos; las vueltas sin Time se quedan con NaN
    has_time = laps['Time'].notna()
    left = laps[has_time].reset_index().sort_values('Time')         # reset_index guarda el índice original
    right = weather[['year', 'round', 'Time', 'TrackTemp']].dropna().sort_values('Time')
    merged = pd.merge_asof(left, right, on='Time', by=['year', 'round'], direction='nearest')
    out = laps.copy()
    out['TrackTemp'] = merged.set_index('index')['TrackTemp']      # vuelve a casar por el índice original
    return out


def dirty_reasons(laps, wet=frozenset()):
    """Una columna booleana por motivo de descarte (True = la vuelta se descarta por ese motivo)."""
    race_key = pd.Series(list(zip(laps['year'], laps['round'])), index=laps.index)
    r = pd.DataFrame({
        'first_lap': laps['LapNumber'] == 1,                  # salida desde parado
        'pit_in': laps['PitInTime'].notna(),                  # vuelta de entrada a boxes
        'pit_out': laps['PitOutTime'].notna(),                # vuelta de salida de boxes
        'not_green': laps['TrackStatus'] != '1',              # amarilla, SC, VSC o roja (texto, puede ser '12')
        'not_accurate': laps['IsAccurate'] != True,           # != True también descarta los nulos
        'no_data': laps['LapTime'].isna() | laps['TyreLife'].isna() | ~laps['Compound'].isin(DRY),
        'wet_race': race_key.isin(wet),                        # carrera con lluvia: fuera entera
    })
    # Outliers: la mediana del stint se calcula SOLO con las vueltas que pasan los filtros anteriores.
    # Si no, las vueltas de SC (mucho más lentas) inflarían la mediana y el 107 % dejaría pasar vueltas malas
    ok = ~r.any(axis=1)
    stint = [laps['year'], laps['round'], laps['Driver'], laps['Stint']]
    median = laps['LapTime'].where(ok).groupby(stint).transform('median')   # where: NaN en las sucias
    r['outlier'] = laps['LapTime'] > OUTLIER * median
    return r


def clean(laps, weather, races):
    """Vueltas limpias con las variables del modelo, más la tabla de motivos (para contar qué se quita)."""
    laps = add_track_temp(laps, weather)
    reasons = dirty_reasons(laps, wet_races(laps, weather))
    keep = laps[~reasons.any(axis=1)].merge(races[['year', 'round', 'location']], on=['year', 'round'])
    out = pd.DataFrame({
        'race_id': keep['year'].astype(str) + '-' + keep['round'].astype(str).str.zfill(2),   # p. ej. 2024-16
        'year': keep['year'], 'round': keep['round'], 'circuit': keep['location'],
        'driver': keep['Driver'], 'team': keep['Team'], 'stint': keep['Stint'].astype(int),
        'compound': keep['Compound'], 'lap_number': keep['LapNumber'], 'tyre_life': keep['TyreLife'],
        'lap_time': keep['LapTime'], 'track_temp': keep['TrackTemp'],
    })
    return out, reasons
