import numpy as np
import pandas as pd

from f1lab.features import add_track_temp, clean, dirty_reasons, wet_races


def make_laps(n=10, year=2024, rnd=1, driver='AAA'):
    """Un stint limpio de n vueltas a 90 s; cada test le mete un defecto concreto."""
    return pd.DataFrame({
        'year': year, 'round': rnd, 'Driver': driver, 'Team': 'T', 'LapNumber': np.arange(1, n + 1.0),
        'LapTime': 90.0, 'Stint': 1.0, 'Compound': 'MEDIUM', 'TyreLife': np.arange(1, n + 1.0),
        'FreshTyre': True, 'PitInTime': np.nan, 'PitOutTime': np.nan, 'TrackStatus': '1',
        'IsAccurate': True, 'Time': 100.0 * np.arange(1, n + 1), 'LapStartTime': 100.0 * np.arange(n),
        'Position': 1.0,
    })


def make_weather(year=2024, rnd=1, rain=False):
    return pd.DataFrame({'year': year, 'round': rnd, 'Time': [0.0, 500.0, 1000.0],
                         'AirTemp': 25.0, 'TrackTemp': [30.0, 40.0, 50.0], 'Humidity': 50.0,
                         'Rainfall': [False, rain, False]})


def test_each_reason_flags_only_its_lap():
    laps = make_laps()
    laps.loc[2, 'PitInTime'] = 1.0
    laps.loc[3, 'PitOutTime'] = 1.0
    laps.loc[4, 'TrackStatus'] = '12'     # amarilla concatenada: también es sucia
    laps.loc[5, 'IsAccurate'] = False
    laps.loc[6, 'LapTime'] = 90.0 * 1.08  # > 107 % de la mediana
    laps.loc[7, 'Compound'] = 'UNKNOWN'
    r = dirty_reasons(laps)
    assert r['first_lap'].tolist() == [True] + [False] * 9
    expected = {'pit_in': 2, 'pit_out': 3, 'not_green': 4, 'not_accurate': 5, 'outlier': 6, 'no_data': 7}
    for reason, row in expected.items():
        assert r[reason].sum() == 1 and r[reason].iloc[row], reason
    assert not r.iloc[[1, 8, 9]].any(axis=None)   # las vueltas sin defecto pasan


def test_outlier_median_ignores_dirty_laps():
    # 5 vueltas de SC muy lentas: si contaran para la mediana, la vuelta de 95 s no sería outlier
    laps = make_laps(12)
    laps.loc[1:6, 'LapTime'] = 130.0
    laps.loc[1:6, 'TrackStatus'] = '4'
    laps.loc[9, 'LapTime'] = 97.0            # 97 / 90 = 1,078 > 1,07
    assert dirty_reasons(laps)['outlier'].iloc[9]


def test_wet_race_is_removed_entirely():
    laps = pd.concat([make_laps(rnd=1), make_laps(rnd=2), make_laps(rnd=3)], ignore_index=True)
    laps.loc[laps['round'] == 3, 'Compound'] = np.where(laps.loc[laps['round'] == 3, 'LapNumber'] < 5, 'INTERMEDIATE', 'MEDIUM')
    weather = pd.concat([make_weather(rnd=1), make_weather(rnd=2, rain=True), make_weather(rnd=3)])
    assert wet_races(laps, weather) == {(2024, 2), (2024, 3)}
    races = pd.DataFrame({'year': 2024, 'round': [1, 2, 3], 'location': ['A', 'B', 'C']})
    out, _ = clean(laps, weather, races)
    assert set(out['circuit']) == {'A'}       # lluvia (B) y neumático de mojado (C) fuera
    assert len(out) == 9                       # 10 vueltas menos la primera


def test_rain_outside_race_window_does_not_count():
    # las vueltas van de 0 a 1000 s; llueve solo a los 2000 s (después de la carrera), como en Spielberg
    weather = make_weather()
    weather = pd.concat([weather, weather.iloc[[0]].assign(Time=2000.0, Rainfall=True)])
    assert wet_races(make_laps(), weather) == set()


def test_track_temp_uses_nearest_measurement():
    laps = make_laps(10)                       # Time = 100, 200, ..., 1000
    out = add_track_temp(laps, make_weather())
    # 100 -> 0 s (30°), 300 -> 500 s está a 200 y 0 s a 300 -> 40°, 1000 -> 50°
    assert out['TrackTemp'].tolist()[:3] == [30.0, 30.0, 40.0]
    assert out['TrackTemp'].iloc[-1] == 50.0
    assert out.index.equals(laps.index)        # mismo orden y número de filas que la entrada
