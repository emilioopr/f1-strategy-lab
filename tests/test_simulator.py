import numpy as np
import pandas as pd
import pytest

from f1lab.simulator import (Circuit, candidates, monte_carlo, pit_stops, race_time, sc_stats,
                             stint_lengths, validate)


def circuit(sc_rate=0.0, **kw):
    params = {'fuel': -0.05, 'deg_SOFT': 0.10, 'deg_MEDIUM': 0.05, 'deg_HARD': 0.02,
              'off_SOFT': -0.6, 'off_MEDIUM': 0.0, 'off_HARD': 0.5,
              'life_SOFT': 30, 'life_MEDIUM': 40, 'life_HARD': 50} | kw
    return Circuit(name='X', total_laps=50, base=90.0, params=params, draws=pd.DataFrame([params]),
                   pit_loss=20.0, sc_ratio=0.5, sc_rate=sc_rate, sc_len=[3])


def test_rule_two_compounds():
    with pytest.raises(ValueError):
        validate(('HARD', 'HARD'), [25], 50)
    with pytest.raises(ValueError):
        validate(('MEDIUM', 'HARD'), [50], 50)     # parar en la última vuelta no es parar
    validate(('MEDIUM', 'HARD'), [25], 50)
    assert all(len(set(comps)) >= 2 for comps, _ in candidates(circuit()))


def test_stint_lengths_add_up():
    assert stint_lengths(np.array([20]), 50).tolist() == [20, 30]
    assert stint_lengths(np.array([[10, 30], [5, 45]]), 50).tolist() == [[10, 20, 20], [5, 40, 5]]


def test_race_time_matches_lap_by_lap_sum():
    c = circuit()
    comps, stops = ('MEDIUM', 'HARD'), (20,)
    p = c.params
    laps = [(lap, 'MEDIUM', lap) if lap <= 20 else (lap, 'HARD', lap - 20) for lap in range(1, 51)]
    expected = sum(c.base + p['fuel'] * lap + p[f'off_{k}'] + p[f'deg_{k}'] * age for lap, k, age in laps)
    assert race_time(c, comps, stops) == pytest.approx(expected + c.pit_loss)


def test_safety_car_makes_stop_cheaper():
    c_no, c_sc = circuit(sc_rate=0.0), circuit(sc_rate=1.0)
    no_sc = monte_carlo(c_no, [(('MEDIUM', 'HARD'), (25,))], n_sims=200).iloc[:, 0]
    always = monte_carlo(c_sc, [(('MEDIUM', 'HARD'), (25,))], n_sims=200).iloc[:, 0]
    # sin SC: exactamente la estrategia prevista
    assert np.allclose(no_sc, race_time(c_no, ('MEDIUM', 'HARD'), (25,)))
    # SC en todas las vueltas: el equipo reacciona y para en la 1ª vuelta neutral de la ventana (25 - 5 = 20),
    # y la parada cuesta pit_loss * sc_ratio = 10 s en vez de 20
    assert np.allclose(always, race_time(c_sc, ('MEDIUM', 'HARD'), (20,), pit_cost=10.0))


def test_pit_loss_and_sc_from_laps():
    # 3 pilotos a 90 s; AAA para en la vuelta 5 (entrada +5 s, salida +15 s) y hay SC en las vueltas 8-9
    rows = []
    for d in ['AAA', 'BBB', 'CCC']:
        for lap in range(1, 11):
            t = 90.0 + (5 if (d == 'AAA' and lap == 5) else 15 if (d == 'AAA' and lap == 6) else 0)
            rows.append(dict(year=2024, round=1, Driver=d, LapNumber=float(lap), LapTime=t,
                             PitInTime=1.0 if (d == 'AAA' and lap == 5) else np.nan,
                             PitOutTime=1.0 if (d == 'AAA' and lap == 6) else np.nan,
                             TrackStatus='4' if lap in (8, 9) else '1'))
    laps = pd.DataFrame(rows)
    stops = pit_stops(laps)
    assert stops['loss'].tolist() == [20.0] and not stops['neutral'].iloc[0]
    sc = sc_stats(laps).iloc[0]
    assert sc['events'] == 1 and sc['durations'] == [2]
