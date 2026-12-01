import numpy as np
import pandas as pd

from f1lab.telemetry import align, corner_summary

LENGTH = 1000.0


def fake_lap(v1, v2, brake_from=None, n=401, length=LENGTH):
    # vuelta sintética: v1 m/s en la primera mitad, v2 m/s en la segunda; frena desde brake_from hasta 600 m
    d = np.linspace(0, length, n)
    half = length / 2
    t = np.where(d <= half, d / v1, half / v1 + (d - half) / v2)
    brake = (d >= brake_from) & (d < 600) if brake_from is not None else np.zeros(n, bool)
    return pd.DataFrame({'Distance': d, 'Seconds': t, 'Speed': np.where(d <= half, v1, v2) * 3.6,
                         'Throttle': 100.0, 'Brake': brake})


def test_delta_ends_at_lap_time_difference():
    a, b = fake_lap(50, 50), fake_lap(50, 100)   # B va al doble en la segunda mitad
    al = align(a, b)
    assert al['delta'].iloc[0] == 0
    assert np.isclose(al['delta'].iloc[-1], a['Seconds'].iloc[-1] - b['Seconds'].iloc[-1])   # 20 - 15 = 5 s
    assert al['a_faster'].iloc[0] and not al['a_faster'].iloc[-1]   # empatan al principio, A pierde al final


def test_lap_b_is_rescaled_to_a_length():
    # B "mide" 1010 m por error de integración: tras escalar debe acabar también en la meta de A
    a, b = fake_lap(50, 50), fake_lap(50, 50, length=1010)
    al = align(a, b)
    assert al['Distance'].iloc[-1] == LENGTH
    assert np.isclose(al['time_b'].iloc[-1], b['Seconds'].iloc[-1])


def test_corner_losses_add_up_and_braking_point():
    a, b = fake_lap(50, 50, brake_from=550), fake_lap(50, 100, brake_from=520)
    al = align(a, b)
    corners = pd.DataFrame({'Corner': ['T1', 'T2', 'T3'], 'apex': [200.0, 580.0, 900.0]})
    s = corner_summary(al, corners)
    assert np.isclose(s['time_lost_a'].sum(), al['delta'].iloc[-1])   # repartir la vuelta no pierde tiempo
    assert np.isclose(s.loc[0, 'time_lost_a'], 0)                     # T1 está en la mitad donde empatan
    t2 = s.loc[1]
    assert (t2.brake_m_a, t2.brake_m_b) == (550, 520)   # A frena 30 m más tarde
    assert s['brake_m_a'].isna().tolist() == [True, False, True]   # en T1 y T3 nadie frena
