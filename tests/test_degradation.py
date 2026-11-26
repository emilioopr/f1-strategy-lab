import numpy as np
import pandas as pd

from f1lab.degradation import fit_circuit, loro, mae

FUEL, DEG = -0.06, {'SOFT': 0.10, 'MEDIUM': 0.05, 'HARD': 0.02}
OFF = {'SOFT': -0.5, 'MEDIUM': 0.0, 'HARD': 0.4}


def synthetic(seed=0, noise=0.1, races=('2023-01', '2024-01'), circuit='X'):
    """Carreras de 50 vueltas con parámetros conocidos; cada piloto para en una vuelta distinta."""
    rng = np.random.default_rng(seed)
    rows = []
    for race in races:
        for d in range(16):
            pace = rng.normal(90, 0.5)                      # ritmo propio de cada coche
            stop = 15 + d                                   # vueltas de parada distintas: identifica fuel vs deg
            plan = [('SOFT', 'HARD'), ('MEDIUM', 'HARD'), ('HARD', 'MEDIUM'), ('MEDIUM', 'SOFT')][d % 4]
            for lap in range(2, 51):
                stint = 1 if lap <= stop else 2
                comp = plan[stint - 1]
                life = lap if stint == 1 else lap - stop
                t = pace + OFF[comp] + FUEL * lap + DEG[comp] * life + rng.normal(0, noise)
                rows.append(dict(race_id=race, circuit=circuit, driver=f'D{d}', stint=stint, compound=comp,
                                 lap_number=float(lap), tyre_life=float(life), lap_time=t))
    return pd.DataFrame(rows)


def test_recovers_known_parameters():
    p = fit_circuit(synthetic())
    assert abs(p['fuel'] - FUEL) < 0.005
    for c in DEG:
        assert abs(p[f'deg_{c}'] - DEG[c]) < 0.005, c
        assert abs(p[f'off_{c}'] - OFF[c]) < 0.05, c


def test_model_beats_baseline_out_of_sample():
    pred = loro(synthetic())
    res = mae(pred).iloc[0]
    assert res['model'] < res['baseline']
    assert res['model'] < 0.1   # con ruido de 0,1 s el MAE ideal es ~0,08
