"""Modelo de tiempo por vuelta: regresión lineal con efectos fijos, un ajuste por circuito.

    lap_time = FE[carrera, piloto] + offset[carrera, compuesto] + fuel[circuito] * lap_number
               + deg[circuito, compuesto] * tyre_life

- FE (efecto fijo) por piloto y carrera: absorbe el ritmo del coche/piloto ese día.
  NO por stint: dentro de un stint lap_number y tyre_life suben a la vez (+1 por vuelta) y serían
  indistinguibles. Al parar, tyre_life vuelve a 1 y lap_number sigue: eso separa combustible de desgaste.
- offset por carrera y compuesto: el blando es más rápido de partida (a edad 0).
- fuel: s/vuelta que se gana al quemar combustible (incluye también la evolución de la pista).
- deg: s/vuelta que se pierde por cada vuelta de edad del neumático. Es lo que buscamos.

Todos los parámetros son de una carrera o de un circuito, así que ajustar cada circuito por separado da
exactamente lo mismo que un modelo global gigante, y es mucho más rápido.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from f1lab.features import DRY

MIN_LAPS = 50   # vueltas mínimas de un compuesto en un circuito para fiarnos de su deg; si no, media global


def design(df):
    """Matriz X del modelo (una columna por parámetro) para las vueltas de UN circuito."""
    fe = pd.get_dummies(df['race_id'] + '|' + df['driver'], prefix='fe', dtype=float)
    # Offset de compuesto por carrera, quitando el compuesto más usado de cada carrera (referencia = 0).
    # Si no se quita uno, las columnas de compuesto suman lo mismo que las de FE (trampa de las dummies)
    ref = df.groupby('race_id')['compound'].agg(lambda s: s.mode()[0])
    off = pd.get_dummies(df['race_id'] + '|' + df['compound'], prefix='off', dtype=float)
    off = off.drop(columns=[f'off_{r}|{k}' for r, k in ref.items()])
    X = pd.concat([fe, off], axis=1)
    X['fuel'] = df['lap_number']
    for c in DRY:
        if (df['compound'] == c).any():
            X[f'deg_{c}'] = df['tyre_life'] * (df['compound'] == c)   # tyre_life solo en las vueltas de ese compuesto
    return X


def fit_circuit(df):
    """Ajusta un circuito y devuelve sus parámetros: fuel, y por compuesto deg, offset (vs MEDIUM) y n."""
    X = design(df)
    model = LinearRegression(fit_intercept=False).fit(X, df['lap_time'])   # sin intercepto: lo ponen los FE
    coef = pd.Series(model.coef_, index=X.columns)
    out = {'fuel': coef['fuel']}
    for c in DRY:
        n = int((df['compound'] == c).sum())
        out[f'n_{c}'] = n
        out[f'deg_{c}'] = coef.get(f'deg_{c}', np.nan) if n >= MIN_LAPS else np.nan
        out[f'life_{c}'] = df.loc[df['compound'] == c, 'tyre_life'].max()   # edad máxima vista (no extrapolar)
        # offset frente a MEDIUM, promediado entre carreras donde se usaron ambos (el de referencia vale 0)
        # (los dos compuestos con datos suficientes en esa carrera: si no, el offset es ruido)
        diffs = [coef.get(f'off_{r}|{c}', 0.0) - coef.get(f'off_{r}|MEDIUM', 0.0)
                 for r, g in df.groupby('race_id')
                 if min((g['compound'] == c).sum(), (g['compound'] == 'MEDIUM').sum()) >= MIN_LAPS / 2]
        out[f'off_{c}'] = np.mean(diffs) if diffs else np.nan
    return out


def fit_all(df):
    """Una fila de parámetros por circuito. Los NaN (pocos datos) se rellenan con la mediana del resto."""
    table = pd.DataFrame({c: fit_circuit(g) for c, g in df.groupby('circuit')}).T
    return table.fillna(table.median())


def bootstrap(df, n=200, seed=0):
    """Incertidumbre de los parámetros de un circuito: remuestrea pilotos-carrera enteros (clústeres).

    Remuestrear vueltas sueltas subestimaría la incertidumbre: las vueltas de un mismo stint están
    correlacionadas (mismo coche, mismo piloto, mismo día). Devuelve un DataFrame con n filas de parámetros.
    """
    rng = np.random.default_rng(seed)
    key = df['race_id'] + '|' + df['driver']
    groups = {k: g for k, g in df.groupby(key)}
    keys = list(groups)
    draws = []
    for _ in range(n):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        # un mismo piloto elegido 2 veces cuenta como 2 pilotos distintos (si no, compartirían FE)
        sample = pd.concat([groups[keys[i]].assign(driver=lambda g, j=j: g['driver'] + f'#{j}')
                            for j, i in enumerate(pick)])
        draws.append(fit_circuit(sample))
    return pd.DataFrame(draws)


def shape(df, params):
    """Parte del tiempo de vuelta que explica el modelo dentro de un stint: combustible + desgaste."""
    fuel = df['circuit'].map(params['fuel'])
    deg = pd.Series([params.at[c, f'deg_{k}'] for c, k in zip(df['circuit'], df['compound'])], index=df.index)
    return fuel * df['lap_number'] + deg * df['tyre_life']


def stint_key(df):
    return [df['race_id'], df['driver'], df['stint']]


def loro(df):
    """Leave-one-race-out: cada carrera se predice con parámetros ajustados SIN ella.

    El nivel de cada stint (lo rápido que va ese coche ese día) sale de la mediana del propio stint, igual
    que en el baseline. Así la comparación es justa: la diferencia está solo en la FORMA dentro del stint,
    que el modelo aprende de las otras carreras (el mismo circuito en el otro año, o la media global).
    """
    out = []
    for race, test in df.groupby('race_id'):
        params = fit_all(df[df['race_id'] != race])
        if test['circuit'].iloc[0] not in params.index:   # circuito sin otro año: se usa la mediana global
            params.loc[test['circuit'].iloc[0]] = params.median()
        s = shape(test, params)
        level = (test['lap_time'] - s).groupby(stint_key(test)).transform('median')
        out.append(test.assign(pred_model=s + level,
                               pred_baseline=test['lap_time'].groupby(stint_key(test)).transform('median')))
    return pd.concat(out)


def mae(pred, by=None):
    """MAE en s/vuelta del modelo y del baseline, global o por grupo."""
    err = pred.assign(model=(pred['lap_time'] - pred['pred_model']).abs(),
                      baseline=(pred['lap_time'] - pred['pred_baseline']).abs())
    cols = ['model', 'baseline']
    res = err[cols].mean().to_frame().T if by is None else err.groupby(by)[cols].mean()
    return res.assign(improvement=1 - res['model'] / res['baseline'])
