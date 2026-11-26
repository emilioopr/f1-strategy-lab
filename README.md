# F1 Strategy Lab

Plataforma que analiza carreras de F1, modela la degradación de neumáticos, simula estrategias de boxes y responde preguntas con un agente LLM.

## Puesta en marcha

Requiere Python 3.13 y una cuenta de Formula 1 con **F1TV** activa: el servidor de cronometraje de la F1 rechaza (401) las peticiones sin login.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # y rellena F1_USERNAME y F1_PASSWORD
```

La caché de FastF1 se guarda en `data/cache` (fuera de git). La primera carga de una sesión tarda minutos; las siguientes, segundos.

```powershell
$env:PYTHONPATH = "src"
python -m f1lab.ingest 2023 2024   # descarga las carreras a data/f1.duckdb (~1 min por carrera la primera vez)
python -m pytest                   # tests de limpieza, modelo y simulador
```

## Estado

| Fase | Estado | Dónde |
|---|---|---|
| 0 · Entorno y exploración | ✅ | `notebooks/00_exploracion.ipynb` |
| 1 · Comparador de vueltas | 🟡 notebook hecho; falta pasarlo a `telemetry.py` con tests | `notebooks/01_comparador.ipynb` |
| 2 · Datos y modelo de degradación | ✅ (versión lineal, ver Limitaciones) | `src/f1lab/{ingest,features,degradation}.py`, `notebooks/02_degradacion.ipynb` |
| 3 · Simulador de estrategias | ✅ | `src/f1lab/simulator.py`, `notebooks/03_simulador.ipynb` |
| 4–7 · API, agente, AWS, documentación | ⬜ | |

## Diccionario de datos

Fuente: [FastF1](https://docs.fastf1.dev/) 3.9.2. Explorado en `notebooks/00_exploracion.ipynb` con Monza 2024.

### `session.laps`: una fila por piloto y vuelta

| Columna | Tipo | Significado | Cuidado |
|---|---|---|---|
| `Driver` | str | Código de 3 letras del piloto (`LEC`, `VER`…) | |
| `LapNumber` | float | Número de vuelta, desde 1 | Float (no int) porque admite huecos. Aproxima el combustible restante |
| `LapTime` | timedelta | Tiempo de la vuelta | Duración, no número: usar `.dt.total_seconds()`. Puede ser `NaT` |
| `Compound` | str | Compuesto: `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET` | |
| `TyreLife` | float | Vueltas que lleva ese juego de neumáticos | Cuenta vueltas previas (p. ej. de clasificación) si el juego era usado |
| `Stint` | float | Número de tanda: 1 hasta la primera parada, 2 después… | |
| `PitInTime` | timedelta | Instante de la sesión en que entra a boxes | Es un **instante**, no la duración de la parada. `NaT` si no entra |
| `PitOutTime` | timedelta | Instante de la sesión en que sale de boxes | La vuelta de salida es la que más tiempo pierde |
| `TrackStatus` | str | Estado de pista durante la vuelta: `1` verde, `2` amarilla, `4` safety car, `5` roja, `6` VSC, `7` fin de VSC | **Texto**, y concatena códigos si hubo varios (`'12'`). Limpia = exactamente `'1'` |
| `IsAccurate` | bool | Si FastF1 considera fiable el tiempo | Ya es `False` en la vuelta 1 y en las de boxes |

### Vueltas sucias (criterios de limpieza)

Una vuelta se descarta si cumple **cualquiera** de estas condiciones: `LapNumber == 1`, `PitInTime` o `PitOutTime` no nulos, `TrackStatus != '1'` o `IsAccurate == False`. En Monza 2024: 81 de 1008 vueltas (8 %).

### Telemetría de una vuelta: `lap.get_car_data().add_distance()`

Unas 4 muestras por segundo (305 en la vuelta rápida de Leclerc).

| Columna | Tipo | Significado |
|---|---|---|
| `Speed` | float | Velocidad (km/h) |
| `RPM` | float | Revoluciones del motor |
| `nGear` | int | Marcha engranada (1–8) |
| `Throttle` | float | Acelerador, 0–100 % |
| `Brake` | bool | Freno pisado o no (no es presión) |
| `DRS` | int | Código de estado del DRS (no es un simple abierto/cerrado) |
| `Distance` | float | Metros desde el inicio de la vuelta (la añade `add_distance()`) |

`X`, `Y` y `Z` (posición) vienen en otro canal; `lap.get_telemetry()` junta ambos interpolando. Las unidades de X/Y parecen décimas de metro (deducido del tamaño del circuito, sin confirmar).

### `session.weather_data`: aproximadamente una fila por minuto

| Columna | Tipo | Significado |
|---|---|---|
| `Time` | timedelta | Instante de la sesión |
| `AirTemp` / `TrackTemp` | float | Temperatura del aire / de la pista (°C) |
| `Humidity` | float | Humedad relativa (%) |
| `Pressure` | float | Presión (mbar) |
| `Rainfall` | bool | Si llueve |
| `WindSpeed` / `WindDirection` | float | Viento (m/s) y dirección (°) |

Para cruzarlo con las vueltas hay que buscar la medición más cercana en el tiempo (`pd.merge_asof`).

### Base de datos `data/f1.duckdb` (la genera `ingest.py`)

| Tabla | Una fila por | Notas |
|---|---|---|
| `races` | carrera | `year`, `round`, `event`, `location` (circuito), `total_laps` |
| `laps` | piloto y vuelta | Las columnas de `session.laps` de arriba más `Team`, `FreshTyre`, `Time`, `LapStartTime`, `Position`. **Duraciones e instantes en segundos** (float) |
| `weather` | medición (~1/min) | `Time` en segundos, `AirTemp`, `TrackTemp`, `Humidity`, `Rainfall` |
| `skipped` | carrera fallida | motivo del error, para no fallar en silencio |

Volver a descargar una carrera la **reemplaza** (borrar + insertar en una transacción), no la duplica.

## Resultados

Todas las cifras salen de ejecutar `notebooks/02_degradacion.ipynb` y `notebooks/03_simulador.ipynb` con las 46 carreras de 2023 y 2024.

### Fase 2 · Degradación

**Datos.** De 51.024 vueltas quedan 35.773 limpias (70 %). Además de los criterios de arriba, se quitan las vueltas a más del
107 % de la mediana de su stint (3.317) y 8 carreras enteras con lluvia durante la carrera o con neumáticos de mojado (9.458 vueltas).

**Modelo.** Regresión lineal con efectos fijos, ajustada por circuito con scikit-learn:

```
lap_time = FE[carrera, piloto] + offset[carrera, compuesto] + fuel[circuito] · lap_number + deg[circuito, compuesto] · tyre_life
```

El efecto fijo es por piloto y carrera, no por stint: dentro de un stint `lap_number` y `tyre_life` suben a la vez y no se pueden
separar. Lo que las separa es la parada (la edad vuelve a 1 y la vuelta sigue).

| Comprobación | Resultado |
|---|---|
| Degradación positiva | 54 de 56 combinaciones circuito-compuesto (96 %); las 2 negativas tienen un intervalo bootstrap que cruza 0 |
| Combustible negativo (el coche va más rápido al vaciarse) | 23 de 23 circuitos, de −0,03 a −0,09 s/vuelta |
| MEDIUM > HARD | 16 de 22 circuitos |
| SOFT > MEDIUM | 5 de 10 circuitos: **no se cumple**. Sesgo de selección (el SOFT solo se usa en stints cortos, 10,4 vueltas de media frente a 23,8 del HARD, y cuando no se va a degradar), pocos datos y gestión del piloto. Detalle en el notebook |
| Ejemplo de la fase 0 (HARD de Leclerc, Monza 2024) | Pendiente ingenua −0,008 s/vuelta ("mejora con la edad"); el modelo lo separa en combustible −0,049 y degradación +0,054 |

![Degradación por circuito](docs/img/degradation_by_circuit.png)

**Validación leave-one-race-out** (cada carrera se predice con el modelo ajustado sin ella), frente al baseline "mediana del stint":

| | MAE (s/vuelta) |
|---|---|
| Baseline (mediana del stint) | 0,440 |
| **Modelo (combustible + degradación por circuito)** | **0,417 (−5,2 %)** |
| Ablación: solo combustible, sin degradación | 0,507 (+15 %, peor que el baseline) |
| Ablación: mismos parámetros en todos los circuitos | 0,437 (−0,7 %) |

El modelo gana en 12 de 23 circuitos: mucho donde la pendiente dentro del stint es clara (Jeddah −34 %, Baku −25 %) y pierde donde
el circuito cambió de un año a otro (Monza +16 %: la pendiente neta del HARD pasó de +0,030 s/vuelta en 2023 a −0,009 en 2024).

![Error por circuito](docs/img/loro_mae.png)
![Previsto frente a real](docs/img/stint_example.png)

### Fase 3 · Simulador de estrategias

- **Pérdida en boxes** estimada de 1144 paradas: de 18,5 s (Spa) a 29,3 s (Marina Bay) en verde; con SC/VSC cuesta el 67 % de eso.
- **Safety car**: 35 neutralizaciones en 38 carreras en seco; probabilidad de que empiece una de 0,016 por vuelta, con una duración mediana de 3 vueltas.
- **Monte Carlo**: 3000 carreras por estrategia, sorteando los parámetros del bootstrap y el SC. Todas las estrategias usan los mismos sorteos.

Validación en 3 carreras de 2024 elegidas de antemano por nivel de degradación, con parámetros estimados **sin** esa carrera:

| Carrera | Mejor simulada | Ganador real | Distancia del ganador a la mejor | Mismas paradas que el ganador | Top 10 con mismas paradas |
|---|---|---|---|---|---|
| Bahréin 2024 | S-H-H, paradas 18 y 37 | VER S-H-S, 17 y 37 | 1,1 s | ✅ | 100 % |
| Hungría 2024 | M-M-H, 24 y 49 | PIA M-H-M, 18 y 47 | 3,6 s | ✅ | 90 % |
| Monza 2024 | M-H, 26 | LEC M-H, 15 | 8,4 s | ✅ | 40 % |

Los equipos paran antes que el óptimo simulado: primera parada mediana del top 10 en la vuelta 12, 21 y 16, frente a 18, 24 y 26.
En Bahréin influye que salieron con neumáticos usados en clasificación; en Hungría y Monza salieron con neumáticos nuevos, y lo que queda es el
**undercut**, una decisión de posición en pista que el simulador no modela.

![Distribución por estrategia](docs/img/strategy_distribution.png)
![Validación](docs/img/strategy_validation.png)

## Limitaciones

**Datos**
- Solo 2023–2024 y solo carreras en seco: 2 carreras por circuito como mucho, y 8 circuitos con una sola (al validarlos se usa la mediana global).
- El criterio de lluvia es conservador: una sola medición con lluvia en carrera quita la carrera entera (España 2024, São Paulo 2023).
- Poco SOFT (2.049 vueltas limpias): 12 de 23 circuitos no tienen datos suficientes de ese compuesto.

**Modelo de degradación**
- **Lineal**: no recoge el "cliff" (caída brusca al final de la vida del neumático), ni el graining, ni el calentamiento del neumático.
- `fuel` mezcla la pérdida de peso con la evolución de la pista (cada vuelta hay más goma y la pista es más rápida).
- `TrackTemp` se une a cada vuelta pero no entra en el modelo.
- Los datos son decisiones de los equipos, no un experimento: la degradación del SOFT es la del "SOFT bien usado" (sesgo de selección).
- Mejora poco el MAE (5 %): el error vuelta a vuelta lo domina el ruido (tráfico, errores) que ningún modelo de neumáticos explica.
- Pendiente del plan original: LightGBM con restricciones monotónicas, SHAP, MLflow y datos desde 2019.

**Simulador**
- Sin tráfico, adelantamientos, posiciones ni undercut; sin vueltas lentas detrás del SC; sin lluvia.
- Neumáticos nuevos en cada stint (en realidad el primero suele venir de clasificación) y sin límite de juegos.
- Con un modelo lineal **el orden de los stints no cambia el tiempo** (M-H = H-M).
- No extrapola: solo compuestos con al menos 50 vueltas en el circuito y stints no más largos que la edad máxima vista. Por eso en
  Bahréin no hay estrategias de 1 parada.
- La reacción al SC es una regla fija (parar si el SC llega a ±5 vueltas de la parada prevista).
- La validación cubre 3 carreras: es una comprobación de sentido común, no una métrica estadística.
