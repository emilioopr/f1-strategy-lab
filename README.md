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
