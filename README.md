# Cryptocurrency Monitor

Herramienta escrita en Python para analizar pares Spot de Binance con velas diarias y evaluar una estrategia de ruptura con filtros de tendencia y gestión de riesgo mediante ATR.

Python tool for analyzing Binance Spot pairs using daily candles and evaluating a breakout strategy with trend filters and ATR-based risk management.

---

# Espanol

## Descripcion

`src/main.py` descarga datos publicos de Binance y ejecuta un escaneo diario concurrente de pares USDT liquidos. El programa genera:

- El regimen maestro de `BTCUSDT`.
- Un radar de pares cercanos a romper su techo de 20 dias.
- Senales confirmadas al cierre diario.
- El riesgo recomendado y el tamano sugerido de una posicion.
- La actualizacion sugerida de un Trailing Stop si se configura una posicion abierta.

`src/backtesting.py` descarga hasta 1,000 velas diarias por par y compara varias estrategias historicas. Incluye periodos completos, aportes periodicos y una validacion dividida en dos mitades temporales.

Este proyecto es una herramienta educativa y analitica. No constituye asesoramiento financiero ni garantiza resultados.

## Estrategia de ruptura

El escaneo aplica las siguientes reglas al cierre de la ultima vela completa:

1. **Filtro maestro:** `BTCUSDT` debe cerrar por encima de su EMA 200 diaria.
2. **Regimen del activo:** el cierre debe superar la EMA 200, el ADX(14) debe ser al menos 20 y el ATR(14) relativo debe ser al menos 2%.
3. **Entrada:** el cierre debe superar el maximo de las 20 velas diarias anteriores.
4. **Riesgo:** se arriesga como maximo el 2% del balance por operacion.
5. **Stop inicial:** 2.5 veces el ATR(14).
6. **Salida:** no hay Take Profit fijo. Se usa un Trailing Stop calculado como maximo alcanzado menos 3.0 veces el ATR(14).
7. **Concentracion:** se permite como referencia una sola posicion abierta a la vez.

La posicion estimada se calcula con:

```text
Posicion USDT = (balance * 2%) / (distancia del stop inicial / precio de entrada)
```

El programa limita el valor recomendado al balance disponible y verifica el minimo nocional de 10 USDT exigido por Binance.

## Requisitos

- Python 3.10 o superior.
- Conexion a internet.
- Acceso a los endpoints publicos de Binance Spot.

Dependencias de Python:

```text
numpy
pandas
requests
urllib3
```

## Instalacion

Desde la raiz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas requests
```

En Windows, active el entorno virtual con:

```bash
.venv\Scripts\activate
```

## Uso

### Escaner diario

Ejecute:

```bash
python src/main.py
```

Antes de ejecutar, revise los parametros principales al inicio de `src/main.py`:

```python
BALANCE_USDT = 70.0
RISK_PCT = 0.02
INIT_ATR_MULT = 2.5
TRAIL_ATR_MULT = 3.0
MIN_VOL_24H_USDT = 5_000_000
MAX_PAIRS_TO_SCAN = 80
MAX_WORKERS = 8
```

Para gestionar una posicion existente, configure `OPEN_POSITION` con el simbolo, el precio de entrada, el maximo alcanzado y el Stop Loss actual:

```python
OPEN_POSITION = {
    "symbol": "SOLUSDT",
    "entry_price": 145.50,
    "highest_high": 162.80,
    "current_stop": 134.20,
}
```

Deje `OPEN_POSITION = None` si no tiene una posicion abierta.

### Backtester historico

Ejecute:

```bash
python src/backtesting.py
```

El backtester compara estrategias anteriores y estructurales, entre ellas:

- MACD + Take Profit fijo de 2R.
- Breakout de 20 dias con Trailing Stop de 2.5x ATR.
- Breakout de 20 dias con Trailing Stop de 3.0x ATR.
- Pullback a EMA 50.

El escenario predeterminado usa 70 USDT iniciales, riesgo dinamico del 2%, comision del 0.10% por operacion y hasta 30 pares liquidos. Puede ajustar estos valores en la configuracion de `src/backtesting.py`.

## Reporte del escaner

La salida de `src/main.py` incluye:

- Estado alcista o bajista de BTC.
- Porcentaje de pares sobre su EMA 200.
- Porcentaje de pares con tendencia sana segun el ADX.
- Pares cerca de un breakout de 20 dias.
- Senales confirmadas al cierre diario.
- Accion recomendada segun el regimen y las posiciones abiertas.

Las decisiones se basan principalmente en la vela diaria cerrada. La vela actual se usa como referencia de precio en vivo, pero no reemplaza la confirmacion al cierre.

## Funcionamiento interno

- Consulta `exchangeInfo` y `ticker/24hr` de Binance para filtrar pares Spot USDT activos y liquidos.
- Excluye stablecoins, activos sinteticos de apalancamiento y bases no permitidas.
- Descarga velas 1D mediante `/api/v3/klines`.
- Calcula EMA 200, canal superior de Donchian desplazado, ATR(14), ATR porcentual y ADX(14).
- Descarga varios pares en paralelo con `ThreadPoolExecutor`.
- Reutiliza sesiones HTTP y aplica reintentos ante respuestas 429 y errores 5xx.

## Estructura del proyecto

```text
.
├── src/
│   ├── main.py
│   └── backtesting.py
├── LICENSE
└── README.md
```

## Advertencias

- Las API publicas pueden presentar limites de solicitudes o falta de disponibilidad temporal.
- Los precios, indicadores y senales dependen de datos externos.
- El backtest no garantiza que el comportamiento pasado se repita.
- Las comisiones, slippage, liquidez y restricciones del mercado real no se representan completamente.
- El usuario debe verificar las operaciones y las restricciones actuales de su cuenta de Binance.

## Licencia

Este proyecto esta distribuido bajo la licencia MIT. Consulte el archivo [LICENSE](LICENSE).

---

# English

## Description

`src/main.py` downloads public Binance data and runs a concurrent daily scan of liquid USDT pairs. The program reports:

- The master `BTCUSDT` market regime.
- Pairs approaching a 20-day breakout.
- Confirmed signals after the daily close.
- Recommended risk and estimated position size.
- A suggested Trailing Stop update for a configured open position.

`src/backtesting.py` downloads up to 1,000 daily candles per pair and compares several historical strategies. It includes full-period results, periodic deposits, and split-validation across two temporal halves.

This project is for educational and analytical purposes. It does not provide financial advice or guarantee results.

## Breakout strategy

The scan applies the following rules to the latest fully closed candle:

1. **Master filter:** `BTCUSDT` must close above its daily EMA 200.
2. **Asset regime:** the close must be above EMA 200, ADX(14) must be at least 20, and relative ATR(14) must be at least 2%.
3. **Entry:** the close must break above the maximum of the previous 20 daily candles.
4. **Risk:** risk no more than 2% of the balance per trade.
5. **Initial stop:** 2.5 times ATR(14).
6. **Exit:** no fixed Take Profit. Use a Trailing Stop calculated as the reached maximum minus 3.0 times ATR(14).
7. **Concentration:** at most one open position is assumed for the strategy.

The estimated position is calculated as:

```text
Position USDT = (balance * 2%) / (initial stop distance / entry price)
```

The program caps the recommended value at the available balance and verifies Binance's 10 USDT minimum notional.

## Requirements

- Python 3.10 or later.
- Internet connection.
- Access to Binance Spot public endpoints.

Python dependencies:

```text
numpy
pandas
requests
urllib3
```

## Installation

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas requests
```

On Windows, activate the virtual environment with:

```bash
.venv\Scripts\activate
```

## Usage

### Daily scanner

Run:

```bash
python src/main.py
```

Before running, review the main parameters at the top of `src/main.py`:

```python
BALANCE_USDT = 70.0
RISK_PCT = 0.02
INIT_ATR_MULT = 2.5
TRAIL_ATR_MULT = 3.0
MIN_VOL_24H_USDT = 5_000_000
MAX_PAIRS_TO_SCAN = 80
MAX_WORKERS = 8
```

To manage an existing position, configure `OPEN_POSITION` with the symbol, entry price, reached high, and current Stop Loss:

```python
OPEN_POSITION = {
    "symbol": "SOLUSDT",
    "entry_price": 145.50,
    "highest_high": 162.80,
    "current_stop": 134.20,
}
```

Set `OPEN_POSITION = None` if no position is open.

### Historical backtester

Run:

```bash
python src/backtesting.py
```

The backtester compares legacy and structural strategies, including:

- MACD + fixed 2R Take Profit.
- 20-day breakout with a 2.5x ATR Trailing Stop.
- 20-day breakout with a 3.0x ATR Trailing Stop.
- EMA 50 pullback.

The default scenario starts with 70 USDT, uses 2% dynamic risk, applies a 0.10% fee per trade, and evaluates up to 30 liquid pairs. Adjust these values in `src/backtesting.py`.

## Scanner report

The output of `src/main.py` includes:

- Bullish or bearish BTC status.
- Percentage of pairs above their EMA 200.
- Percentage of pairs with healthy trend strength according to ADX.
- Pairs near a 20-day breakout.
- Confirmed signals after the daily close.
- A recommended action based on market regime and open positions.

The decisions are based primarily on the latest closed daily candle. The live candle is used as a live-price reference, but it does not replace confirmation at the close.

## Internal design

- Calls Binance's `exchangeInfo` and `ticker/24hr` endpoints to filter active, liquid USDT Spot pairs.
- Excludes stablecoins, leveraged synthetic assets, and disallowed base assets.
- Downloads 1D candles through `/api/v3/klines`.
- Calculates EMA 200, shifted 20-day Donchian high, ATR(14), ATR percentage, and ADX(14).
- Downloads and processes pairs in parallel with `ThreadPoolExecutor`.
- Reuses HTTP sessions and retries on 429 responses and 5xx errors.

## Project structure

```text
.
├── src/
│   ├── main.py
│   └── backtesting.py
├── LICENSE
└── README.md
```

## Warnings

- Public APIs may be rate-limited or temporarily unavailable.
- Prices, indicators, and signals depend on external data.
- Backtests do not guarantee that past performance will repeat.
- Fees, slippage, liquidity, and real-market restrictions are not fully represented.
- The user should verify trades and current Binance account restrictions before acting.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).
