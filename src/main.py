#!/usr/bin/env python3
"""
Escáner Diario (1D) para Binance Spot — Estrategia Ganadora (Breakout 20d + Trailing 3.0x ATR)
Versión concurrente con ThreadPoolExecutor, pool de conexiones HTTP, cálculo exacto de
casillas Binance Stop-Limit (Stop y Precio Límite -0.3%) y bloque listo para copiar.

Reglas exactas validadas en el backtest:
  1. Filtro Maestro de Régimen: BTCUSDT debe haber cerrado por encima de su EMA 200 (1D).
  2. Régimen del Activo: Cierre 1D > EMA 200 + ADX(14) >= 20 + ATR(14)/Precio >= 2.0%.
  3. Gatillo de Entrada: Ruptura de máximo de 20 días (Cierre 1D > Máximo de las 20 velas previas).
  4. Gestión de Riesgo y Salida:
     - Máximo 1 posición abierta a la vez (evita riesgo duplicado por correlación).
     - Riesgo por operación: 2% del balance (1R).
     - Stop Loss inicial: Entrada - (2.5 * ATR 14).
     - Sin Take Profit fijo: Trailing Stop dinámico a (Máximo alcanzado - 3.0 * ATR 14).
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ==========================================
# CONFIGURACIÓN DE TU CUENTA Y CONCURRENCIA
# ==========================================
BALANCE_USDT = 70.0             # Actualiza este valor según tu saldo disponible en Spot
RISK_PCT = 0.02                 # 2% de riesgo por operación (1R)
INIT_ATR_MULT = 2.5             # Stop Loss inicial = 2.5 * ATR(14)
TRAIL_ATR_MULT = 3.0            # Trailing Stop = Máximo - 3.0 * ATR(14)
LIMIT_SLIPPAGE_PCT = 0.003      # 0.3% de margen entre casilla 'Stop' y casilla 'Precio' en Binance
MIN_VOL_24H_USDT = 5_000_000    # Volumen mínimo en 24h ($5M USDT)
MAX_PAIRS_TO_SCAN = 80          # Top N pares líquidos a evaluar
MAX_WORKERS = 8                 # Hilos simultáneos para descarga paralela

# Parámetros técnicos de filtrado
MIN_ADX = 20.0                  # < 20 = mercado lateral / sin tendencia
MIN_ATR_PCT = 0.02              # Volatilidad mínima diaria (2.0% del precio)
RADAR_MAX_DIST_PCT = 0.08       # Distancia máxima (8%) al techo de 20d para el radar
MIN_ORDER_USDT = 10.0           # Mínimo nocional exigido por Binance Spot

# (Opcional) Si tienes una operación abierta, pega aquí el bloque que te imprime el script
# para calcular cada noche (tras las 8:00 PM VET) si debes subir tu Trailing Stop (3.0x ATR).
# Déjalo en None cuando estés 100% en USDT.
OPEN_POSITION = None

BASE_URL = "https://api.binance.com"
EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "EUR", "AEUR",
    "USD1", "EURI", "RLUSD", "USDG", "USDE", "PYUSD", "PAXG", "XAUT",
    "BFUSD", "USTC", "U"
}


def create_http_session() -> requests.Session:
    """Crea una sesión HTTP thread-safe con pool de conexiones y reintentos ante 429/5xx."""
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(
        pool_connections=MAX_WORKERS,
        pool_maxsize=MAX_WORKERS,
        max_retries=retry_strategy,
    )
    session.mount("https://", adapter)
    return session


def get_liquid_usdt_pairs(session: requests.Session) -> list[dict]:
    """Obtiene los pares Spot USDT activos ordenados por volumen de 24h (incluyendo siempre BTCUSDT)."""
    info_resp = session.get(f"{BASE_URL}/api/v3/exchangeInfo", timeout=15)
    info_resp.raise_for_status()
    symbols_data = info_resp.json()["symbols"]

    valid_spot_symbols = {
        s["symbol"]
        for s in symbols_data
        if (
            s["status"] == "TRADING"
            and s["quoteAsset"] == "USDT"
            and s["isSpotTradingAllowed"]
            and s["baseAsset"] not in EXCLUDED_BASES
            and not s["baseAsset"].endswith(("UP", "DOWN", "BULL", "BEAR"))
        )
    }

    ticker_resp = session.get(f"{BASE_URL}/api/v3/ticker/24hr", timeout=15)
    ticker_resp.raise_for_status()

    liquid_pairs = []
    btc_item = None
    for t in ticker_resp.json():
        sym = t["symbol"]
        if sym not in valid_spot_symbols:
            continue
        vol_usdt = float(t["quoteVolume"])
        item = {"symbol": sym, "vol_24h": vol_usdt, "last_price": float(t["lastPrice"])}
        if sym == "BTCUSDT":
            btc_item = item
        if vol_usdt >= MIN_VOL_24H_USDT:
            liquid_pairs.append(item)

    liquid_pairs.sort(key=lambda x: x["vol_24h"], reverse=True)
    selected = liquid_pairs[:MAX_PAIRS_TO_SCAN]

    if btc_item and all(p["symbol"] != "BTCUSDT" for p in selected):
        selected.insert(0, btc_item)

    return selected


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula EMA 200, Donchian High (20d), ATR (14) y ADX (14)."""
    df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()

    # Máximo de las 20 velas diarias anteriores (canal superior de Donchian desplazado 1 vela)
    df["donchian_20_high"] = df["high"].rolling(20).max().shift(1)

    prev_close = df["close"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()),
    )
    df["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_pct"] = df["atr_14"] / df["close"]

    up_move = df["high"] - prev_high
    down_move = prev_low - df["low"]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr_14"]
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr_14"]
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx_14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    return df


def fetch_and_analyze_symbol(
    session: requests.Session,
    item: dict,
    limit: int = 260,
) -> tuple[str, pd.DataFrame | None, dict]:
    """Descarga velas diarias (1D) y calcula indicadores en paralelo dentro del hilo."""
    symbol = item["symbol"]
    params = {"symbol": symbol, "interval": "1d", "limit": limit}
    resp = session.get(f"{BASE_URL}/api/v3/klines", params=params, timeout=15)
    resp.raise_for_status()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
    ]
    df = pd.DataFrame(resp.json(), columns=cols)
    if len(df) < 220:
        return symbol, None, item

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")

    df = compute_indicators(df)
    return symbol, df, item


def manage_open_position(market_dfs: dict[str, pd.DataFrame], session: requests.Session):
    """Calcula la actualización del Trailing Stop (3.0x ATR) y las casillas exactas de Binance."""
    if not OPEN_POSITION:
        return

    sym = OPEN_POSITION["symbol"]
    entry = float(OPEN_POSITION["entry_price"])
    prev_high = float(OPEN_POSITION["highest_high"])
    curr_stop = float(OPEN_POSITION["current_stop"])

    if sym in market_dfs:
        df = market_dfs[sym]
    else:
        _, df, _ = fetch_and_analyze_symbol(session, {"symbol": sym, "vol_24h": 0.0, "last_price": 0.0})

    if df is None or len(df) < 20:
        print(f"\n[!] No se pudo obtener datos actualizados para la posición abierta en {sym}.")
        return

    closed = df.iloc[-2]
    live = df.iloc[-1]
    new_highest = max(prev_high, closed["high"], live["high"])
    suggested_stop = new_highest - (TRAIL_ATR_MULT * closed["atr_14"])
    final_stop = max(curr_stop, suggested_stop)
    limit_price = final_stop * (1.0 - LIMIT_SLIPPAGE_PCT)
    pnl_pct = ((live["close"] - entry) / entry) * 100

    print("\n" + "=" * 96)
    print(f"GESTIÓN DE POSICIÓN ABIERTA ({sym}) — TRAILING STOP {TRAIL_ATR_MULT}x ATR:")
    print(f"  Entrada: {entry:.6g} | Precio actual: {live['close']:.6g} ({pnl_pct:+.2f}%)")
    print(f"  Máximo alcanzado: {new_highest:.6g} | ATR(14) cierre ({closed['date']}): {closed['atr_14']:.6g}")
    if final_stop > curr_stop:
        print("  -> ACCIÓN: CANCELAR Stop-Limit anterior en Binance y crear uno nuevo con:")
        print(f"     * Casilla 'Stop'   : {final_stop:.6g}")
        print(f"     * Casilla 'Precio' : {limit_price:.6g}  (Límite -0.3% para asegurar ejecución)")
        print(f"     * Casilla 'Monto'  : 100% de tus {sym.replace('USDT', '')}")
        print("\n  -> Actualiza OPEN_POSITION en main2.py con este bloque:")
        print(f'     OPEN_POSITION = {{"symbol": "{sym}", "entry_price": {entry:.6g}, "highest_high": {new_highest:.6g}, "current_stop": {final_stop:.6g}}}')
    else:
        print(f"  -> ACCIÓN: MANTENER tu Stop-Limit actual (Stop: {curr_stop:.6g} | Precio: {curr_stop * (1.0 - LIMIT_SLIPPAGE_PCT):.6g}).")
        print(f"     (El nuevo cálculo {suggested_stop:.6g} no supera tu stop vigente).")
    print("=" * 96)


def scan_market():
    risk_usdt = BALANCE_USDT * RISK_PCT
    print(f"Escaneando pares USDT en Binance Spot (Vol 24h >= ${MIN_VOL_24H_USDT:,.0f}) con {MAX_WORKERS} hilos...")

    session = create_http_session()
    t0 = time.perf_counter()
    market_dfs: dict[str, pd.DataFrame] = {}
    items_map: dict[str, dict] = {}

    try:
        pairs = get_liquid_usdt_pairs(session)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(fetch_and_analyze_symbol, session, item): item["symbol"]
                for item in pairs
            }
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    symbol, df, item = future.result()
                    if df is not None:
                        market_dfs[symbol] = df
                        items_map[symbol] = item
                except Exception as exc:
                    print(f"[Aviso] Error descargando {sym}: {exc}")

        elapsed = time.perf_counter() - t0

        # 1. FILTRO MAESTRO DE RÉGIMEN: BTCUSDT > EMA 200
        btc_df = market_dfs.get("BTCUSDT")
        if btc_df is None:
            print("Error crítico: No se pudo obtener el gráfico diario de BTCUSDT.")
            return

        btc_closed = btc_df.iloc[-2]
        btc_live = btc_df.iloc[-1]
        btc_dist_ema = ((btc_closed["close"] - btc_closed["ema_200"]) / btc_closed["ema_200"]) * 100
        btc_bullish = bool(btc_closed["close"] > btc_closed["ema_200"])

        # 2. EVALUAR TODOS LOS PARES EN ORDEN DETERMINISTA
        signals = []
        near_breakout_radar = []
        above_ema_count = 0
        trending_count = 0

        for sym in sorted(market_dfs.keys()):
            df = market_dfs[sym]
            item = items_map[sym]

            closed = df.iloc[-2]  # Última vela diaria cerrada (00:00 UTC / 8:00 PM VET)
            live = df.iloc[-1]    # Vela actual en curso

            above_ema200 = closed["close"] > closed["ema_200"]
            if not above_ema200:
                continue
            above_ema_count += 1

            strong_adx = closed["adx_14"] >= MIN_ADX
            enough_vol = closed["atr_pct"] >= MIN_ATR_PCT
            if strong_adx and enough_vol:
                trending_count += 1

            donchian_high = closed["donchian_20_high"]
            if pd.isna(donchian_high) or donchian_high <= 0:
                continue

            is_breakout_20d = closed["close"] > donchian_high

            # A. SEÑAL CONFIRMADA AL CIERRE DE AYER (Breakout 20d + EMA 200 + ADX >= 20 + ATR% >= 2%)
            if is_breakout_20d and strong_adx and enough_vol:
                entry = live["close"]
                atr = closed["atr_14"]
                init_stop_dist = INIT_ATR_MULT * atr
                init_stop = entry - init_stop_dist
                init_limit = init_stop * (1.0 - LIMIT_SLIPPAGE_PCT)
                stop_pct = init_stop_dist / entry

                pos_size_usdt = risk_usdt / stop_pct
                viable_binance = pos_size_usdt >= MIN_ORDER_USDT
                if pos_size_usdt > BALANCE_USDT:
                    pos_size_usdt = BALANCE_USDT
                qty = pos_size_usdt / entry

                signals.append({
                    "Par": sym,
                    "Vela_Cierre": closed["date"],
                    "ADX_14": round(closed["adx_14"], 1),
                    "Techo_20d": round(donchian_high, 6),
                    "Entrada_Est": round(entry, 6),
                    "Stop_Init": round(init_stop, 6),
                    "Precio_Lim": round(init_limit, 6),
                    "SL_%": round(stop_pct * 100, 2),
                    "Pos_USDT": round(pos_size_usdt, 2),
                    "Qty": round(qty, 5),
                    "Min_$10": "OK" if viable_binance else "< $10 (Saltar)",
                })
                continue

            # B. RADAR DE RUPTURA CERCANA (Próximos 1-3 días)
            dist_to_breakout = (donchian_high - closed["close"]) / closed["close"]
            current_20d_high = df.iloc[-21:-1]["high"].max()
            testing_live = live["close"] >= current_20d_high

            if strong_adx and enough_vol and (0 <= dist_to_breakout <= RADAR_MAX_DIST_PCT):
                if testing_live:
                    prio = 1
                    estado = "PROBANDO RUPTURA HOY (vigilar cierre 8:00 PM VET)"
                elif dist_to_breakout <= 0.03:
                    prio = 2
                    estado = f"A solo {dist_to_breakout*100:.2f}% del máximo de 20d (inminente)"
                else:
                    prio = 3
                    estado = f"Consolidando bajo techo 20d (-{dist_to_breakout*100:.2f}%)"

                near_breakout_radar.append({
                    "_prio": prio,
                    "Par": sym,
                    "Vol_24h_M": round(item["vol_24h"] / 1e6, 1),
                    "Cierre_1D": round(closed["close"], 6),
                    "Techo_20d": round(donchian_high, 6),
                    "Falta_Breakout": f"+{dist_to_breakout*100:.2f}%",
                    "ADX_14": round(closed["adx_14"], 1),
                    "ATR_%": f"{closed['atr_pct']*100:.2f}%",
                    "Estado_Radar": estado,
                })

        # ==========================================
        # IMPRESIÓN DE REPORTE DIARIO
        # ==========================================
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1300)

        print(f"Análisis completado en {elapsed:.2f}s ({len(market_dfs)} pares líquidos evaluados en 1D)\n")
        print("=" * 96)
        estado_btc_txt = "ALCISTA (OPERABLE)" if btc_bullish else "BAJISTA (BLOQUEO DE COMPRAS ACTIVO)"
        print(f"FILTRO MAESTRO BTCUSDT: {estado_btc_txt}")
        print(
            f"  -> Cierre 1D BTC ({btc_closed['date']}): ${btc_closed['close']:,.2f} | "
            f"EMA 200: ${btc_closed['ema_200']:,.2f} ({btc_dist_ema:+.2f}%) | Live: ${btc_live['close']:,.2f}"
        )
        print("-" * 96)
        print(
            f"AMPLITUD DE MERCADO: {above_ema_count}/{len(market_dfs)} sobre EMA 200 | "
            f"{trending_count}/{len(market_dfs)} con tendencia sana (ADX >= {MIN_ADX:.0f})"
        )
        print(
            f"CUENTA: ${BALANCE_USDT:.2f} USDT | Riesgo 1R (2%): ${risk_usdt:.2f} USDT | "
            f"Stop Init: {INIT_ATR_MULT}x ATR | Trailing: {TRAIL_ATR_MULT}x ATR"
        )
        print("=" * 96)

        # Si hay posición abierta configurada, mostrar actualización del Trailing Stop
        manage_open_position(market_dfs, session)

        # 1. RADAR DE RUPTURA CERCANA
        print("\n1. RADAR DE RUPTURA CERCANA (Candidatos a Breakout 20d en los próximos 1-3 días):\n")
        if near_breakout_radar:
            radar_df = pd.DataFrame(near_breakout_radar).sort_values(
                by=["_prio", "ADX_14"], ascending=[True, False]
            ).drop(columns=["_prio"])
            print(radar_df.to_string(index=False))
            if not btc_bullish:
                print("\n   [Nota] BTC está bajo su EMA 200: estos pares se vigilan solo como referencia")
                print("          hasta que BTC recupere su EMA 200 al cierre diario.")
        else:
            print("   Ningún par sobre EMA 200 se encuentra cerca de romper su máximo de 20 días.")

        # 2. SEÑALES DE ENTRADA DETECTADAS HOY
        print("\n" + "-" * 96)
        print("2. SEÑALES DE ENTRADA CONFIRMADAS AL CIERRE DIARIO:\n")
        if signals:
            sig_df = pd.DataFrame(signals).sort_values(by="ADX_14", ascending=False)
            print(sig_df.to_string(index=False))
        else:
            print("   Ningún par cerró por encima de su máximo de 20 días cumpliendo todos los filtros.")

        # 3. ACCIÓN RECOMENDADA PARA EL DÍA
        print("\n" + "=" * 96)
        print("3. ACCIÓN RECOMENDADA PARA EL DÍA:")
        if OPEN_POSITION is not None:
            print(f"   -> YA TIENES 1 POSICIÓN ABIERTA ({OPEN_POSITION['symbol']}).")
            print("   -> Por regla de correlación (máx. 1 posición), NO abrir nuevas compras hoy.")
            print("   -> Actualiza tu orden Stop-Limit en Binance solo si el bloque superior indica subirlo.")
        elif not btc_bullish:
            print("   -> PERMANECER 100% EN LIQUIDEZ (USDT/USDC en Simple Earn Flexible).")
            print("   -> BTCUSDT cotiza por debajo de su EMA 200: prohibido abrir largos en Spot.")
        elif signals:
            valid_orders = [s for s in signals if s["Min_$10"] == "OK"]
            if valid_orders:
                best = max(valid_orders, key=lambda x: x["ADX_14"])
                print(f"   -> SEÑAL ACTIVA EN: {best['Par']} (ADX {best['ADX_14']}).")
                print(f"   -> PASO 1 (Comprar): Compra ${best['Pos_USDT']:.2f} USDT ({best['Qty']} monedas) en Spot.")
                print("   -> PASO 2 (Proteger): Ve a Vender -> Stop Limit y rellena:")
                print(f"      * Stop   : {best['Stop_Init']}")
                print(f"      * Precio : {best['Precio_Lim']}")
                print("      * Monto  : 100%")
                print("   -> PASO 3 (Registrar): Pega esto en main2.py (cambiando entry_price y highest_high por tu precio real de compra):")
                print(f'      OPEN_POSITION = {{"symbol": "{best["Par"]}", "entry_price": {best["Entrada_Est"]}, "highest_high": {best["Entrada_Est"]}, "current_stop": {best["Stop_Init"]}}}')
            else:
                print("   -> Hay ruptura detectada, pero la volatilidad (ATR) exige una orden menor a $10 USDT")
                print("      para respetar el 2% de riesgo. Omitir entrada por mínimo nocional de Binance.")
        elif near_breakout_radar:
            radar_sorted = sorted(near_breakout_radar, key=lambda x: (x["_prio"], -x["ADX_14"]))
            top_watch = ", ".join(r["Par"] for r in radar_sorted[:4])
            print("   -> HOY NO ABRIR POSICIONES (esperar cierre diario por encima del Techo 20d).")
            print(f"   -> Añadir a tu lista de seguimiento en TradingView (1D): {top_watch}")
        else:
            print("   -> PERMANECER EN LIQUIDEZ (USDT/USDC). Sin rupturas activas ni inminentes.")
        print("=" * 96)

    finally:
        session.close()


if __name__ == "__main__":
    scan_market()