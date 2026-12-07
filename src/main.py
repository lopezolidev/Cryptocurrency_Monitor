#!/usr/bin/env python3
"""
Escáner Diario (1D) para Binance Spot — Radar de Próximos Días + Señales + Acción del Día
Reglas:
  1. Régimen Alcista Sano:
     - Últimas 4 velas diarias cerradas sobre EMA 200
     - Pendiente de EMA 200 positiva (respecto a hace 10 velas)
     - Distancia a EMA 200 <= +20% (evita techos sobreextendidos)
     - ADX(14) >= 20 (descarta mercados laterales)
     - ATR(14) / Precio >= 2.0% (volatilidad mínima operable)
  2. Gatillo: Cruce alcista del MACD (12, 26, 9) al cierre diario
  3. Riesgo: Stop Loss = 1.5 * ATR(14) | Riesgo = 2% | Take Profit = 2.0R
"""

import time
import requests
import numpy as np
import pandas as pd

# ==========================================
# CONFIGURACIÓN DE TU CUENTA Y ESTRATEGIA
# ==========================================
BALANCE_USDT = 70.0              # Actualiza este valor según tu bitácora
RISK_PCT = 0.02                  # 2% de riesgo por operación (1R)
RR_RATIO = 2.0                   # Objetivo Take Profit (2R)
ATR_MULTIPLIER = 1.5             # Distancia Stop Loss = 1.5 * ATR(14)
MIN_VOL_24H_USDT = 5_000_000     # $5M USDT (amplía de ~22 a ~60-80 pares líquidos)
MAX_PAIRS_TO_SCAN = 80           # Tope máximo de pares a consultar

# Parámetros del detector de tendencia y filtros
CONFIRMATION_DAYS = 4            # Velas diarias consecutivas cerradas sobre EMA 200
EMA_SLOPE_DAYS = 10              # Ventana para verificar pendiente alcista de EMA 200
MAX_DIST_EMA200_PCT = 0.20       # Máxima distancia sobre EMA 200 (+20% anti-agotamiento)
MIN_ADX = 20.0                   # < 20 = mercado lateral / sin tendencia
MIN_ATR_PCT = 0.02               # Volatilidad mínima diaria (2.0% del precio)
REQUIRE_MACD_BELOW_ZERO = False  # True = solo cruces con MACD < 0 | False = cualquier cruce alcista

BASE_URL = "https://api.binance.com"
EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "EUR", "AEUR",
    "USD1", "EURI", "RLUSD", "USDG", "USDE", "PYUSD", "PAXG", "XAUT",
    "BFUSD", "USTC"
}


def get_liquid_usdt_pairs() -> list[dict]:
    """Obtiene los pares Spot USDT activos (sin stablecoins) ordenados por volumen de 24h."""
    info_resp = requests.get(f"{BASE_URL}/api/v3/exchangeInfo", timeout=15)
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

    ticker_resp = requests.get(f"{BASE_URL}/api/v3/ticker/24hr", timeout=15)
    ticker_resp.raise_for_status()

    liquid_pairs = [
        {
            "symbol": t["symbol"],
            "vol_24h": float(t["quoteVolume"]),
            "last_price": float(t["lastPrice"]),
        }
        for t in ticker_resp.json()
        if t["symbol"] in valid_spot_symbols and float(t["quoteVolume"]) >= MIN_VOL_24H_USDT
    ]

    liquid_pairs.sort(key=lambda x: x["vol_24h"], reverse=True)
    return liquid_pairs[:MAX_PAIRS_TO_SCAN]


def fetch_daily_candles(symbol: str, limit: int = 260) -> pd.DataFrame:
    """Descarga las últimas velas diarias (1D) de Binance Spot."""
    params = {"symbol": symbol, "interval": "1d", "limit": limit}
    resp = requests.get(f"{BASE_URL}/api/v3/klines", params=params, timeout=15)
    resp.raise_for_status()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
    ]
    df = pd.DataFrame(resp.json(), columns=cols)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    return df


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula EMA 200, MACD (12, 26, 9), ATR (14) y ADX (14)."""
    df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()

    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["hist"] = df["macd"] - df["signal"]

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


def scan_market():
    risk_usdt = BALANCE_USDT * RISK_PCT
    print(f"Buscando pares USDT en Binance Spot (Vol 24h >= ${MIN_VOL_24H_USDT:,.0f})...")
    pairs = get_liquid_usdt_pairs()
    print(f"Analizando {len(pairs)} pares líquidos en temporalidad 1D...\n")

    signals = []
    upcoming_radar = []
    above_ema_total = 0
    healthy_trend_total = 0

    for item in pairs:
        symbol = item["symbol"]
        try:
            df = fetch_daily_candles(symbol)
            if len(df) < 220:
                continue

            df = compute_indicators(df)

            closed = df.iloc[-2]       # Última vela diaria cerrada
            prev_closed = df.iloc[-3]  # Vela anterior a la cerrada
            live_price = df.iloc[-1]["close"]

            dist_ema_pct = (closed["close"] - closed["ema_200"]) / closed["ema_200"]
            price_above_ema200 = closed["close"] > closed["ema_200"]
            if price_above_ema200:
                above_ema_total += 1

            recent_confirm = df.iloc[-(CONFIRMATION_DAYS + 1):-1]
            consec_above = int((recent_confirm["close"] > recent_confirm["ema_200"]).sum())
            confirmed_breakout = consec_above == CONFIRMATION_DAYS

            ema_slope_up = closed["ema_200"] > df.iloc[-(EMA_SLOPE_DAYS + 2)]["ema_200"]
            not_overextended = dist_ema_pct <= MAX_DIST_EMA200_PCT
            strong_adx = closed["adx_14"] >= MIN_ADX
            enough_volatility = closed["atr_pct"] >= MIN_ATR_PCT

            is_healthy_trend = (
                price_above_ema200
                and confirmed_breakout
                and ema_slope_up
                and not_overextended
                and strong_adx
                and enough_volatility
            )
            if is_healthy_trend:
                healthy_trend_total += 1

            raw_cross = (
                prev_closed["macd"] <= prev_closed["signal"]
                and closed["macd"] > closed["signal"]
            )
            macd_below_zero = closed["macd"] < 0
            valid_cross = raw_cross and (macd_below_zero if REQUIRE_MACD_BELOW_ZERO else True)

            # 1. SEÑAL DE ENTRADA HOY
            if is_healthy_trend and valid_cross:
                entry = live_price
                atr = closed["atr_14"]
                stop_dist = ATR_MULTIPLIER * atr
                stop_loss = entry - stop_dist
                stop_pct = stop_dist / entry

                take_profit = entry + (RR_RATIO * stop_dist)
                tp_pct = (RR_RATIO * stop_dist) / entry

                pos_size_usdt = risk_usdt / stop_pct
                qty = pos_size_usdt / entry

                signals.append({
                    "Par": symbol,
                    "Vela": closed["date"],
                    "Vol_24h_M": round(item["vol_24h"] / 1e6, 1),
                    "Zona_MACD": "Bajo 0" if macd_below_zero else "Sobre 0",
                    "ADX_14": round(closed["adx_14"], 1),
                    "Entrada_Est": entry,
                    "Stop_Loss": stop_loss,
                    "SL_%": round(stop_pct * 100, 2),
                    "Take_Profit": take_profit,
                    "TP_%": round(tp_pct * 100, 2),
                    "Pos_USDT": round(pos_size_usdt, 2),
                    "Qty": qty,
                })
                continue

            # 2. RADAR DE POSIBLES MERCADOS PARA LOS PRÓXIMOS DÍAS
            # Caso A: En tendencia alcista sana, en retroceso (MACD < Señal) y recuperando impulso
            if is_healthy_trend and closed["macd"] < closed["signal"]:
                hist_improving = closed["hist"] > prev_closed["hist"]
                prioridad = 1 if hist_improving else 2
                detalle = (
                    "En tendencia sana + retroceso (histograma girando al alza -> vigilar cruce MACD)"
                    if hist_improving
                    else "En tendencia sana + retroceso (esperar que frene caída del MACD)"
                )
                upcoming_radar.append({
                    "_prio": prioridad,
                    "Par": symbol,
                    "Vol_24h_M": round(item["vol_24h"] / 1e6, 1),
                    "Cierre_1D": closed["close"],
                    "Dist_EMA": f"{dist_ema_pct*100:+.1f}%",
                    "ADX_14": round(closed["adx_14"], 1),
                    "ATR_%": f"{closed['atr_pct']*100:.2f}%",
                    "Que_Vigilar_Proximos_Dias": detalle,
                })

            # Caso B: Ruptura reciente sobre EMA 200 (1 a 3 días) aún completando confirmación
            elif (
                price_above_ema200
                and 1 <= consec_above < CONFIRMATION_DAYS
                and strong_adx
                and not_overextended
                and enough_volatility
            ):
                faltan = CONFIRMATION_DAYS - consec_above
                upcoming_radar.append({
                    "_prio": 3,
                    "Par": symbol,
                    "Vol_24h_M": round(item["vol_24h"] / 1e6, 1),
                    "Cierre_1D": closed["close"],
                    "Dist_EMA": f"{dist_ema_pct*100:+.1f}%",
                    "ADX_14": round(closed["adx_14"], 1),
                    "ATR_%": f"{closed['atr_pct']*100:.2f}%",
                    "Que_Vigilar_Proximos_Dias": f"Ruptura temprana ({consec_above}/{CONFIRMATION_DAYS}d sobre EMA 200 -> faltan {faltan}d)",
                })

            # Caso C: Muy cerca de cruzar por encima de EMA 200 (entre -3% y 0%) con fuerza y MACD alcista
            elif (
                -0.03 <= dist_ema_pct <= 0.0
                and strong_adx
                and enough_volatility
                and closed["macd"] > closed["signal"]
            ):
                upcoming_radar.append({
                    "_prio": 4,
                    "Par": symbol,
                    "Vol_24h_M": round(item["vol_24h"] / 1e6, 1),
                    "Cierre_1D": closed["close"],
                    "Dist_EMA": f"{dist_ema_pct*100:+.1f}%",
                    "ADX_14": round(closed["adx_14"], 1),
                    "ATR_%": f"{closed['atr_pct']*100:.2f}%",
                    "Que_Vigilar_Proximos_Dias": "A un paso de superar EMA 200 con MACD alcista activo",
                })

            time.sleep(0.06)
        except Exception as exc:
            print(f"[Aviso] Error procesando {symbol}: {exc}")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1100)

    print("=" * 92)
    print(f"RESUMEN DE RÉGIMEN ({len(pairs)} pares líquidos analizados en 1D):")
    print(f"  -> Sobre EMA 200 (total):                    {above_ema_total}/{len(pairs)}")
    print(f"  -> Tendencia alcista sana (sin lateralidad): {healthy_trend_total}/{len(pairs)}")
    print(f"  -> En radar para próximos días:              {len(upcoming_radar)}")
    print(f"Balance: ${BALANCE_USDT:.2f} USDT | Riesgo 1R (2%): ${risk_usdt:.2f} USDT | Objetivo: {RR_RATIO}R")
    print("=" * 92)

    # 1. POSIBLES MERCADOS PARA LOS PRÓXIMOS DÍAS
    print("\n1. POSIBLES MERCADOS A VIGILAR EN LOS PRÓXIMOS DÍAS (Radar de Vigilancia):\n")
    if upcoming_radar:
        radar_df = pd.DataFrame(upcoming_radar).sort_values(by=["_prio", "ADX_14"], ascending=[True, False])
        radar_df = radar_df.drop(columns=["_prio"])
        print(radar_df.to_string(index=False))
    else:
        print("   Ningún par cumple condiciones de preparación cercana (mercado mayormente bajista o lateral).")

    # 2. SEÑALES DE ENTRADA DETECTADAS HOY
    print("\n" + "-" * 92)
    print("2. SEÑALES DE ENTRADA DETECTADAS HOY:\n")
    if signals:
        sig_df = pd.DataFrame(signals).sort_values(by="ADX_14", ascending=False)
        print(sig_df.to_string(index=False))
    else:
        print("   Ninguna señal confirmada al cierre de la última vela diaria.")

    # 3. ACCIÓN RECOMENDADA PARA EL DÍA
    print("\n" + "=" * 92)
    print("3. ACCIÓN RECOMENDADA PARA EL DÍA:")
    if signals:
        best = max(signals, key=lambda x: x["ADX_14"])
        print(f"   -> EJECUTAR REVISIÓN VISUAL EN TRADINGVIEW PARA: {best['Par']} (ADX {best['ADX_14']}).")
        print(f"   -> Si el gráfico luce limpio, abrir orden en Spot por ${best['Pos_USDT']:.2f} USDT")
        print(f"      y configurar OCO: Take Profit en {best['Take_Profit']:.6g} (+{best['TP_%']}%)")
        print(f"      y Stop Loss en {best['Stop_Loss']:.6g} (-{best['SL_%']}%).")
        if any(s["Pos_USDT"] > BALANCE_USDT for s in signals):
            print("   [!] Aviso: Si 'Pos_USDT' supera tu balance, ajusta la orden al máximo de tu saldo.")
        if any(s["Pos_USDT"] < 10.0 for s in signals):
            print("   [!] Aviso: Órdenes menores a $10 USDT pueden ser rechazadas por el mínimo de Binance.")
    elif upcoming_radar:
        radar_sorted = sorted(upcoming_radar, key=lambda x: (x["_prio"], -x["ADX_14"]))
        top_watch = ", ".join(r["Par"] for r in radar_sorted[:4])
        print("   -> HOY NO ABRIR POSICIONES (mantener 100% en USDT/USDC).")
        print(f"   -> Añadir a tu lista de seguimiento en TradingView (1D): {top_watch}")
        print("   -> Volver a correr este escáner mañana tras el cierre diario (8:00 PM hora Venezuela).")
    else:
        print("   -> PERMANECER 100% EN LIQUIDEZ (USDT/USDC en Simple Earn Flexible).")
        print("   -> Mercado sin tendencia alcista saludable; cero compras hasta que cambie el régimen.")
    print("=" * 92)


if __name__ == "__main__":
    scan_market()