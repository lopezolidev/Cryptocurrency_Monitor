#!/usr/bin/env python3
"""
Backtester Histórico (1D) para Binance Spot — Comparativa Estructural + Split Validation
Versión concurrente con ThreadPoolExecutor y pool de conexiones HTTP.

Compara el sistema anterior (MACD + 2R fijo) frente a seguimiento de tendencia estructural:
  1. Filtro maestro de régimen: Solo opera si BTCUSDT cerró sobre su EMA 200.
  2. Concentración de riesgo: 1 sola posición simultánea (evita doble caída por correlación).
  3. Stop Loss holgado (2.5x ATR) + Trailing Stop dinámico sin techo fijo de Take Profit.
  4. Validación dividida en 2 mitades temporales (Tramo 1 vs. Tramo 2) para medir robustez.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ==========================================
# CONFIGURACIÓN DE CONCURRENCIA Y BACKTEST
# ==========================================
MAX_WORKERS = 8                 # Hilos simultáneos para descarga paralela
INITIAL_BALANCE = 70.0          # Capital inicial en USDT
MONTHLY_DEPOSIT = 20.0          # Aporte cada 30 días en el escenario con inyección
RISK_PCT = 0.02                 # 2% de riesgo dinámico por operación (1R)
FEE_RATE = 0.001                # 0.10% comisión estándar Binance Spot por lado
MIN_ORDER_USDT = 10.0           # Mínimo nocional operativo en Binance Spot
NUM_PAIRS = 30                  # Top N pares líquidos USDT a incluir en la cartera
CANDLE_LIMIT = 1000             # 1000 días ≈ 2.74 años de historial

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


def get_top_liquid_symbols(session: requests.Session, limit: int = NUM_PAIRS) -> list[str]:
    """Obtiene los top N pares Spot USDT más líquidos garantizando incluir BTCUSDT."""
    info_resp = session.get(f"{BASE_URL}/api/v3/exchangeInfo", timeout=15)
    info_resp.raise_for_status()
    info = info_resp.json()

    valid = {
        s["symbol"]
        for s in info["symbols"]
        if (
            s["status"] == "TRADING"
            and s["quoteAsset"] == "USDT"
            and s["isSpotTradingAllowed"]
            and s["baseAsset"] not in EXCLUDED_BASES
            and not s["baseAsset"].endswith(("UP", "DOWN", "BULL", "BEAR"))
        )
    }

    tickers_resp = session.get(f"{BASE_URL}/api/v3/ticker/24hr", timeout=15)
    tickers_resp.raise_for_status()
    tickers = tickers_resp.json()

    liquid = [
        (t["symbol"], float(t["quoteVolume"]))
        for t in tickers
        if t["symbol"] in valid
    ]
    liquid.sort(key=lambda x: x[1], reverse=True)
    symbols = [sym for sym, _ in liquid[:limit]]
    if "BTCUSDT" not in symbols and "BTCUSDT" in valid:
        symbols.insert(0, "BTCUSDT")
    return symbols


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula indicadores técnicos y señales binarias al cierre t sin lookahead bias."""
    df = df.copy()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()

    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["signal"] = df["macd"].ewm(span=9, adjust=False).mean()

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

    # Condiciones del sistema anterior (MACD + EMA 200)
    df["above_ema200"] = df["close"] > df["ema_200"]
    df["consec_4d"] = df["above_ema200"].rolling(4).sum() == 4
    df["ema_slope_up"] = df["ema_200"] > df["ema_200"].shift(10)
    df["dist_ema200"] = (df["close"] - df["ema_200"]) / df["ema_200"]
    df["macd_cross"] = (df["macd"].shift(1) <= df["signal"].shift(1)) & (df["macd"] > df["signal"])

    # Condiciones estructurales de Trend Following (sin retraso de MACD)
    # 1. Ruptura de máximo de 20 días (Canal de Donchian superior previo)
    df["donchian_20_high"] = df["high"].rolling(20).max().shift(1)
    df["breakout_20d"] = df["close"] > df["donchian_20_high"]

    # 2. Rebote tras retroceso hacia la EMA 50 dentro de tendencia alcista primaria
    df["pullback_ema50"] = (
        (df["close"] > df["ema_50"])
        & (df["low"].shift(1) <= df["ema_50"].shift(1) * 1.01)
        & (df["close"] > df["close"].shift(1))
    )
    return df


def fetch_and_prepare(
    session: requests.Session,
    symbol: str,
    limit: int = CANDLE_LIMIT,
) -> tuple[str, pd.DataFrame | None]:
    """Descarga hasta 1,000 velas diarias de Binance Spot y calcula indicadores en paralelo."""
    params = {"symbol": symbol, "interval": "1d", "limit": limit}
    resp = session.get(f"{BASE_URL}/api/v3/klines", params=params, timeout=15)
    resp.raise_for_status()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
    ]
    df = pd.DataFrame(resp.json(), columns=cols)
    if len(df) < 250:
        return symbol, None

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.normalize()

    df = prepare_indicators(df[["date", "open", "high", "low", "close", "volume"]])
    df.set_index("date", inplace=True)
    return symbol, df


def load_all_markets_concurrent(
    session: requests.Session,
    symbols: list[str],
) -> tuple[dict[str, pd.DataFrame], list[pd.Timestamp]]:
    """Descarga y procesa todos los pares simultáneamente mediante un pool de hilos."""
    market_data: dict[str, pd.DataFrame] = {}
    all_dates_set: set[pd.Timestamp] = set()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(fetch_and_prepare, session, sym, CANDLE_LIMIT): sym
            for sym in symbols
        }
        for future in as_completed(futures):
            sym = futures[future]
            try:
                symbol, df = future.result()
                if df is not None:
                    market_data[symbol] = df
                    all_dates_set.update(df.index[215:])
            except Exception as exc:
                print(f"[Aviso] Saltando {sym}: {exc}")

    return market_data, sorted(all_dates_set)


def run_portfolio_simulation(
    market_data: dict[str, pd.DataFrame],
    eval_dates: list[pd.Timestamp],
    strategy_type: str = "breakout_20d",
    init_atr_mult: float = 2.5,
    trail_atr_mult: float | None = 2.5,
    fixed_rr: float | None = None,
    use_btc_filter: bool = True,
    max_concurrent_pos: int = 1,
    monthly_deposit: float = 0.0,
) -> dict:
    """Simula día a día la cartera Spot con Trailing Stop dinámico, filtro BTC y comisiones."""
    cash = INITIAL_BALANCE
    total_deposited = INITIAL_BALANCE
    open_positions = []
    closed_trades = []
    equity_curve = []
    days_with_positions = 0
    btc_df = market_data.get("BTCUSDT")

    for day_idx, current_date in enumerate(eval_dates):
        if monthly_deposit > 0 and day_idx > 0 and day_idx % 30 == 0:
            cash += monthly_deposit
            total_deposited += monthly_deposit

        # 1. Revisar salidas (SL / Trailing Stop / TP fijo) en la vela de hoy
        still_open = []
        for pos in open_positions:
            df = market_data[pos["symbol"]]
            if current_date not in df.index:
                still_open.append(pos)
                continue

            bar = df.loc[current_date]
            hit_sl = bar["low"] <= pos["stop_loss"]
            hit_tp = (pos["take_profit"] is not None) and (bar["high"] >= pos["take_profit"])

            if hit_sl or hit_tp:
                if hit_sl:
                    exit_price = min(bar["open"], pos["stop_loss"])
                    exit_reason = "Trail_TP" if pos["stop_loss"] > pos["entry_price"] else "SL"
                else:
                    exit_price = pos["take_profit"]
                    exit_reason = "TP_Fijo"

                gross_proceeds = pos["qty"] * exit_price
                net_proceeds = gross_proceeds * (1.0 - FEE_RATE)
                pnl_usdt = net_proceeds - pos["pos_usdt"]
                r_mult = pnl_usdt / pos["risk_usdt"]

                cash += net_proceeds
                closed_trades.append({
                    "symbol": pos["symbol"],
                    "entry_date": pos["entry_date"],
                    "exit_date": current_date,
                    "reason": exit_reason,
                    "pnl_usdt": round(pnl_usdt, 2),
                    "r_mult": round(r_mult, 2),
                    "days_held": (current_date - pos["entry_date"]).days,
                })
            else:
                # Si la posición sigue abierta y usa Trailing Stop, elevar Stop Loss al cierre de hoy
                if trail_atr_mult is not None:
                    pos["highest_high"] = max(pos["highest_high"], bar["high"])
                    new_stop = pos["highest_high"] - (trail_atr_mult * bar["atr_14"])
                    if new_stop > pos["stop_loss"]:
                        pos["stop_loss"] = new_stop
                still_open.append(pos)

        open_positions = still_open

        # 2. Verificar filtro maestro de régimen en BTCUSDT (cerrado ayer t-1)
        btc_allows_long = True
        if use_btc_filter and btc_df is not None and current_date in btc_df.index:
            btc_loc = btc_df.index.get_loc(current_date)
            if btc_loc >= 215:
                btc_prev = btc_df.iloc[btc_loc - 1]
                btc_allows_long = bool(btc_prev["close"] > btc_prev["ema_200"])

        # 3. Buscar nuevas entradas en la apertura de hoy basadas en señal cerrada ayer (t-1)
        if btc_allows_long and len(open_positions) < max_concurrent_pos and cash >= MIN_ORDER_USDT:
            candidates = []
            held_symbols = {p["symbol"] for p in open_positions}

            for sym, df in market_data.items():
                if sym in held_symbols or current_date not in df.index:
                    continue
                loc = df.index.get_loc(current_date)
                if loc < 215:
                    continue

                prev = df.iloc[loc - 1]
                today = df.iloc[loc]

                if strategy_type == "macd_legacy":
                    cond = (
                        prev["consec_4d"]
                        and prev["ema_slope_up"]
                        and (prev["dist_ema200"] <= 0.20)
                        and (prev["adx_14"] >= 20.0)
                        and (prev["atr_pct"] >= 0.02)
                        and prev["macd_cross"]
                    )
                elif strategy_type == "breakout_20d":
                    cond = (
                        prev["above_ema200"]
                        and prev["breakout_20d"]
                        and (prev["adx_14"] >= 20.0)
                        and (prev["atr_pct"] >= 0.02)
                    )
                elif strategy_type == "pullback_ema50":
                    cond = (
                        prev["above_ema200"]
                        and (prev["ema_50"] > prev["ema_200"])
                        and prev["pullback_ema50"]
                        and (prev["adx_14"] >= 20.0)
                        and (prev["atr_pct"] >= 0.02)
                    )
                else:
                    cond = False

                if cond:
                    candidates.append((prev["adx_14"], sym, prev, today))

            candidates.sort(key=lambda x: (-x[0], x[1]))

            for _, sym, prev, today in candidates:
                if len(open_positions) >= max_concurrent_pos or cash < MIN_ORDER_USDT:
                    break

                entry_price = today["open"]
                stop_dist = init_atr_mult * prev["atr_14"]
                stop_loss = entry_price - stop_dist
                if stop_loss <= 0 or stop_dist <= 0:
                    continue

                stop_pct = stop_dist / entry_price
                take_profit = (entry_price + fixed_rr * stop_dist) if fixed_rr is not None else None

                unrealized = sum(
                    p["qty"] * market_data[p["symbol"]].loc[current_date]["open"]
                    if current_date in market_data[p["symbol"]].index else p["pos_usdt"]
                    for p in open_positions
                )
                current_equity = cash + unrealized
                risk_usdt = current_equity * RISK_PCT
                pos_usdt = min(risk_usdt / stop_pct, cash)

                if pos_usdt < MIN_ORDER_USDT:
                    continue

                net_invested = pos_usdt * (1.0 - FEE_RATE)
                qty = net_invested / entry_price
                cash -= pos_usdt

                hit_sl = today["low"] <= stop_loss
                hit_tp = (take_profit is not None) and (today["high"] >= take_profit)

                if hit_sl or hit_tp:
                    exit_price = min(today["open"], stop_loss) if hit_sl else take_profit
                    exit_reason = "SL" if hit_sl else "TP_Fijo"
                    net_proceeds = qty * exit_price * (1.0 - FEE_RATE)
                    pnl_usdt = net_proceeds - pos_usdt
                    cash += net_proceeds
                    closed_trades.append({
                        "symbol": sym,
                        "entry_date": current_date,
                        "exit_date": current_date,
                        "reason": exit_reason,
                        "pnl_usdt": round(pnl_usdt, 2),
                        "r_mult": round(pnl_usdt / risk_usdt, 2),
                        "days_held": 0,
                    })
                else:
                    highest_high = max(entry_price, today["high"])
                    if trail_atr_mult is not None:
                        new_stop = highest_high - (trail_atr_mult * today["atr_14"])
                        if new_stop > stop_loss:
                            stop_loss = new_stop

                    open_positions.append({
                        "symbol": sym,
                        "entry_date": current_date,
                        "entry_price": entry_price,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                        "highest_high": highest_high,
                        "pos_usdt": pos_usdt,
                        "risk_usdt": risk_usdt,
                        "qty": qty,
                    })

        if open_positions:
            days_with_positions += 1

        mtm_open = sum(
            p["qty"] * market_data[p["symbol"]].loc[current_date]["close"]
            if current_date in market_data[p["symbol"]].index else p["pos_usdt"]
            for p in open_positions
        )
        equity_curve.append(cash + mtm_open)

    eq_series = pd.Series(equity_curve)
    rolling_max = eq_series.cummax()
    drawdowns = (eq_series - rolling_max) / rolling_max
    max_dd_pct = abs(drawdowns.min()) * 100 if len(drawdowns) > 0 else 0.0

    trades_df = pd.DataFrame(closed_trades)
    total_trades = len(trades_df)
    if total_trades > 0:
        wins = trades_df[trades_df["pnl_usdt"] > 0]
        losses = trades_df[trades_df["pnl_usdt"] <= 0]
        win_rate = (len(wins) / total_trades) * 100
        avg_r = trades_df["r_mult"].mean()
        best_r = trades_df["r_mult"].max()
        gross_profit = wins["pnl_usdt"].sum()
        gross_loss = abs(losses["pnl_usdt"].sum())
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
        avg_days = trades_df["days_held"].mean()
    else:
        win_rate = avg_r = best_r = profit_factor = avg_days = 0.0

    final_equity = equity_curve[-1] if equity_curve else INITIAL_BALANCE
    net_trading_profit = final_equity - total_deposited
    time_in_market_pct = (days_with_positions / len(eval_dates)) * 100 if eval_dates else 0.0

    return {
        "Trades": total_trades,
        "Win_Rate_%": round(win_rate, 1),
        "Esperanza_R": round(avg_r, 3),
        "Mejor_R": round(best_r, 2),
        "Profit_Factor": round(profit_factor, 2),
        "Max_DD_%": round(max_dd_pct, 1),
        "Dias_Prom": round(avg_days, 1),
        "Tiempo_Inv_%": round(time_in_market_pct, 1),
        "Capital_Aportado": round(total_deposited, 2),
        "Balance_Final": round(final_equity, 2),
        "Ganancia_Neta_$": round(net_trading_profit, 2),
        "_trades_df": trades_df,
    }


def main():
    print(f"Descargando historial diario ({CANDLE_LIMIT} velas) de los top {NUM_PAIRS} pares USDT con {MAX_WORKERS} hilos...")
    session = create_http_session()

    try:
        t0 = time.perf_counter()
        symbols = get_top_liquid_symbols(session, NUM_PAIRS)
        market_data, all_dates = load_all_markets_concurrent(session, symbols)
        elapsed = time.perf_counter() - t0
    finally:
        session.close()

    if not all_dates:
        print("Error: No se pudieron descargar datos suficientes de Binance.")
        return

    start_str = all_dates[0].strftime("%Y-%m-%d")
    end_str = all_dates[-1].strftime("%Y-%m-%d")
    mid_idx = len(all_dates) // 2
    dates_h1 = all_dates[:mid_idx]
    dates_h2 = all_dates[mid_idx:]

    print(
        f"Descarga y cálculo completados en {elapsed:.2f}s | "
        f"Pares válidos: {len(market_data)} | Período: {start_str} -> {end_str} ({len(all_dates)} días)\n"
    )

    # (Nombre, strategy_type, init_atr_mult, trail_atr_mult, fixed_rr, use_btc_filter, max_pos)
    scenarios = [
        ("1. Anterior: MACD + 2.0R Fijo (2 pos, sin BTC)", "macd_legacy", 1.5, None, 2.0, False, 2),
        ("2. Breakout 20d + Trail 2.5x ATR + BTC (1 pos)", "breakout_20d", 2.5, 2.5, None, True, 1),
        ("3. Breakout 20d + Trail 3.0x ATR + BTC (1 pos)", "breakout_20d", 2.5, 3.0, None, True, 1),
        ("4. Pullback EMA50 + Trail 2.5x ATR + BTC (1 pos)", "pullback_ema50", 2.2, 2.5, None, True, 1),
    ]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1300)

    # 1. ESCENARIO A: PERÍODO COMPLETO SIN APORTES ($70 INICIALES)
    print("=" * 118)
    print("ESCENARIO A: PERÍODO COMPLETO — SOLO CAPITAL INICIAL ($70.00 USDT — SIN APORTES)")
    print("=" * 118)
    rows_solo = []
    trend_trades_df = None

    for name, stype, init_atr, trail_atr, f_rr, btc_f, max_p in scenarios:
        res = run_portfolio_simulation(
            market_data, all_dates,
            strategy_type=stype,
            init_atr_mult=init_atr,
            trail_atr_mult=trail_atr,
            fixed_rr=f_rr,
            use_btc_filter=btc_f,
            max_concurrent_pos=max_p,
            monthly_deposit=0.0,
        )
        if "2. Breakout 20d + Trail 2.5x" in name:
            trend_trades_df = res["_trades_df"]
        row = {k: v for k, v in res.items() if not k.startswith("_")}
        row["Estrategia"] = name
        rows_solo.append(row)

    cols_a = [
        "Estrategia", "Trades", "Win_Rate_%", "Esperanza_R", "Mejor_R",
        "Profit_Factor", "Max_DD_%", "Tiempo_Inv_%", "Balance_Final", "Ganancia_Neta_$"
    ]
    print(pd.DataFrame(rows_solo)[cols_a].to_string(index=False))

    # 2. ESCENARIO B: PERÍODO COMPLETO CON APORTES (+$20 CADA 30 DÍAS)
    print("\n" + "=" * 118)
    print(f"ESCENARIO B: PERÍODO COMPLETO — CON APORTES DE +${MONTHLY_DEPOSIT:.0f} USDT CADA 30 DÍAS")
    print("=" * 118)
    rows_dca = []
    for name, stype, init_atr, trail_atr, f_rr, btc_f, max_p in scenarios:
        res = run_portfolio_simulation(
            market_data, all_dates,
            strategy_type=stype,
            init_atr_mult=init_atr,
            trail_atr_mult=trail_atr,
            fixed_rr=f_rr,
            use_btc_filter=btc_f,
            max_concurrent_pos=max_p,
            monthly_deposit=MONTHLY_DEPOSIT,
        )
        row = {k: v for k, v in res.items() if not k.startswith("_")}
        row["Estrategia"] = name
        rows_dca.append(row)

    cols_b = [
        "Estrategia", "Trades", "Win_Rate_%", "Esperanza_R", "Mejor_R",
        "Profit_Factor", "Max_DD_%", "Capital_Aportado", "Balance_Final", "Ganancia_Neta_$"
    ]
    print(pd.DataFrame(rows_dca)[cols_b].to_string(index=False))

    # 3. VALIDACIÓN DIVIDIDA (TRAMO 1 vs. TRAMO 2 — ROBUSTEZ FUERA DE MUESTRA)
    h1_label = f"{dates_h1[0].strftime('%Y-%m-%d')} -> {dates_h1[-1].strftime('%Y-%m-%d')}"
    h2_label = f"{dates_h2[0].strftime('%Y-%m-%d')} -> {dates_h2[-1].strftime('%Y-%m-%d')}"
    print("\n" + "=" * 118)
    print(f"VALIDACIÓN DIVIDIDA (SIN APORTES): TRAMO 1 ({h1_label}) vs. TRAMO 2 ({h2_label})")
    print("=" * 118)
    split_rows = []
    for name, stype, init_atr, trail_atr, f_rr, btc_f, max_p in scenarios:
        r1 = run_portfolio_simulation(
            market_data, dates_h1, stype, init_atr, trail_atr, f_rr, btc_f, max_p, 0.0
        )
        r2 = run_portfolio_simulation(
            market_data, dates_h2, stype, init_atr, trail_atr, f_rr, btc_f, max_p, 0.0
        )
        split_rows.append({
            "Estrategia": name,
            "T1_Trades": r1["Trades"],
            "T1_Win_%": r1["Win_Rate_%"],
            "T1_Esp_R": r1["Esperanza_R"],
            "T1_Neto_$": r1["Ganancia_Neta_$"],
            "T2_Trades": r2["Trades"],
            "T2_Win_%": r2["Win_Rate_%"],
            "T2_Esp_R": r2["Esperanza_R"],
            "T2_Neto_$": r2["Ganancia_Neta_$"],
        })
    print(pd.DataFrame(split_rows).to_string(index=False))

    if trend_trades_df is not None and not trend_trades_df.empty:
        print("\n" + "-" * 118)
        print("ÚLTIMAS 10 OPERACIONES DE '2. Breakout 20d + Trail 2.5x ATR + BTC':")
        print(trend_trades_df.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()