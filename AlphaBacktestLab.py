#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AlphaBacktestLab.py — Backtester con lógica EXACTA del Scanner
==============================================================
Replica:
  · Dog Score (5 componentes, pesos 25/25/20/15/15)
  · Filtro Multi-Timeframe (trend, score, score+trend)
  · Simulación de salidas (TP, SL, Profit Lock, Trailing)
  · Métricas full / IS / OOS y comparación con validation del lab

Lee scanner_config.yaml y procesa cada activo con SUS parámetros.
No modifica ningún archivo existente del repositorio.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

try:
    import yaml as _yaml
except ImportError:
    _yaml = None
try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "alpha_backtest_lab")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════
# CONSTANTES DEL FILTRO MTF (ajustables si el motor real usa otros valores)
# ═════════════════════════════════════════════════════════════════════════
MTF_TREND_EMA = 200          # EMA para determinar tendencia en HTF
MTF_SCORE_THRESHOLD = 50.0   # Score HTF < 50 = sesgo bajista (para SHORT)

# Cap de días por timeframe
DAYS_CAP = {
    "1m": 3, "3m": 7, "5m": 14, "15m": 30,
    "30m": 60, "1h": 180, "2h": 180, "4h": 720,
    "6h": 720, "8h": 720, "12h": 720, "1d": 900,
}

# ═════════════════════════════════════════════════════════════════════════
# HTTP + FETCH
# ═════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    for attempt in range(retries):
        try:
            if _HAVE_RQ:
                r = _rq.get(url, params=params or {}, timeout=timeout)
                if r.status_code == 200:
                    return r.json()
            else:
                import urllib.request, urllib.parse
                qs = urllib.parse.urlencode(params or {})
                with urllib.request.urlopen(f"{url}?{qs}", timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def _normalize(df):
    if df is None or df.empty:
        return None
    cols = {c.lower(): c for c in df.columns}
    need = ["timestamp", "open", "high", "low", "close"]
    if not all(k in cols for k in need):
        return None
    out = pd.DataFrame({
        "timestamp": pd.to_numeric(df[cols["timestamp"]], errors="coerce"),
        "open": pd.to_numeric(df[cols["open"]], errors="coerce"),
        "high": pd.to_numeric(df[cols["high"]], errors="coerce"),
        "low": pd.to_numeric(df[cols["low"]], errors="coerce"),
        "close": pd.to_numeric(df[cols["close"]], errors="coerce"),
        "volume": pd.to_numeric(df[cols["volume"]], errors="coerce") if "volume" in cols else 0.0,
    }).dropna()
    return out.sort_values("timestamp").reset_index(drop=True) if len(out) > 30 else None


def _rows_to_df(rows):
    if not rows:
        return None
    return _normalize(pd.DataFrame(rows))


def _fetch_binance(base_sym, days, interval="1m"):
    base = "https://api.binance.com/api/v3/klines"
    pair = f"{base_sym}USDT"
    limit, end, rows = 1000, int(time.time() * 1000), []
    target = min(days * 1440, 200000)
    while len(rows) < target:
        data = _http_json(base, {"symbol": pair, "interval": interval,
                                  "limit": limit, "endTime": end})
        if not data:
            break
        for k in data:
            rows.append({"timestamp": k[0], "open": k[1], "high": k[2],
                         "low": k[3], "close": k[4], "volume": k[5]})
        end = data[0][0] - 1
        if len(data) < limit:
            break
        time.sleep(0.08)
    return _rows_to_df(rows)


def _fetch_bybit(base_sym, days, interval="1m"):
    base = "https://api.bybit.com/v5/market/kline"
    iv = {"1m": "1", "3m": "3", "5m": "5", "15m": "15", "30m": "30",
          "1h": "60", "2h": "120", "4h": "240"}.get(interval, "1")
    end, rows = int(time.time() * 1000), []
    target = min(days * 1440, 200000)
    while len(rows) < target:
        data = _http_json(base, {"category": "linear", "symbol": f"{base_sym}USDT",
                                  "interval": iv, "limit": 200, "end": end})
        if not data or data.get("retCode") != 0:
            break
        batch = data.get("result", {}).get("list", [])
        if not batch:
            break
        for k in batch:
            rows.append({"timestamp": int(k[0]), "open": k[1], "high": k[2],
                         "low": k[3], "close": k[4], "volume": k[5]})
        end = int(batch[-1][0]) - 1
        if len(batch) < 200:
            break
        time.sleep(0.08)
    return _rows_to_df(rows)


def _fetch_okx(base_sym, days, interval="1m"):
    base = "https://www.okx.com/api/v5/market/history-candles"
    iv = {"1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m",
          "1h": "1H", "2h": "2H", "4h": "4H"}.get(interval, "1m")
    inst, rows, after = f"{base_sym}-USDT", [], None
    target = min(days * 1440, 200000)
    for _ in range((target // 100) + 30):
        params = {"instId": inst, "bar": iv, "limit": "100"}
        if after:
            params["after"] = str(after)
        data = _http_json(base, params)
        if not data or data.get("code") != "0":
            break
        batch = data.get("data", [])
        if not batch:
            break
        for c in batch:
            if len(c) < 9 or c[8] != "1":
                continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                         "high": float(c[2]), "low": float(c[3]),
                         "close": float(c[4]), "volume": float(c[5])})
        after = min(int(c[0]) for c in batch)
        if len(rows) >= target:
            break
        time.sleep(0.1)
    return _rows_to_df(rows)


FETCHERS = {"binance": _fetch_binance, "bybit": _fetch_bybit, "okx": _fetch_okx}
EXCHAIN = ["binance", "bybit", "okx"]


def fetch_data(symbol, days, interval, exchange="auto", offline=False):
    base = symbol.split("/")[0].upper() if "/" in symbol else symbol.upper()
    cache = os.path.join(CACHE_DIR, f"{base}_{interval}_{days}d.csv")
    if offline and os.path.exists(cache):
        try:
            df = _normalize(pd.read_csv(cache))
            if df is not None:
                return df
        except Exception:
            pass
    if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < 3600:
        try:
            df = _normalize(pd.read_csv(cache))
            if df is not None and len(df) > 100:
                return df
        except Exception:
            pass
    order = EXCHAIN if exchange == "auto" else [exchange] + [e for e in EXCHAIN if e != exchange]
    for name in order:
        if name not in FETCHERS:
            continue
        try:
            df = FETCHERS[name](base, days, interval=interval)
            if df is not None and len(df) >= 200:
                try:
                    df.to_csv(cache, index=False)
                except Exception:
                    pass
                return df
        except Exception:
            pass
    return None


# ═════════════════════════════════════════════════════════════════════════
# INDICADORES + DOG SCORE
# ═════════════════════════════════════════════════════════════════════════
def rma(series, period):
    arr = np.asarray(series, dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) < period or period <= 0:
        return pd.Series(out)
    out[period - 1] = np.nanmean(arr[:period])
    alpha = 1.0 / period
    for i in range(period, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out)


def atr_calc(df, period=14):
    n = len(df)
    if n < 2:
        return np.full(n, np.nan)
    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values
    tr = np.maximum.reduce([high - low,
                            np.abs(high - np.roll(close, 1)),
                            np.abs(low - np.roll(close, 1))])
    tr[0] = high[0] - low[0]
    return rma(pd.Series(tr), period).values


def rsi_calc(close, period=14):
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def macd_hist(close, fast=12, slow=26, signal=9):
    s = pd.Series(close)
    ef = s.ewm(span=fast, adjust=False).mean()
    es = s.ewm(span=slow, adjust=False).mean()
    line = ef - es
    sig = line.ewm(span=signal, adjust=False).mean()
    return line - sig


def bollinger_calc(close, period=20, std_mult=2.0):
    s = pd.Series(close)
    mid = s.rolling(period).mean()
    std = s.rolling(period).std()
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    width = (upper - lower) / mid.replace(0, np.nan)
    return mid, upper, lower, width


def stoch_rsi_calc(close, period=14, sm_k=3, sm_d=3):
    r = rsi_calc(close, period)
    mn = r.rolling(period).min()
    mx = r.rolling(period).max()
    k = 100 * (r - mn) / (mx - mn).replace(0, np.nan)
    k = k.rolling(sm_k).mean()
    d = k.rolling(sm_d).mean()
    return k, d


def williams_r_calc(df, period=14):
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    hh = h.rolling(period).max()
    ll = l.rolling(period).min()
    return -100 * (hh - c) / (hh - ll).replace(0, np.nan)


def safe_tanh(x, clip=10.0):
    is_s = isinstance(x, pd.Series)
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64),
                        nan=0.0, posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(arr, -clip, clip))
    return pd.Series(out, index=x.index) if is_s else out


def to_score(raw, window=500, min_periods=100, sd_floor=1e-6):
    if isinstance(raw, np.ndarray):
        raw = pd.Series(raw)
    s = raw.astype(float)
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std().where(lambda v: v > sd_floor, sd_floor)
    z = (s - mu) / sd
    return (50 + 50 * safe_tanh(z * 0.7)).fillna(50.0)


def compute_dog_score(df):
    """Dog Score: 5 componentes, pesos 25/25/20/15/15."""
    close = df["close"].astype(float).values
    atr_arr = atr_calc(df, 14)
    rsi_arr = rsi_calc(close, 14).values
    macd_arr = macd_hist(close).values
    mid, up, lo, width = bollinger_calc(close)
    k, d = stoch_rsi_calc(close)
    wr = williams_r_calc(df).values

    c1 = to_score(-rsi_arr + 50).values
    c2 = to_score(macd_arr).values
    c3 = to_score(-width.fillna(0).values).values
    c4 = to_score(k.fillna(50).values).values
    c5 = to_score(wr).values

    w = [0.25, 0.25, 0.20, 0.15, 0.15]
    score = (w[0] * np.nan_to_num(c1, nan=50.0)
             + w[1] * np.nan_to_num(c2, nan=50.0)
             + w[2] * np.nan_to_num(c3, nan=50.0)
             + w[3] * np.nan_to_num(c4, nan=50.0)
             + w[4] * np.nan_to_num(c5, nan=50.0))

    out = df.copy()
    out["atr"] = atr_arr
    out["rsi"] = rsi_arr
    out["score"] = score
    return out


# ═════════════════════════════════════════════════════════════════════════
# FILTRO MULTI-TIMEFRAME (réplica de mtf_filter del Scanner)
# ═════════════════════════════════════════════════════════════════════════
def compute_htf_indicators(df_htf):
    """Añade score y EMA(MTF_TREND_EMA) al dataframe HTF."""
    out = compute_dog_score(df_htf)
    out["ema_trend"] = out["close"].astype(float).ewm(
        span=MTF_TREND_EMA, adjust=False
    ).mean()
    return out


def mtf_filter_pass(signal_idx, df_ltf, df_htf, mtf_cfg):
    """
    Aplica el filtro MTF. Devuelve True si la señal pasa.

    Modos:
      - trend:      precio HTF < EMA(200) → tendencia bajista (para SHORT)
      - score:      score HTF < 50 → sesgo bajista
      - score+trend: ambos
      - none:       no filtra
    """
    mode = (mtf_cfg or {}).get("mode", "none")
    if mode == "none" or df_htf is None or len(df_htf) < 50:
        return True

    # Alinear timestamp: buscar la vela HTF que contiene signal_idx
    ts = df_ltf["timestamp"].iloc[signal_idx]
    htf_idx = df_htf["timestamp"].searchsorted(ts, side="right") - 1
    if htf_idx < 0 or htf_idx >= len(df_htf):
        return False

    htf_row = df_htf.iloc[htf_idx]
    trend_ok = True
    score_ok = True

    if "trend" in mode:
        # Para SHORT: precio < EMA → tendencia bajista
        trend_ok = float(htf_row["close"]) < float(htf_row["ema_trend"])

    if "score" in mode:
        # Para SHORT: score HTF bajo → sesgo bajista
        score_ok = float(htf_row["score"]) < MTF_SCORE_THRESHOLD

    if mode == "trend":
        return trend_ok
    if mode == "score":
        return score_ok
    if mode == "score+trend":
        return trend_ok and score_ok
    return True


# ═════════════════════════════════════════════════════════════════════════
# SIMULADOR (exacto al YAML: TP, SL, Profit Lock, Trailing)
# ═════════════════════════════════════════════════════════════════════════
def simulate_short(df, entry_idx, entry_price, atr_val, p):
    sl_type = p["sl_type"]
    sl_value = p["sl_value"]
    tp_type = p["tp_type"]
    tp_value = p["tp_value"]
    pl_enabled = p["pl_enabled"]
    pl_trigger = p["pl_trigger"]
    pl_offset = p["pl_offset"]
    trail_enabled = p["trail_enabled"]
    trail_mode = p["trail_mode"]
    trail_act = p["trail_activation"]
    trail_dist = p["trail_dist_atr"]
    max_bars = p.get("max_bars", 500)

    # SL inicial
    if sl_type == "atr":
        stop = entry_price + sl_value * atr_val
    else:
        stop = entry_price * (1 + sl_value / 100.0)

    # TP inicial
    if tp_type == "rr":
        risk = stop - entry_price
        target = entry_price - tp_value * risk
    else:
        target = entry_price * (1 - tp_value / 100.0)

    pl_active = False
    trail_active = False
    best_price = entry_price
    trail_stop = None
    exit_price = None
    exit_reason = "max_bars"
    bars_held = 0

    for i in range(entry_idx + 1, min(entry_idx + max_bars, len(df))):
        bars_held = i - entry_idx
        high = float(df["high"].iloc[i])
        low = float(df["low"].iloc[i])

        if low < best_price:
            best_price = low

        # SL
        if high >= stop:
            exit_price, exit_reason = stop, "stop"
            break
        # TP
        if low <= target:
            exit_price, exit_reason = target, "target"
            break

        # Profit Lock
        if pl_enabled and not pl_active:
            profit_pct = (entry_price - low) / entry_price * 100.0
            if profit_pct >= pl_trigger:
                pl_active = True
                new_stop = entry_price * (1 - pl_offset / 100.0)
                stop = min(stop, new_stop)

        # Trailing
        if trail_enabled:
            if not trail_active:
                if trail_mode == "immediate":
                    trail_active = True
                elif trail_mode == "activation":
                    profit_pct = (entry_price - low) / entry_price * 100.0
                    if profit_pct >= trail_act:
                        trail_active = True
            if trail_active:
                new_trail = best_price + trail_dist * atr_val
                trail_stop = new_trail if trail_stop is None else min(trail_stop, new_trail)
                if high >= trail_stop:
                    exit_price, exit_reason = trail_stop, "trailing"
                    break

    if exit_price is None:
        last = min(entry_idx + max_bars, len(df) - 1)
        exit_price = float(df["close"].iloc[last])
        exit_reason = "max_bars"

    pnl_pct = (entry_price - exit_price) / entry_price * 100.0
    return {
        "entry_idx": entry_idx,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "bars_held": bars_held,
        "pnl_pct": pnl_pct,
    }


# ═════════════════════════════════════════════════════════════════════════
# MÉTRICAS
# ═════════════════════════════════════════════════════════════════════════
def compute_metrics(trades):
    if not trades:
        return {"n_trades": 0, "pf": 0.0, "wr": 0.0, "expectancy": 0.0,
                "drawdown": 0.0, "sharpe": 0.0, "sortino": 0.0,
                "calmar": 0.0, "recovery": 0.0, "avg_bars": 0.0}
    pnls = np.array([t["pnl_pct"] for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    wr = len(wins) / len(pnls) * 100.0 if len(pnls) else 0.0
    exp = float(pnls.mean()) if len(pnls) else 0.0

    equity = np.cumsum(pnls) / 100.0
    peak = np.maximum.accumulate(equity)
    dd = float((peak - equity).max()) if len(equity) else 0.0

    if len(pnls) > 1 and pnls.std(ddof=1) > 0:
        sharpe = float(pnls.mean() / pnls.std(ddof=1) * math.sqrt(252))
    else:
        sharpe = 0.0
    downside = pnls[pnls < 0]
    if len(downside) > 1 and downside.std(ddof=1) > 0:
        sortino = float(pnls.mean() / downside.std(ddof=1) * math.sqrt(252))
    else:
        sortino = 0.0

    calmar = (exp * 252 / dd) if dd > 0 else 0.0
    recovery = (float(pnls.sum()) / dd) if dd > 0 else 0.0
    avg_bars = float(np.mean([t["bars_held"] for t in trades]))

    return {
        "n_trades": int(len(pnls)),
        "pf": float(pf),
        "wr": float(wr),
        "expectancy": float(exp),
        "drawdown": float(dd),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "recovery": float(recovery),
        "avg_bars": float(avg_bars),
    }


# ═════════════════════════════════════════════════════════════════════════
# EJECUCIÓN POR ACTIVO (con filtro MTF)
# ═════════════════════════════════════════════════════════════════════════
def run_asset(symbol, asset_cfg, meta, days_cap_override=0, exchange="auto"):
    tf = asset_cfg["timeframe"]
    direction = asset_cfg.get("direction", "SHORT")
    threshold = float(asset_cfg.get("threshold", 20.0))
    htf = asset_cfg.get("htf")
    mtf_cfg = asset_cfg.get("mtf_filter", {}) or {}

    days_cfg = int(meta.get("days", 900))
    cap = DAYS_CAP.get(tf, 180)
    days = min(days_cfg, cap)
    if days_cap_override and days_cap_override > 0:
        days = min(days, days_cap_override)

    df_ltf = fetch_data(symbol, days, interval=tf, exchange=exchange)
    if df_ltf is None or len(df_ltf) < 200:
        return {"symbol": symbol, "timeframe": tf, "error": "no_data",
                "days_used": days}

    df_ltf = compute_dog_score(df_ltf)

    # Cargar HTF si el filtro MTF está activo
    df_htf = None
    if mtf_cfg.get("enabled", False) and htf:
        days_htf = min(days_cfg, DAYS_CAP.get(htf, 720))
        df_htf_raw = fetch_data(symbol, days_htf, interval=htf, exchange=exchange)
        if df_htf_raw is not None and len(df_htf_raw) > 50:
            df_htf = compute_htf_indicators(df_htf_raw)

    p = {
        "sl_type": asset_cfg["sl"]["type"],
        "sl_value": float(asset_cfg["sl"]["value"]),
        "tp_type": asset_cfg["tp"]["type"],
        "tp_value": float(asset_cfg["tp"]["value"]),
        "pl_enabled": bool(asset_cfg.get("profit_lock", {}).get("enabled", False)),
        "pl_trigger": float(asset_cfg.get("profit_lock", {}).get("trigger_pct", 0.0)),
        "pl_offset": float(asset_cfg.get("profit_lock", {}).get("offset_pct", 0.0)),
        "trail_enabled": bool(asset_cfg.get("trailing", {}).get("enabled", False)),
        "trail_mode": asset_cfg.get("trailing", {}).get("mode", "none"),
        "trail_activation": float(asset_cfg.get("trailing", {}).get("activation_pct", 0.0)),
        "trail_dist_atr": float(asset_cfg.get("trailing", {}).get("dist_atr", 1.0)),
        "max_bars": 500,
    }

    warmup = int(meta.get("warmup_bars", 300))
    trades_full, trades_is, trades_oos = [], [], []
    split_idx = int(len(df_ltf) * 0.6)

    i = warmup
    while i < len(df_ltf) - 1:
        if df_ltf["score"].iloc[i] >= threshold:
            # Aplicar filtro MTF
            if not mtf_filter_pass(i, df_ltf, df_htf, mtf_cfg):
                i += 1
                continue

            ep = float(df_ltf["close"].iloc[i])
            av = float(df_ltf["atr"].iloc[i]) if not pd.isna(df_ltf["atr"].iloc[i]) else ep * 0.01
            if av <= 0:
                i += 1
                continue

            t = simulate_short(df_ltf, i, ep, av, p)
            trades_full.append(t)
            if t["entry_idx"] < split_idx:
                trades_is.append(t)
            else:
                trades_oos.append(t)
            i = t["entry_idx"] + max(1, t["bars_held"]) + 1
        else:
            i += 1

    full = compute_metrics(trades_full)
    is_m = compute_metrics(trades_is)
    oos_m = compute_metrics(trades_oos)

    lab = asset_cfg.get("validation", {}) or {}

    return {
        "symbol": symbol,
        "timeframe": tf,
        "htf": htf,
        "days_used": days,
        "bars": len(df_ltf),
        "direction": direction,
        "threshold": threshold,
        "mtf_mode": mtf_cfg.get("mode", "none") if mtf_cfg.get("enabled") else "none",
        "params": p,
        "full": full,
        "is": is_m,
        "oos": oos_m,
        "lab": {
            "n_trades": lab.get("n_trades"),
            "pf_oos": lab.get("pf_oos"),
            "wr_oos": lab.get("wr_oos"),
            "exp_oos": lab.get("exp_oos"),
            "n_oos": lab.get("n_oos"),
            "pbo": lab.get("pbo"),
            "wfo": lab.get("wfo_consistency"),
            "approved": lab.get("approved"),
        },
    }


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="scanner_config.yaml")
    ap.add_argument("--assets", default="", help="csv de símbolos (vacío=todos)")
    ap.add_argument("--include-rejected", action="store_true")
    ap.add_argument("--days-cap", type=int, default=0)
    ap.add_argument("--exchange", default="auto")
    ap.add_argument("--output-dir", default=RESULTS_DIR)
    args = ap.parse_args()

    if _yaml is None:
        print("ERROR: PyYAML requerido")
        return 1
    if not os.path.exists(args.config):
        print(f"ERROR: no existe {args.config}")
        return 1

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = _yaml.safe_load(fh) or {}

    meta = cfg.get("meta", {}) or {}
    assets = cfg.get("assets", {}) or {}

    wanted = {s.strip().upper() for s in args.assets.split(",") if s.strip()}
    targets = []
    for sym, acfg in assets.items():
        if not acfg.get("enabled", False):
            continue
        if not args.include_rejected:
            lab_approved = (acfg.get("validation", {}) or {}).get("approved", False)
            if not lab_approved:
                continue
        if wanted and sym.upper() not in wanted:
            continue
        targets.append((sym, acfg))

    print(f"[AlphaBacktestLab] {len(targets)} assets a procesar")
    print(f"[AlphaBacktestLab] meta.days={meta.get('days')} warmup={meta.get('warmup_bars')}")
    print(f"[AlphaBacktestLab] MTF_TREND_EMA={MTF_TREND_EMA} "
          f"MTF_SCORE_THRESHOLD={MTF_SCORE_THRESHOLD}")

    rows = []
    for idx, (sym, acfg) in enumerate(targets, 1):
        print(f"[{idx}/{len(targets)}] {sym} ({acfg.get('timeframe')}"
              f"{', MTF=' + acfg.get('mtf_filter', {}).get('mode', '') if acfg.get('mtf_filter', {}).get('enabled') else ''})...",
              end="", flush=True)
        try:
            res = run_asset(sym, acfg, meta,
                            days_cap_override=args.days_cap,
                            exchange=args.exchange)
        except Exception as exc:
            print(f" ERROR {type(exc).__name__}: {exc}")
            rows.append({"symbol": sym, "timeframe": acfg.get("timeframe"),
                         "error": str(exc)})
            continue

        if "error" in res:
            print(f" {res['error']}")
            rows.append(res)
            continue

        full = res["full"]
        oos = res["oos"]
        lab = res["lab"]

        def _d(a, b):
            if a is None or b is None:
                return None
            try:
                return round(float(a) - float(b), 3)
            except Exception:
                return None

        rows.append({
            "symbol": sym,
            "timeframe": res["timeframe"],
            "htf": res["htf"],
            "mtf_mode": res["mtf_mode"],
            "days_used": res["days_used"],
            "bars": res["bars"],
            "threshold": res["threshold"],
            "full_trades": full["n_trades"],
            "full_pf": round(full["pf"], 3),
            "full_wr": round(full["wr"], 2),
            "full_exp": round(full["expectancy"], 3),
            "full_dd": round(full["drawdown"], 3),
            "oos_trades": oos["n_trades"],
            "oos_pf": round(oos["pf"], 3),
            "oos_wr": round(oos["wr"], 2),
            "oos_exp": round(oos["expectancy"], 3),
            "lab_trades": lab["n_trades"],
            "lab_pf": lab["pf_oos"],
            "lab_wr": lab["wr_oos"],
            "lab_exp": lab["exp_oos"],
            "lab_n_oos": lab["n_oos"],
            "d_pf_oos": _d(oos["pf"], lab["pf_oos"]),
            "d_wr_oos": _d(oos["wr"], lab["wr_oos"]),
            "d_exp_oos": _d(oos["expectancy"], lab["exp_oos"]),
            "d_n_oos": _d(oos["n_trades"], lab["n_oos"]),
            "pbo": lab["pbo"],
            "wfo": lab["wfo"],
        })
        print(f" trades={full['n_trades']} PF={full['pf']:.2f} "
              f"WR={full['wr']:.1f}% Exp={full['expectancy']:.2f}% "
              f"| OOS PF={oos['pf']:.2f} (lab {lab['pf_oos']})")

    if not rows:
        print("[AlphaBacktestLab] sin resultados")
        return 0

    df_out = pd.DataFrame(rows)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, f"verification_{stamp}.csv")
    df_out.to_csv(csv_path, index=False)

    json_path = os.path.join(out_dir, f"verification_{stamp}.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"generated_at": datetime.now(timezone.utc).isoformat(),
                   "config": args.config,
                   "n_assets": len(rows),
                   "mtf_trend_ema": MTF_TREND_EMA,
                   "mtf_score_threshold": MTF_SCORE_THRESHOLD,
                   "rows": rows}, fh, indent=2, default=str)

    print(f"\n[AlphaBacktestLab] CSV → {csv_path}")
    print(f"[AlphaBacktestLab] JSON → {json_path}")

    valid = [r for r in rows if "error" not in r]
    if valid:
        avg_pf = np.mean([r["full_pf"] for r in valid])
        avg_wr = np.mean([r["full_wr"] for r in valid])
        avg_exp = np.mean([r["full_exp"] for r in valid])
        print(f"\n=== GLOBAL ===")
        print(f"Activos: {len(valid)}")
        print(f"PF medio: {avg_pf:.3f}")
        print(f"WR medio: {avg_wr:.2f}%")
        print(f"Exp media: {avg_exp:.3f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
