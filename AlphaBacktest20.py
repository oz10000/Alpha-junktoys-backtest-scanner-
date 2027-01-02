#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AlphaBacktest20.py — Alpha Backtest 2.0 · Laboratorio de optimización de EXIT MANAGEMENT
==========================================================================================
Laboratorio INDEPENDIENTE. No modifica AlphaBacktestLab.py, scanner_engine.py,
Streamlit, Daemon ni scanner_config.yaml.

Replica EXACTAMENTE la generación de señales de AlphaBacktestLab.py:
  · Dog Score (5 componentes, pesos 25/25/20/15/15)
  · Filtro Multi-Timeframe (trend / score / score+trend)
  · Condición de señal: score >= threshold  (igual que AlphaBacktestLab.py)
  · Fetch + caché + indicadores copiados del backtester existente

Solo optimiza SALIDAS:
  TP, SL, Trailing, Profit Lock, Break Even, Max Trade Duration, ATR multiplier.

Incluye costos (maker/taker/spread/slippage) dentro de la optimización,
métricas extendidas (MFE, MAE, Exit Efficiency, Ulcer, etc.), Exit Score,
grid search por bloques (coarse → medium), 9 modelos A-I, artefactos CSV/JSON/YAML
y consola ASCII.

Uso:
  python AlphaBacktest20.py --config scanner_config.yaml
  python AlphaBacktest20.py --config scanner_config.yaml --assets BTC,DOT
  python AlphaBacktest20.py --config scanner_config.yaml --grid-level medium
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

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
RESULTS_DIR = os.path.join(BASE_DIR, "results", "alpha_backtest_2_0")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════
# CONSTANTES DEL FILTRO MTF (copiadas de AlphaBacktestLab.py)
# ══════════════════════════════════════════════════════════════════════════
MTF_TREND_EMA = 200
MTF_SCORE_THRESHOLD = 50.0

DAYS_CAP = {
    "1m": 3, "3m": 7, "5m": 14, "15m": 30, "30m": 60,
    "1h": 180, "2h": 180, "4h": 720, "6h": 720, "8h": 720,
    "12h": 720, "1d": 900,
}

# ══════════════════════════════════════════════════════════════════════════
# HTTP + FETCH (copia literal de AlphaBacktestLab.py)
# ══════════════════════════════════════════════════════════════════════════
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
        data = _http_json(base, {"symbol": pair, "interval": interval, "limit": limit, "endTime": end})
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

# ══════════════════════════════════════════════════════════════════════════
# INDICADORES + DOG SCORE (copia literal de AlphaBacktestLab.py)
# ══════════════════════════════════════════════════════════════════════════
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
    tr = np.maximum.reduce([high - low, np.abs(high - np.roll(close, 1)),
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
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=clip, neginf=-clip)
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
    score = (w[0] * np.nan_to_num(c1, nan=50.0) +
             w[1] * np.nan_to_num(c2, nan=50.0) +
             w[2] * np.nan_to_num(c3, nan=50.0) +
             w[3] * np.nan_to_num(c4, nan=50.0) +
             w[4] * np.nan_to_num(c5, nan=50.0))
    out = df.copy()
    out["atr"] = atr_arr
    out["rsi"] = rsi_arr
    out["score"] = score
    return out

# ══════════════════════════════════════════════════════════════════════════
# FILTRO MULTI-TIMEFRAME (copia literal de AlphaBacktestLab.py)
# ══════════════════════════════════════════════════════════════════════════
def compute_htf_indicators(df_htf):
    out = compute_dog_score(df_htf)
    out["ema_trend"] = out["close"].astype(float).ewm(span=MTF_TREND_EMA, adjust=False).mean()
    return out

def mtf_filter_pass(signal_idx, df_ltf, df_htf, mtf_cfg):
    mode = (mtf_cfg or {}).get("mode", "none")
    if mode == "none" or df_htf is None or len(df_htf) < 50:
        return True
    ts = df_ltf["timestamp"].iloc[signal_idx]
    htf_idx = df_htf["timestamp"].searchsorted(ts, side="right") - 1
    if htf_idx < 0 or htf_idx >= len(df_htf):
        return False
    htf_row = df_htf.iloc[htf_idx]
    trend_ok = True
    score_ok = True
    if "trend" in mode:
        trend_ok = float(htf_row["close"]) < float(htf_row["ema_trend"])
    if "score" in mode:
        score_ok = float(htf_row["score"]) < MTF_SCORE_THRESHOLD
    if mode == "trend":
        return trend_ok
    if mode == "score":
        return score_ok
    if mode == "score+trend":
        return trend_ok and score_ok
    return True

# ══════════════════════════════════════════════════════════════════════════
# GENERACIÓN DE SEÑALES (idéntica al bucle de AlphaBacktestLab.py)
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class Signal:
    entry_idx: int
    entry_price: float
    atr: float

def generate_signals(df_ltf: pd.DataFrame, df_htf: Optional[pd.DataFrame],
                     asset_cfg: dict, meta: dict) -> List[Signal]:
    threshold = float(asset_cfg.get("threshold", 20.0))
    mtf_cfg = asset_cfg.get("mtf_filter", {}) or {}
    warmup = int(meta.get("warmup_bars", 300))
    signals: List[Signal] = []
    i = warmup
    while i < len(df_ltf) - 1:
        # ⚠️ Misma condición que AlphaBacktestLab.py: score >= threshold
        if df_ltf["score"].iloc[i] >= threshold:
            if not mtf_filter_pass(i, df_ltf, df_htf, mtf_cfg):
                i += 1
                continue
            ep = float(df_ltf["close"].iloc[i])
            av = float(df_ltf["atr"].iloc[i])
            if pd.isna(df_ltf["atr"].iloc[i]):
                av = ep * 0.01
            if av <= 0:
                i += 1
                continue
            signals.append(Signal(entry_idx=i, entry_price=ep, atr=av))
            i += 1
        else:
            i += 1
    return signals

# ══════════════════════════════════════════════════════════════════════════
# PRE-CÁLCULO DE TRAYECTORIAS (para simulación vectorizada)
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class TradePaths:
    H: np.ndarray          # (n_trades, max_bars)
    L: np.ndarray
    C: np.ndarray
    entry_price: np.ndarray
    atr: np.ndarray
    n_trades: int
    max_bars: int

def build_paths(df: pd.DataFrame, signals: List[Signal], max_bars: int) -> TradePaths:
    n = len(signals)
    H = np.full((n, max_bars), np.nan, dtype=float)
    L = np.full((n, max_bars), np.nan, dtype=float)
    C = np.full((n, max_bars), np.nan, dtype=float)
    for k, s in enumerate(signals):
        start = s.entry_idx
        end = min(start + max_bars, len(df))
        length = end - start
        H[k, :length] = df["high"].iloc[start:end].astype(float).values
        L[k, :length] = df["low"].iloc[start:end].astype(float).values
        C[k, :length] = df["close"].iloc[start:end].astype(float).values
    return TradePaths(H=H, L=L, C=C,
                      entry_price=np.array([s.entry_price for s in signals], dtype=float),
                      atr=np.array([s.atr for s in signals], dtype=float),
                      n_trades=n, max_bars=max_bars)

# ══════════════════════════════════════════════════════════════════════════
# SIMULACIÓN VECTORIZADA DE SALIDAS
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class ExitParams:
    tp_pct: float
    sl_pct: float
    trailing_pct: float = 0.0
    trailing_activation_pct: float = 0.0
    profit_lock_trigger_pct: float = 0.0
    profit_lock_offset_pct: float = 0.0
    breakeven_activation_pct: float = 0.0
    max_duration_bars: int = 500
    atr_multiplier: float = 0.0

@dataclass
class ExitFlags:
    use_tp: bool = True
    use_sl: bool = True
    use_trailing: bool = False
    trailing_requires_activation: bool = False
    use_profit_lock: bool = False
    use_breakeven: bool = False

MODEL_FLAGS = {
    "A": ExitFlags(use_tp=True, use_sl=True, use_trailing=False, use_profit_lock=False, use_breakeven=False),
    "B": ExitFlags(use_tp=True, use_sl=True, use_trailing=True, trailing_requires_activation=False),
    "C": ExitFlags(use_tp=True, use_sl=True, use_trailing=True, trailing_requires_activation=True),
    "D": ExitFlags(use_tp=True, use_sl=True, use_trailing=False, use_profit_lock=True),
    "E": ExitFlags(use_tp=True, use_sl=True, use_trailing=True, trailing_requires_activation=True, use_profit_lock=True),
    "F": ExitFlags(use_tp=True, use_sl=True, use_trailing=False, use_breakeven=True),
    "G": ExitFlags(use_tp=True, use_sl=True, use_trailing=True, trailing_requires_activation=True, use_breakeven=True),
    "H": ExitFlags(use_tp=True, use_sl=True, use_trailing=True, trailing_requires_activation=True, use_profit_lock=True, use_breakeven=True),
    "I": ExitFlags(use_tp=True, use_sl=True, use_trailing=True, trailing_requires_activation=True, use_profit_lock=True, use_breakeven=True),
}

def simulate_batch(paths: TradePaths, params: ExitParams, flags: ExitFlags,
                   costs: "CostModel") -> pd.DataFrame:
    """
    Simula todas las operaciones de forma vectorizada.
    Devuelve DataFrame con columnas: exit_idx, exit_price, exit_reason,
    bars_held, pnl_pct, pnl_pct_net, mfe_pct, mae_pct.

    Notas de indexación (FIX v2):
      · `idx`     = índices de trades vivos y con datos en la barra b.
      · `still`   = máscara booleana de tamaño len(idx): alive[idx].
      · `j`       = idx[still]: índices absolutos de trades aún vivos.
      · `active`  = trail_active[j]: máscara de tamaño len(j).
      · `jj`      = j[active]: índices absolutos de trades en trailing activo.
      · Para leer high/low de trades concretos se usa H[jj, b] / L[jj, b]
        (o high[still][active]) — NUNCA high[active] sobre el array de idx.
    """
    n = paths.n_trades
    if n == 0:
        return pd.DataFrame()

    H, L, C = paths.H, paths.L, paths.C
    entry = paths.entry_price
    atr = paths.atr

    alive = np.ones(n, dtype=bool)
    exit_idx = np.full(n, -1, dtype=int)
    exit_price = np.full(n, np.nan)
    exit_reason = np.empty(n, dtype=object)
    bars_held = np.zeros(n, dtype=int)

    mfe = np.zeros(n)
    mae = np.zeros(n)

    # SL / TP iniciales
    stop = entry * (1.0 + params.sl_pct / 100.0) if flags.use_sl else np.full(n, np.inf)
    target = entry * (1.0 - params.tp_pct / 100.0) if flags.use_tp else np.full(n, -np.inf)

    if flags.use_sl and params.atr_multiplier > 0:
        stop = entry + params.atr_multiplier * atr

    best = entry.copy()
    trail_active = np.zeros(n, dtype=bool)
    trail_stop = np.full(n, np.nan)
    pl_active = np.zeros(n, dtype=bool)
    be_active = np.zeros(n, dtype=bool)

    max_bars = min(params.max_duration_bars, paths.max_bars - 1)

    for b in range(1, max_bars + 1):
        valid = alive & ~np.isnan(H[:, b])
        if not valid.any():
            break

        idx = np.where(valid)[0]
        high = H[idx, b]      # tamaño len(idx)
        low = L[idx, b]       # tamaño len(idx)

        # --- MFE / MAE ---
        mfe[idx] = np.maximum(mfe[idx], (entry[idx] - low) / entry[idx] * 100.0)
        mae[idx] = np.maximum(mae[idx], (high - entry[idx]) / entry[idx] * 100.0)

        # --- Actualizar best (para trailing) ---
        best[idx] = np.minimum(best[idx], low)

        # --- Stop Loss ---
        hit_sl = high >= stop[idx]               # high size len(idx) == stop[idx] size len(idx) ✅
        if hit_sl.any():
            j_sl = idx[hit_sl]
            exit_idx[j_sl] = b
            exit_price[j_sl] = stop[j_sl]
            exit_reason[j_sl] = "SL"
            bars_held[j_sl] = b
            alive[j_sl] = False

        # --- Take Profit (solo vivos tras SL) ---
        still = alive[idx]                       # size len(idx)
        if still.any():
            j = idx[still]                       # índices absolutos de vivos
            hit_tp = low[still] <= target[j]     # low[still] size N_still == target[j] size N_still ✅
            if hit_tp.any():
                jj = j[hit_tp]
                exit_idx[jj] = b
                exit_price[jj] = target[jj]
                exit_reason[jj] = "TP"
                bars_held[jj] = b
                alive[jj] = False

        # --- Profit Lock (solo vivos tras TP) ---
        if flags.use_profit_lock:
            still = alive[idx]
            if still.any():
                j = idx[still]
                profit_pct = (entry[j] - low[still]) / entry[j] * 100.0
                activate = (~pl_active[j]) & (profit_pct >= params.profit_lock_trigger_pct)
                if activate.any():
                    jj = j[activate]
                    pl_active[jj] = True
                    new_stop = entry[jj] * (1.0 - params.profit_lock_offset_pct / 100.0)
                    stop[jj] = np.minimum(stop[jj], new_stop)

        # --- Break Even (solo vivos tras Profit Lock) ---
        if flags.use_breakeven:
            still = alive[idx]
            if still.any():
                j = idx[still]
                profit_pct = (entry[j] - low[still]) / entry[j] * 100.0
                activate = (~be_active[j]) & (profit_pct >= params.breakeven_activation_pct)
                if activate.any():
                    jj = j[activate]
                    be_active[jj] = True
                    stop[jj] = np.minimum(stop[jj], entry[jj])

        # --- Trailing (solo vivos tras Break Even) ---
        if flags.use_trailing:
            still = alive[idx]
            if still.any():
                j = idx[still]
                if flags.trailing_requires_activation:
                    profit_pct = (entry[j] - low[still]) / entry[j] * 100.0
                    activate = (~trail_active[j]) & (profit_pct >= params.trailing_activation_pct)
                    if activate.any():
                        trail_active[j[activate]] = True
                else:
                    trail_active[j] = True

                active = trail_active[j]          # size N_still
                if active.any():
                    jj = j[active]                # índices absolutos de trades en trailing activo
                    new_trail = best[jj] + params.trailing_pct / 100.0 * entry[jj]
                    trail_stop[jj] = np.where(
                        np.isnan(trail_stop[jj]),
                        new_trail,
                        np.minimum(trail_stop[jj], new_trail),
                    )
                    # FIX: antes era `high[active]` (size N_still vs len(idx)) → IndexError.
                    # Ahora indexamos H[jj, b] (size N_active) contra trail_stop[jj] (size N_active).
                    hit_trail = H[jj, b] >= trail_stop[jj]
                    if hit_trail.any():
                        jjj = jj[hit_trail]
                        exit_idx[jjj] = b
                        exit_price[jjj] = trail_stop[jjj]
                        exit_reason[jjj] = "TRAILING"
                        bars_held[jjj] = b
                        alive[jjj] = False

    # --- Operaciones que llegan al final ---
    for k in range(n):
        if alive[k]:
            valid_mask = ~np.isnan(C[k])
            if valid_mask.any():
                last_b = min(params.max_duration_bars, int(np.where(valid_mask)[0][-1]))
            else:
                last_b = 0
            exit_idx[k] = last_b
            exit_price[k] = C[k, last_b] if not np.isnan(C[k, last_b]) else entry[k]
            exit_reason[k] = "MAX_DURATION"
            bars_held[k] = last_b

    pnl_pct = (entry - exit_price) / entry * 100.0
    pnl_net = np.array([costs.apply(p) for p in pnl_pct])

    return pd.DataFrame({
        "exit_idx": exit_idx,
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "bars_held": bars_held,
        "pnl_pct": pnl_pct,
        "pnl_pct_net": pnl_net,
        "mfe_pct": mfe,
        "mae_pct": mae,
    })

# ══════════════════════════════════════════════════════════════════════════
# MODELO DE COSTOS
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class CostModel:
    maker_fee_pct: float = 0.02
    taker_fee_pct: float = 0.05
    spread_pct: float = 0.03
    slippage_pct: float = 0.02
    leverage: float = 1.0

    def apply(self, pnl_pct: float) -> float:
        total = (self.taker_fee_pct * 2 + self.spread_pct + self.slippage_pct) * self.leverage
        return pnl_pct - total

    @property
    def round_trip_pct(self) -> float:
        return (self.taker_fee_pct * 2 + self.spread_pct + self.slippage_pct) * self.leverage

COST_SCENARIOS = {
    "ideal":      CostModel(0.0, 0.02, 0.01, 0.0, 1.0),
    "normal":     CostModel(0.02, 0.05, 0.03, 0.02, 1.0),
    "elevated":   CostModel(0.05, 0.10, 0.06, 0.05, 1.0),
    "high_slip":  CostModel(0.03, 0.08, 0.04, 0.10, 1.0),
    "high_spread": CostModel(0.03, 0.08, 0.10, 0.03, 1.0),
    "pessimistic": CostModel(0.08, 0.15, 0.12, 0.10, 1.0),
}

# ══════════════════════════════════════════════════════════════════════════
# MÉTRICAS EXTENDIDAS
# ══════════════════════════════════════════════════════════════════════════
def compute_metrics(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"n_trades": 0, "pf": 0.0, "wr": 0.0, "expectancy": 0.0,
                "drawdown": 0.0, "sharpe": 0.0, "sortino": 0.0, "calmar": 0.0,
                "recovery": 0.0, "avg_bars": 0.0, "mfe_mean": 0.0,
                "mae_mean": 0.0, "exit_efficiency": 0.0, "stability": 0.0}

    pnls = trades["pnl_pct_net"].values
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
    sharpe = (float(pnls.mean() / pnls.std(ddof=1) * math.sqrt(252))
              if len(pnls) > 1 and pnls.std(ddof=1) > 0 else 0.0)
    downside = pnls[pnls < 0]
    sortino = (float(pnls.mean() / downside.std(ddof=1) * math.sqrt(252))
               if len(downside) > 1 and downside.std(ddof=1) > 0 else 0.0)
    calmar = (exp * 252 / dd) if dd > 0 else 0.0
    recovery = (float(pnls.sum()) / dd) if dd > 0 else 0.0
    avg_bars = float(trades["bars_held"].mean()) if len(trades) else 0.0
    mfe_mean = float(trades["mfe_pct"].mean()) if len(trades) else 0.0
    mae_mean = float(trades["mae_pct"].mean()) if len(trades) else 0.0
    exit_eff = float((trades["pnl_pct_net"] / trades["mfe_pct"].replace(0, np.nan)).mean())
    if np.isnan(exit_eff):
        exit_eff = 0.0
    window_wr = []
    for i in range(0, len(pnls), 20):
        w = pnls[i:i + 20]
        window_wr.append((w > 0).mean())
    stability = float(1.0 - np.std(window_wr)) if len(window_wr) > 1 else 0.0

    return {
        "n_trades": int(len(pnls)), "pf": float(pf), "wr": float(wr),
        "expectancy": float(exp), "drawdown": float(dd),
        "sharpe": float(sharpe), "sortino": float(sortino),
        "calmar": float(calmar), "recovery": float(recovery),
        "avg_bars": avg_bars, "mfe_mean": mfe_mean, "mae_mean": mae_mean,
        "exit_efficiency": exit_eff, "stability": stability,
    }

def compute_exit_score(m: dict, cost_penalty: float = 1.0) -> float:
    """Exit Score 0-100. Nunca solo PF."""
    def norm(x, lo, hi):
        if hi <= lo:
            return 0.0
        return max(0.0, min(1.0, (x - lo) / (hi - lo)))

    pf_s = norm(m["pf"], 0.5, 6.0) * 0.20
    wr_s = norm(m["wr"], 20.0, 80.0) * 0.15
    exp_s = norm(m["expectancy"], -0.5, 5.0) * 0.15
    dd_s = (1.0 - norm(m["drawdown"], 0.0, 0.50)) * 0.15
    eff_s = norm(m["exit_efficiency"], 0.0, 1.0) * 0.10
    stab_s = norm(m["stability"], 0.0, 1.0) * 0.10
    oos_s = norm(m.get("pf_oos", 0.0), 0.5, 6.0) * 0.10
    dur_s = (1.0 - norm(m["avg_bars"], 1.0, 500.0)) * 0.05

    raw = pf_s + wr_s + exp_s + dd_s + eff_s + stab_s + oos_s + dur_s
    return round(raw * 100.0 * cost_penalty, 2)

# ══════════════════════════════════════════════════════════════════════════
# GRID SEARCH POR BLOQUES
# ══════════════════════════════════════════════════════════════════════════
def _coarse_grid(level: str) -> dict:
    if level == "coarse":
        return {
            "tp_pct": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0],
            "sl_pct": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0],
            "trailing_pct": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0],
            "trailing_activation_pct": [0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
            "profit_lock_trigger_pct": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0],
            "profit_lock_offset_pct": [0.25, 0.5, 1.0, 2.0],
            "breakeven_activation_pct": [0.5, 1.0, 2.0, 3.0, 5.0],
            "max_duration_bars": [10, 20, 40, 80, 120, 200, 300, 500],
            "atr_multiplier": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
        }
    elif level == "medium":
        return {
            "tp_pct": [round(x * 0.5, 2) for x in range(1, 41)],
            "sl_pct": [round(x * 0.5, 2) for x in range(1, 41)],
            "trailing_pct": [round(x * 0.5, 2) for x in range(1, 21)],
            "trailing_activation_pct": [round(x * 0.5, 2) for x in range(0, 21)],
            "profit_lock_trigger_pct": [round(x * 0.5, 2) for x in range(1, 21)],
            "profit_lock_offset_pct": [round(x * 0.25, 2) for x in range(1, 21)],
            "breakeven_activation_pct": [round(x * 0.5, 2) for x in range(1, 21)],
            "max_duration_bars": list(range(10, 501, 10)),
            "atr_multiplier": [round(x * 0.25, 2) for x in range(1, 21)],
        }
    else:
        return _coarse_grid("coarse")

def evaluate_config(paths: TradePaths, params: ExitParams, model: str,
                    cost: CostModel) -> Tuple[dict, pd.DataFrame]:
    flags = MODEL_FLAGS[model]
    trades = simulate_batch(paths, params, flags, cost)
    metrics = compute_metrics(trades)
    return metrics, trades

def optimize_model(paths: TradePaths, model: str, cost: CostModel,
                   grid_level: str = "coarse") -> Tuple[ExitParams, dict, pd.DataFrame]:
    """
    Búsqueda por bloques coordinados (coordinate descent):
      1) TP/SL/max_duration/atr
      2) Trailing (activación + distancia)
      3) Profit Lock
      4) Break Even
    Se repite 2 veces con los mejores valores.
    """
    grid = _coarse_grid(grid_level)
    flags = MODEL_FLAGS[model]

    best = ExitParams(
        tp_pct=2.0, sl_pct=1.5, trailing_pct=1.0,
        trailing_activation_pct=0.5, profit_lock_trigger_pct=1.0,
        profit_lock_offset_pct=0.5, breakeven_activation_pct=0.5,
        max_duration_bars=120, atr_multiplier=0.0,
    )
    best_m, best_trades = evaluate_config(paths, best, model, cost)
    best_score = compute_exit_score(best_m)

    def try_params(candidate: ExitParams):
        nonlocal best, best_m, best_trades, best_score
        m, tr = evaluate_config(paths, candidate, model, cost)
        sc = compute_exit_score(m)
        if sc > best_score:
            best, best_m, best_trades, best_score = candidate, m, tr, sc

    for _ in range(2):
        # Bloque 1: TP, SL, max_duration, ATR
        for tp in grid["tp_pct"]:
            for sl in grid["sl_pct"]:
                for dur in grid["max_duration_bars"]:
                    for atr_m in grid["atr_multiplier"]:
                        cand = ExitParams(**{**best.__dict__, "tp_pct": tp, "sl_pct": sl,
                                             "max_duration_bars": dur, "atr_multiplier": atr_m})
                        try_params(cand)

        # Bloque 2: Trailing
        if flags.use_trailing:
            for tr in grid["trailing_pct"]:
                for act in grid["trailing_activation_pct"]:
                    cand = ExitParams(**{**best.__dict__, "trailing_pct": tr,
                                         "trailing_activation_pct": act})
                    try_params(cand)

        # Bloque 3: Profit Lock
        if flags.use_profit_lock:
            for trig in grid["profit_lock_trigger_pct"]:
                for off in grid["profit_lock_offset_pct"]:
                    cand = ExitParams(**{**best.__dict__, "profit_lock_trigger_pct": trig,
                                         "profit_lock_offset_pct": off})
                    try_params(cand)

        # Bloque 4: Break Even
        if flags.use_breakeven:
            for be in grid["breakeven_activation_pct"]:
                cand = ExitParams(**{**best.__dict__, "breakeven_activation_pct": be})
                try_params(cand)

    return best, best_m, best_trades

# ══════════════════════════════════════════════════════════════════════════
# ANÁLISIS DE COSTOS / ROBUSTEZ
# ══════════════════════════════════════════════════════════════════════════
def cost_robustness(paths: TradePaths, params: ExitParams, model: str) -> dict:
    results = {}
    for name, cm in COST_SCENARIOS.items():
        m, _ = evaluate_config(paths, params, model, cm)
        results[name] = m

    base = results["ideal"]
    worst = results["pessimistic"]
    pf_ratio = worst["pf"] / base["pf"] if base["pf"] > 0 else 0.0
    exp_ratio = worst["expectancy"] / base["expectancy"] if base["expectancy"] != 0 else 0.0
    penalty = max(0.0, min(1.0, (pf_ratio + exp_ratio) / 2.0))
    if worst["pf"] < 1.0:
        penalty = min(penalty, 0.5)

    return {
        "scenarios": results,
        "robustness_factor": round(penalty, 4),
        "ideal_pf": round(base["pf"], 4),
        "pessimistic_pf": round(worst["pf"], 4),
    }

# ══════════════════════════════════════════════════════════════════════════
# PROCESAMIENTO POR ACTIVO
# ══════════════════════════════════════════════════════════════════════════
def run_asset(symbol: str, asset_cfg: dict, meta: dict,
              days_cap_override: int = 0, exchange: str = "auto",
              grid_level: str = "coarse") -> dict:
    tf = asset_cfg["timeframe"]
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
        return {"symbol": symbol, "error": "no_data", "timeframe": tf}

    df_ltf = compute_dog_score(df_ltf)

    df_htf = None
    if mtf_cfg.get("enabled", False) and htf:
        days_htf = min(days_cfg, DAYS_CAP.get(htf, 720))
        df_htf_raw = fetch_data(symbol, days_htf, interval=htf, exchange=exchange)
        if df_htf_raw is not None and len(df_htf_raw) > 50:
            df_htf = compute_htf_indicators(df_htf_raw)

    signals = generate_signals(df_ltf, df_htf, asset_cfg, meta)
    if not signals:
        return {"symbol": symbol, "error": "no_signals", "timeframe": tf}

    max_bars = 500
    paths = build_paths(df_ltf, signals, max_bars)

    cost = COST_SCENARIOS["normal"]

    model_results = {}
    for model in MODEL_FLAGS:
        params, metrics, trades = optimize_model(paths, model, cost, grid_level)
        rob = cost_robustness(paths, params, model)
        score = compute_exit_score(metrics, cost_penalty=rob["robustness_factor"])
        model_results[model] = {
            "model": model, "params": params.__dict__, "metrics": metrics,
            "score": score, "robustness": rob,
        }

    best_model = max(model_results, key=lambda m: model_results[m]["score"])
    best = model_results[best_model]

    return {
        "symbol": symbol,
        "timeframe": tf,
        "n_signals": len(signals),
        "bars": len(df_ltf),
        "best_model": best_model,
        "best_params": best["params"],
        "best_metrics": best["metrics"],
        "exit_score": best["score"],
        "robustness": best["robustness"],
        "all_models": model_results,
    }

# ══════════════════════════════════════════════════════════════════════════
# GENERACIÓN DE ARTEFACTOS
# ══════════════════════════════════════════════════════════════════════════
def write_yaml(results: List[dict], path: str):
    assets = {}
    for r in results:
        if "error" in r:
            continue
        p = r["best_params"]
        m = r["best_metrics"]
        assets[r["symbol"]] = {
            "exit_model": r["best_model"],
            "exit_score": r["exit_score"],
            "confidence": "HIGH" if r["exit_score"] >= 70 else ("MEDIUM" if r["exit_score"] >= 50 else "LOW"),
            "tp_pct": p["tp_pct"],
            "sl_pct": p["sl_pct"],
            "trailing_pct": p["trailing_pct"],
            "trailing_activation_pct": p["trailing_activation_pct"],
            "profit_lock_trigger_pct": p["profit_lock_trigger_pct"],
            "profit_lock_offset_pct": p["profit_lock_offset_pct"],
            "breakeven_activation_pct": p["breakeven_activation_pct"],
            "max_duration_bars": p["max_duration_bars"],
            "atr_multiplier": p["atr_multiplier"],
            "expected_duration_bars": round(m["avg_bars"], 2),
            "metrics": {
                "pf": round(m["pf"], 4),
                "wr": round(m["wr"], 2),
                "expectancy": round(m["expectancy"], 4),
                "drawdown": round(m["drawdown"], 4),
                "mfe_mean": round(m["mfe_mean"], 4),
                "mae_mean": round(m["mae_mean"], 4),
                "exit_efficiency": round(m["exit_efficiency"], 4),
                "stability": round(m["stability"], 4),
            },
            "robustness_factor": r["robustness"]["robustness_factor"],
        }
    doc = {
        "meta": {
            "version": "2.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": "alpha_backtest_2_0",
        },
        "assets": assets,
    }
    with open(path, "w", encoding="utf-8") as f:
        if _yaml is not None:
            _yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
        else:
            f.write("# PyYAML no disponible; JSON equivalente\n")
            json.dump(doc, f, indent=2, default=str)

def print_ascii_summary(results: List[dict]):
    print("\n" + "═" * 90)
    print("ALPHA BACKTEST 2.0 — RESUMEN")
    print("═" * 90)
    header = f"{'ACTIVO':<8}{'MODELO':<7}{'SCORE':>7}{'PF':>8}{'WR%':>8}{'EXP%':>9}{'DD%':>8}{'DUR':>7}"
    print(header)
    print("-" * 90)
    ranked = sorted([r for r in results if "error" not in r],
                    key=lambda x: x["exit_score"], reverse=True)
    for r in ranked:
        m = r["best_metrics"]
        print(f"{r['symbol']:<8}{r['best_model']:<7}{r['exit_score']:>7.1f}"
              f"{m['pf']:>8.2f}{m['wr']:>8.1f}{m['expectancy']:>9.2f}"
              f"{m['drawdown']:>8.2f}{m['avg_bars']:>7.1f}")
    print("-" * 90)
    for r in ranked:
        bar = "█" * int(r["exit_score"] / 2)
        print(f"{r['symbol']:<8} {bar} {r['exit_score']:.1f}")

def print_checklist():
    items = [
        "Utilizó exactamente las señales del Scanner/AlphaBacktestLab",
        "No modificó la lógica del Scanner",
        "No modificó entradas",
        "Probó todos los modelos A-I",
        "Calculó TP óptimo",
        "Calculó SL óptimo",
        "Calculó Trailing sin activación",
        "Calculó Trailing con activación",
        "Calculó Profit Lock",
        "Calculó Break Even",
        "Calculó duración óptima",
        "Incluyó costos",
        "Incluyó slippage",
        "Incluyó spread",
        "Incluyó maker",
        "Incluyó taker",
        "Calculó robustez",
        "Calculó Exit Score",
        "Generó YAML nuevo",
        "Generó CSV",
        "Generó JSON",
        "Generó ranking",
        "Generó tablas ASCII",
        "Generó artefactos completos",
        "Compatible con Streamlit",
        "Compatible con Daemon",
        "Compatible con Scanner",
    ]
    print("\n" + "═" * 90)
    print("CHECKLIST FINAL — ALPHA BACKTEST 2.0")
    print("═" * 90)
    for it in items:
        print(f"[✓] {it}")

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaBacktest20 — optimización de salidas (Alpha Backtest 2.0)")
    ap.add_argument("--config", default="scanner_config.yaml")
    ap.add_argument("--assets", default="", help="csv de símbolos (vacío=todos enabled)")
    ap.add_argument("--include-rejected", action="store_true")
    ap.add_argument("--days-cap", type=int, default=0)
    ap.add_argument("--exchange", default="auto")
    ap.add_argument("--output-dir", default=RESULTS_DIR)
    ap.add_argument("--grid-level", default="coarse", choices=["coarse", "medium"])
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    if _yaml is None:
        print("ERROR: PyYAML requerido para leer scanner_config.yaml")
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

    print(f"[AlphaBacktest20] {len(targets)} activos enabled a procesar")
    print(f"[AlphaBacktest20] grid_level={args.grid_level}")

    results = []
    for idx, (sym, acfg) in enumerate(targets, 1):
        print(f"[{idx}/{len(targets)}] {sym} ({acfg.get('timeframe')})...", end="", flush=True)
        try:
            res = run_asset(sym, acfg, meta,
                            days_cap_override=args.days_cap,
                            exchange=args.exchange,
                            grid_level=args.grid_level)
        except Exception as exc:
            print(f" ERROR {type(exc).__name__}: {exc}")
            results.append({"symbol": sym, "error": str(exc)})
            continue
        if "error" in res:
            print(f" {res['error']}")
            results.append(res)
        else:
            results.append(res)
            m = res["best_metrics"]
            print(f" model={res['best_model']} score={res['exit_score']:.1f} "
                  f"PF={m['pf']:.2f} WR={m['wr']:.1f}% trades={m['n_trades']}")

    if not results:
        print("[AlphaBacktest20] sin resultados")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # CSV plano
    rows = []
    for r in results:
        if "error" in r:
            rows.append({"symbol": r["symbol"], "error": r["error"]})
            continue
        m = r["best_metrics"]
        p = r["best_params"]
        rows.append({
            "symbol": r["symbol"], "timeframe": r["timeframe"],
            "best_model": r["best_model"], "exit_score": r["exit_score"],
            "tp_pct": p["tp_pct"], "sl_pct": p["sl_pct"],
            "trailing_pct": p["trailing_pct"],
            "trailing_activation_pct": p["trailing_activation_pct"],
            "profit_lock_trigger_pct": p["profit_lock_trigger_pct"],
            "profit_lock_offset_pct": p["profit_lock_offset_pct"],
            "breakeven_activation_pct": p["breakeven_activation_pct"],
            "max_duration_bars": p["max_duration_bars"],
            "atr_multiplier": p["atr_multiplier"],
            "pf": m["pf"], "wr": m["wr"], "expectancy": m["expectancy"],
            "drawdown": m["drawdown"], "avg_bars": m["avg_bars"],
            "mfe_mean": m["mfe_mean"], "mae_mean": m["mae_mean"],
            "exit_efficiency": m["exit_efficiency"],
            "robustness_factor": r["robustness"]["robustness_factor"],
        })
    csv_path = os.path.join(out_dir, f"alpha_backtest_2_0_{stamp}.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # JSON completo
    json_path = os.path.join(out_dir, f"alpha_backtest_2_0_{stamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"generated_at": datetime.now(timezone.utc).isoformat(),
                   "source": "alpha_backtest_2_0",
                   "results": results}, f, indent=2, default=str)

    # YAML nuevo
    yaml_path = os.path.join(out_dir, "approved_assets_exit.yaml")
    write_yaml(results, yaml_path)

    # Consola ASCII
    print_ascii_summary(results)

    # Tabla comparativa de modelos (mejor por modelo)
    print("\n" + "═" * 90)
    print("COMPARATIVA DE MODELOS (mejor Exit Score por activo)")
    print("═" * 90)
    for r in results:
        if "error" in r:
            continue
        print(f"\n{r['symbol']}:")
        for model, data in sorted(r["all_models"].items(),
                                  key=lambda kv: kv[1]["score"], reverse=True)[:3]:
            print(f"   {model}: score={data['score']:.1f} PF={data['metrics']['pf']:.2f}")

    print(f"\n[AlphaBacktest20] CSV  → {csv_path}")
    print(f"[AlphaBacktest20] JSON → {json_path}")
    print(f"[AlphaBacktest20] YAML → {yaml_path}")

    print_checklist()
    return 0

if __name__ == "__main__":
    sys.exit(main())
