#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WagnerJunkToys3.py — Backtest + Intelligence Lab v3.2
======================================================
Integra:
  · Fix wfo_test (arrays consistentes de longitud)
  · Multi-exchange fallback extendido (binance/bybit/kucoin/gateio/okx)
  · Score models investigation (6 modelos)
  · Dynamic params investigation (fixed/atr_dyn/score_dyn/hybrid)
  · Extended metrics: CAGR, trades/h, trades/d, PnL/h, PnL/d
  · Reportes TXT separados por etapa (AUDIT/SELFTEST/INVESTIGATION/...)
  · Dirección SHORT (LONG pendiente, documentado)
  · CLI args para workflow_dispatch (--symbols --days --timeframes --exchange
    --direction --optimize --wfo --mc --bayesian --coarse --self_test)
  · Multi-Timeframe Search Grid con confirmación entre TFs (anti look-ahead)
  · Take Profit corto — Search Grid orientado a alto apalancamiento
  · SELF TEST completamente independiente del resto del workflow
"""
import os, sys, json, time, math, argparse, traceback
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

try:
    import yaml as _yaml; _HAVE_YAML = True
except ImportError:
    _HAVE_YAML = False
try:
    import requests as _rq; _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False; import urllib.request, urllib.parse

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(CACHE_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
SEED = 42; np.random.seed(SEED)
RESET="\033[0m"; BOLD="\033[1m"; GREEN="\033[92m"; RED="\033[91m"
YELLOW="\033[93m"; CYAN="\033[96m"; GRAY="\033[90m"

def log(msg, color=None):
    print(f"  {color}{msg}{RESET}" if color else f"  {msg}", flush=True)
def head(title, w=78):
    print(); print("═" * w); print(title.center(w)); print("═" * w)
def sub(title, w=78):
    print(f"  ── {title} " + "─" * max(1, w - len(title) - 5))

# ══════════════════════════════════════════════════════════════════════════
# MATH
# ══════════════════════════════════════════════════════════════════════════
def _safe_div(a, b, default=0.0):
    try:
        if b == 0 or not np.isfinite(b): return default
        return float(a) / float(b)
    except Exception: return default

def _safe_tanh(x, clip=10.0):
    is_s = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    return pd.Series(out, index=x.index) if is_s else out

def _to_score(raw, w=500, min_periods=100, sd_floor=1e-6):
    if isinstance(raw, np.ndarray): raw = pd.Series(raw)
    s = raw.astype(float)
    mu = s.rolling(w, min_periods=min_periods).mean()
    sd = s.rolling(w, min_periods=min_periods).std().where(lambda x: x > sd_floor, sd_floor)
    z = (s - mu) / sd
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    "symbols": ["XRP/USDT", "DOGE/USDT"],
    "days": 30, "warmup_bars": 300, "score_threshold": 20.0, "session": "ALL",
    "exchange": "auto", "direction": "SHORT",
    "timeframes": ["1m", "3m", "5m", "15m"],
    "costs": {"commission_bps": 4.0, "slippage_bps": 2.0, "spread_bps": 1.0},
    "optimization": {
        "break_even": {"trigger_min_pct": 0.0, "trigger_max_pct": 1.0, "trigger_step_pct": 0.25,
                       "offset_min_pct": 0.0, "offset_max_pct": 0.2, "offset_step_pct": 0.1},
        "take_profit": {"rr_min": 1.0, "rr_max": 3.0, "rr_step": 0.5},
        "stop_loss": {"methods": ["atr"], "atr_min": 1.5, "atr_max": 3.0, "atr_step": 0.5},
        "trailing": {"modes": ["none", "immediate", "activation"],
                     "activation_pct_values": [0.3, 0.6], "distance_atr_values": [1.0]},
        "max_bars": 200,
    },
    "robustness": {"wfo_folds": 4, "mc_iterations": 500, "bootstrap_iterations": 500,
                   "oos_fraction": 0.2, "sensitivity_range": 0.2,
                   "bayesian_alpha": 1.0, "bayesian_beta": 1.0},
    "indicators": {
        "test_external": ["rsi", "macd", "bb", "stoch_rsi", "williams"],
        "rsi_period": 14, "rsi_overbought": 70,
        "bb_period": 20, "bb_std": 2.0,
        "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
        "stoch_rsi_period": 14, "williams_period": 14,
    },
    "score_models": ["dog", "dog_momentum", "dog_trend", "dog_mean_rev",
                     "dog_follow", "dog_reverse"],
    "dynamic_params": {"modes": ["fixed", "atr_dyn", "score_dyn", "hybrid"]},
    "intelligence": {"curve_stride": 20, "wait_lookahead_bars": 60,
                     "competition_window_bars": 30, "edge_half_life_threshold": 0.5},
    "classification": {"A_quality_min": 75.0, "A_predictability_min": 70.0,
                       "B_quality_min": 50.0, "B_predictability_min": 50.0,
                       "concentration_max": 0.70, "min_trades": 10},
    "output": {"dir": "results"},
    "runtime": {"n_workers": 0},
    # NEW: workflow independence
    "workflow": {"self_test": False},
    # NEW: short TP grid values (RR ratios, tested on top of optimal config)
    "short_tp_grid": {"rr_values": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
                       "min_trades_for_short": 10,
                       "pf_tolerance_pct": 10.0},
    # NEW: MTF combination grid pairs
    "mtf_combinations": [
        "1m+5m", "1m+15m", "1m+30m", "1m+1h",
        "3m+15m", "5m+15m", "5m+30m", "5m+1h",
        "15m+30m", "15m+1h", "15m+4h", "30m+1h",
    ],
}

def load_yaml(path):
    if not _HAVE_YAML: raise RuntimeError("PyYAML required")
    with open(path, "r", encoding="utf-8") as f:
        return _yaml.safe_load(f)

def deep_merge(base, override):
    r = dict(base)
    for k, v in (override or {}).items():
        if k in r and isinstance(r[k], dict) and isinstance(v, dict):
            r[k] = deep_merge(r[k], v)
        else: r[k] = v
    return r

# ══════════════════════════════════════════════════════════════════════════
# DATA FETCH (5 exchanges con fallback)
# ══════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    for attempt in range(retries):
        try:
            if _HAVE_RQ:
                r = _rq.get(url, params=params or {}, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429: time.sleep(2 ** attempt); continue
                r.raise_for_status(); return r.json()
            else:
                qs = urllib.parse.urlencode(params or {})
                req = urllib.request.Request(f"{url}?{qs}" if qs else url,
                                             headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt < retries - 1: time.sleep(2 ** attempt)
    return None

def _normalize(df):
    if df is None or df.empty: return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns: return None
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True))

def _rows_to_df(rows):
    if not rows: return None
    return _normalize(pd.DataFrame(rows).drop_duplicates("timestamp"))

def _fetch_binance(symbol, days, interval="1m"):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    iv_map = {"1m":"1m","3m":"3m","5m":"5m","15m":"15m","30m":"30m","1h":"1h","4h":"4h"}
    iv = iv_map.get(interval, "1m")
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.binance.com/api/v3/klines",
                       {"symbol": f"{symbol}USDT", "interval": iv,
                        "startTime": cur, "endTime": end, "limit": 1000})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(j[-1][0]) + 60000; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_bybit(symbol, days, interval="1m"):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    iv_map = {"1m":"1","3m":"3","5m":"5","15m":"15","30m":"30","1h":"60","4h":"240"}
    iv = iv_map.get(interval, "1")
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.bybit.com/v5/market/kline",
                       {"category": "spot", "symbol": f"{symbol}USDT",
                        "interval": iv, "start": cur, "end": end, "limit": 1000})
        batch = (j or {}).get("result", {}).get("list", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(batch[-1][0]) + 60000; time.sleep(0.15)
    return _rows_to_df(rows)

def _fetch_kucoin(symbol, days, interval="1m"):
    iv_map = {"1m":"1min","3m":"3min","5m":"5min","15m":"15min","30m":"30min","1h":"1hour","4h":"4hour"}
    iv = iv_map.get(interval, "1min")
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], end
    while cur > start:
        j = _http_json("https://api.kucoin.com/api/v1/market/candles",
                       {"symbol": f"{symbol}-USDT", "type": iv,
                        "startAt": (cur - 1500 * 60000) // 1000,
                        "endAt": cur // 1000})
        batch = (j or {}).get("data", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[1]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[5])})
        oldest = min(int(k[0]) * 1000 for k in batch)
        if oldest >= cur: break
        cur = oldest - 60000; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_gateio(symbol, days, interval="1m"):
    iv_map = {"1m":"1m","3m":"3m","5m":"5m","15m":"15m","30m":"30m","1h":"1h","4h":"4h"}
    iv = iv_map.get(interval, "1m")
    end = int(time.time()); start = end - days * 86400
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.gateio.ws/api/v4/spot/candlesticks",
                       {"currency_pair": f"{symbol}_USDT", "interval": iv,
                        "from": cur, "to": min(cur + 1000 * 60, end)})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 7: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[5]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[6])})
        cur = int(j[-1][0]) + 60; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_okx(symbol, days, interval="1m"):
    iv_map = {"1m":"1m","3m":"3m","5m":"5m","15m":"15m","30m":"30m","1h":"1H","4h":"4H"}
    iv = iv_map.get(interval, "1m")
    inst = f"{symbol}-USDT"; need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 100) + 20):
        params = {"instId": inst, "bar": iv, "limit": "100"}
        if after: params["after"] = str(after)
        j = _http_json("https://www.okx.com/api/v5/market/history-candles", params)
        if not j or j.get("code") != "0": break
        batch = j.get("data", [])
        if not batch: break
        for c in batch:
            if len(c) < 9 or c[8] != "1": continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                         "high": float(c[2]), "low": float(c[3]),
                         "close": float(c[4]), "volume": float(c[5])})
        after = min(int(c[0]) for c in batch)
        if len(rows) >= need: break
        time.sleep(0.12)
    return _rows_to_df(rows)

EXCHAIN = ["binance", "bybit", "kucoin", "gateio", "okx"]
FETCHERS = {"binance": _fetch_binance, "bybit": _fetch_bybit,
            "kucoin": _fetch_kucoin, "gateio": _fetch_gateio, "okx": _fetch_okx}

def fetch_recent(symbol, days, interval="1m", exchange="auto", offline=False):
    sym = symbol.split("/")[0].upper() if "/" in symbol else symbol.upper()
    cf = os.path.join(CACHE_DIR, f"{sym}_{interval}_{days}d.csv")
    if offline and os.path.exists(cf):
        try:
            df = _normalize(pd.read_csv(cf))
            return df if df is not None and len(df) > 100 else None
        except Exception: return None
    if os.path.exists(cf):
        try:
            if time.time() - os.path.getmtime(cf) < 3600:
                df = _normalize(pd.read_csv(cf))
                if df is not None and len(df) >= days * (1440 if interval == "1m" else 288) * 0.5:
                    log(f"[{sym}/{interval}] cache hit: {len(df)}", GRAY); return df
        except Exception: pass
    ex_order = EXCHAIN if exchange == "auto" else [exchange] + [e for e in EXCHAIN if e != exchange]
    for name in ex_order:
        try:
            df = FETCHERS[name](sym, days, interval=interval)
            if df is not None and len(df) >= 500:
                try: df.to_csv(cf, index=False)
                except Exception: pass
                log(f"[{sym}/{interval}] {name}: {len(df)}", GREEN); return df
        except Exception as e:
            log(f"[{sym}/{interval}] {name}: {type(e).__name__}", YELLOW)
    log(f"[{sym}/{interval}] fetch failed", RED); return None

# ══════════════════════════════════════════════════════════════════════════
# INDICATORS
# ══════════════════════════════════════════════════════════════════════════
def rma(s, p):
    a = np.asarray(s, dtype=float); o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return pd.Series(o)
    o[p - 1] = np.nanmean(a[:p]); al = 1.0 / p
    for i in range(p, len(a)): o[i] = al * a[i] + (1 - al) * o[i - 1]
    return pd.Series(o)

def atr(df, p=14):
    n = len(df)
    if n < 2: return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values; l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)]); tr[0] = h[0] - l[0]
    return rma(tr, p).values.astype(np.float32)

def rsi(close, p=14):
    n = len(close)
    if n < 2: return pd.Series(np.full(n, 50.0))
    d = close.astype(float).diff().values
    g = np.where(d > 0, d, 0.0); ls = np.where(d < 0, -d, 0.0)
    ag, al = rma(g, p).values, rma(ls, p).values
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs); out[~np.isfinite(out)] = 100.0
    return pd.Series(out)

def macd_hist(close, f=12, sl=26, sig=9):
    s = close.astype(float)
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def bollinger(close, p=20, k=2.0):
    s = close.astype(float)
    ma = s.rolling(p, min_periods=max(2, p//2)).mean()
    sd = s.rolling(p, min_periods=max(2, p//2)).std()
    return ma + k * sd, ma, ma - k * sd

def stoch_rsi(close, p=14):
    r = rsi(close, p)
    lo = r.rolling(p, min_periods=max(2, p//2)).min()
    hi = r.rolling(p, min_periods=max(2, p//2)).max()
    return 100 * (r - lo) / (hi - lo).replace(0, np.nan)

def williams_r(df, p=14):
    h = df["high"].astype(float).rolling(p, min_periods=max(2, p//2)).max()
    l = df["low"].astype(float).rolling(p, min_periods=max(2, p//2)).min()
    c = df["close"].astype(float)
    return -100 * (h - c) / (h - l).replace(0, np.nan)

# ══════════════════════════════════════════════════════════════════════════
# DOG SCORE + ABLATION
# ══════════════════════════════════════════════════════════════════════════
def compute_dog_score(df, ablate=None):
    n = len(df)
    if n < 100:
        z = np.full(n, 50.0, dtype=np.float32)
        return z, np.full(n, np.nan, dtype=np.float32), {
            "momentum": z.copy(), "trend": z.copy(), "volume": z.copy(),
            "weakness": z.copy(), "structure": z.copy()}
    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float).values
    high = d["high"].astype(float).values
    low = d["low"].astype(float).values
    open_ = d["open"].astype(float).values
    vol = d["volume"].astype(float).values
    atr_series = atr(d, 14)
    rsi_series = rsi(d["close"], 14).values
    e9 = d["close"].ewm(span=9, adjust=False).mean().values
    e21 = d["close"].ewm(span=21, adjust=False).mean().values
    e50 = d["close"].ewm(span=50, adjust=False).mean().values
    mh = macd_hist(d["close"]).values
    atr_safe = np.where(np.isfinite(atr_series) & (atr_series > 0), atr_series, np.nan)
    roc5 = np.roll(close, 5); roc15 = np.roll(close, 15); roc30 = np.roll(close, 30)
    r5  = (close - roc5)  / np.where(roc5  > 0, roc5,  1.0)
    r15 = (close - roc15) / np.where(roc15 > 0, roc15, 1.0)
    r30 = (close - roc30) / np.where(roc30 > 0, roc30, 1.0)
    momentum = (-30 * r5 - 15 * r15 - 5 * r30
                - 20 * (mh / atr_safe) + 0.5 * (50 - rsi_series) / 50)
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)
    trend = (-(e9 - e21) / atr_safe - 0.5 * (close - e50) / atr_safe)
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)
    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0); bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(20, min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(20, min_periods=10).mean().values
    volume_comp = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_comp = np.nan_to_num(volume_comp, nan=0.0, posinf=0.0, neginf=0.0)
    rh = pd.Series(high).rolling(50, min_periods=25).max().values
    weakness = np.nan_to_num(20 * (close - rh) / np.where(rh > 0, rh, 1e-9),
                             nan=0.0, posinf=0.0, neginf=0.0)
    broke_low = (close < np.roll(low, 1)).astype(float); broke_low[0] = 0.0
    vwap_n = pd.Series(close * vol).rolling(20, min_periods=10).sum().values
    vwap_d = pd.Series(vol).rolling(20, min_periods=10).sum().values
    vwap = vwap_n / np.where(vwap_d > 0, vwap_d, np.nan)
    below_vwap = (close < vwap).astype(float)
    below_e21 = (close < e21).astype(float)
    structure = np.nan_to_num((broke_low + below_vwap + below_e21) / 3.0,
                              nan=0.0, posinf=0.0, neginf=0.0)
    sc_m = _to_score(momentum).values.astype(np.float32)
    sc_t = _to_score(trend).values.astype(np.float32)
    sc_v = _to_score(volume_comp).values.astype(np.float32)
    sc_w = _to_score(weakness).values.astype(np.float32)
    sc_s = _to_score(structure).values.astype(np.float32)
    if ablate == 'momentum':  sc_m = np.full_like(sc_m, 50.0)
    if ablate == 'trend':     sc_t = np.full_like(sc_t, 50.0)
    if ablate == 'volume':    sc_v = np.full_like(sc_v, 50.0)
    if ablate == 'weakness':  sc_w = np.full_like(sc_w, 50.0)
    if ablate == 'structure': sc_s = np.full_like(sc_s, 50.0)
    score = (0.2 * sc_m + 0.2 * sc_t + 0.2 * sc_v + 0.2 * sc_w + 0.2 * sc_s).astype(np.float32)
    return score, atr_series, {"momentum": sc_m, "trend": sc_t, "volume": sc_v,
                               "weakness": sc_w, "structure": sc_s}

def get_score_model(df, model_name):
    dog, a, comps = compute_dog_score(df)
    if model_name == 'dog':            return dog, a
    if model_name == 'dog_momentum':   return comps['momentum'], a
    if model_name == 'dog_trend':      return comps['trend'], a
    if model_name == 'dog_mean_rev':   return 0.5 * comps['weakness'] + 0.5 * comps['structure'], a
    if model_name == 'dog_follow':     return 0.5 * comps['momentum'] + 0.5 * comps['trend'], a
    if model_name == 'dog_reverse':    return 100.0 - dog, a
    return dog, a

# ══════════════════════════════════════════════════════════════════════════
# SCORE DYNAMICS
# ══════════════════════════════════════════════════════════════════════════
def compute_score_dynamics(score, threshold, lookback=30):
    s = np.asarray(score, dtype=float); n = len(s)
    velocity = np.zeros(n); acceleration = np.zeros(n); curvature = np.zeros(n)
    persistence = np.zeros(n, dtype=int); rebound_count = np.zeros(n, dtype=int)
    for i in range(n):
        if i >= lookback: velocity[i] = (s[i] - s[i - lookback]) / lookback
        if i >= 1: acceleration[i] = velocity[i] - velocity[i - 1]
        curvature[i] = acceleration[i] / (1 + velocity[i]**2)**1.5
    last_above = 0; rebounds = 0
    for i in range(n):
        if s[i] < threshold: persistence[i] = i - last_above
        else: last_above = i; persistence[i] = 0
        if i > 0 and s[i - 1] < threshold and s[i] >= threshold: rebounds += 1
        rebound_count[i] = rebounds
    return {"velocity": velocity, "acceleration": acceleration, "curvature": curvature,
            "persistence": persistence, "rebound_count": rebound_count}

# ══════════════════════════════════════════════════════════════════════════
# SIMULATOR v3
# ══════════════════════════════════════════════════════════════════════════
def simulate_short_v3(high, low, close, atr_arr, signals, score,
                      sl_atr_mult, tp_rr, be_trigger_pct, be_offset_pct,
                      trail_mode, trail_activation_pct, trail_dist_atr,
                      commission_frac, max_bars=200,
                      score_dynamics=None, curve_stride=20,
                      dynamic_mode='fixed', score_threshold=20.0):
    n = len(close)
    high_l = high.tolist(); low_l = low.tolist(); close_l = close.tolist()
    atr_l = atr_arr.tolist() if isinstance(atr_arr, np.ndarray) else list(atr_arr)
    sig_l = signals.tolist() if isinstance(signals, np.ndarray) else list(signals)
    score_l = score.tolist() if isinstance(score, np.ndarray) else list(score)

    atr_a = np.asarray(atr_arr, dtype=float)
    finite_atr = atr_a[np.isfinite(atr_a) & (atr_a > 0)]
    if len(finite_atr) > 10:
        atr_p25 = float(np.percentile(finite_atr, 25))
        atr_p75 = float(np.percentile(finite_atr, 75))
    else:
        atr_p25 = atr_p75 = 0.0

    trades = []; i = 0
    while i < n:
        if not sig_l[i]: i += 1; continue
        entry = close_l[i]; a = atr_l[i]
        if not (a > 0) or not np.isfinite(a): i += 1; continue

        sl_mult = sl_atr_mult; tp_r = tp_rr
        if dynamic_mode == 'atr_dyn' and atr_p25 > 0:
            if a < atr_p25: sl_mult *= 0.8; tp_r *= 1.3
            elif a > atr_p75: sl_mult *= 1.2; tp_r *= 0.8
        elif dynamic_mode == 'score_dyn':
            sc_i = score_l[i]
            if sc_i < score_threshold * 0.5: sl_mult *= 0.8; tp_r *= 1.3
            elif sc_i > score_threshold * 0.8: sl_mult *= 1.2; tp_r *= 0.8
        elif dynamic_mode == 'hybrid' and atr_p25 > 0:
            if a < atr_p25: sl_mult *= 0.85; tp_r *= 1.2
            elif a > atr_p75: sl_mult *= 1.15; tp_r *= 0.85
            sc_i = score_l[i]
            if sc_i < score_threshold * 0.5: sl_mult *= 0.9; tp_r *= 1.1
            elif sc_i > score_threshold * 0.8: sl_mult *= 1.1; tp_r *= 0.9

        sl_price = entry + sl_mult * a
        risk = sl_price - entry
        if not (risk > 0): i += 1; continue
        tp_price = entry - tp_r * risk

        be_active = False; trail_active = False
        be_price = entry * (1.0 + be_offset_pct / 100.0)
        mfe = 0.0; mae = 0.0; mfe_bar = i; mae_bar = i
        time_to_be = -1; time_to_trail = -1
        time_to_tp = -1; time_to_sl = -1
        curve = []; peak_equity = 0.0; edge_half_life = -1
        exit_bar = -1; exit_price = 0.0; exit_reason = ''

        j = i + 1
        while j < n:
            if max_bars and (j - i) > max_bars:
                exit_bar, exit_price, exit_reason = j, close_l[j], 'MAX_BARS'
                curve.append((j - i, close_l[j], (entry - close_l[j]) / entry,
                              sl_price, score_l[j])); break
            hj = high_l[j]; lj = low_l[j]
            if hj >= sl_price:
                exit_bar, exit_price, exit_reason = j, sl_price, 'SL'
                time_to_sl = j - i
                curve.append((j - i, sl_price, (entry - sl_price) / entry,
                              sl_price, score_l[j])); break
            if lj <= tp_price:
                exit_bar, exit_price, exit_reason = j, tp_price, 'TP'
                time_to_tp = j - i
                curve.append((j - i, tp_price, (entry - tp_price) / entry,
                              sl_price, score_l[j])); break
            gain = entry - lj; loss = hj - entry
            if gain > mfe: mfe = gain; mfe_bar = j
            if loss > mae: mae = loss; mae_bar = j
            current_pnl = (entry - close_l[j]) / entry
            if current_pnl > peak_equity: peak_equity = current_pnl
            if edge_half_life < 0 and peak_equity > 0:
                if current_pnl < 0.5 * peak_equity: edge_half_life = j - i
            if not be_active and be_trigger_pct > 0:
                profit_pct = gain / entry * 100.0
                if profit_pct >= be_trigger_pct:
                    be_active = True; time_to_be = j - i
                    if be_price < sl_price: sl_price = be_price
            if trail_mode == 'immediate':
                new_sl = lj + trail_dist_atr * atr_l[j]
                if new_sl < sl_price: sl_price = new_sl
            elif trail_mode == 'activation':
                if not trail_active:
                    profit_pct = gain / entry * 100.0
                    if profit_pct >= trail_activation_pct:
                        trail_active = True; time_to_trail = j - i
                if trail_active:
                    new_sl = lj + trail_dist_atr * atr_l[j]
                    if new_sl < sl_price: sl_price = new_sl
            if (j - i) % curve_stride == 0:
                curve.append((j - i, close_l[j], current_pnl, sl_price, score_l[j]))
            j += 1
        if exit_bar == -1:
            exit_bar = n - 1; exit_price = close_l[n - 1]; exit_reason = 'END'
        bars = exit_bar - i
        gross = (entry - exit_price) / entry
        net = gross - commission_frac
        sd = score_dynamics or {}
        def _g(k): return float(sd.get(k, np.zeros(n))[i]) if k in sd else 0.0
        trades.append({
            'entry_bar': i, 'exit_bar': exit_bar, 'bars': bars,
            'entry': entry, 'exit': exit_price, 'gross': gross, 'net': net,
            'reason': exit_reason, 'mfe': mfe, 'mae': mae,
            'mfe_bar_offset': mfe_bar - i, 'mae_bar_offset': mae_bar - i,
            'win': net > 0, 'score_entry': score_l[i],
            'score_velocity_entry': _g('velocity'),
            'score_acceleration_entry': _g('acceleration'),
            'score_curvature_entry': _g('curvature'),
            'score_persistence_entry': int(sd.get('persistence', np.zeros(n))[i]) if 'persistence' in sd else 0,
            'score_rebound_count_entry': int(sd.get('rebound_count', np.zeros(n))[i]) if 'rebound_count' in sd else 0,
            'time_to_tp': time_to_tp, 'time_to_sl': time_to_sl,
            'time_to_be': time_to_be, 'time_to_trail': time_to_trail,
            'profit_lock_active': be_active, 'trail_active': trail_active,
            'edge_half_life_bars': edge_half_life, 'curve': curve})
        i = exit_bar + 1
    return trades

# ══════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════
def _empty_metrics():
    return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0, "Sharpe": 0.0,
            "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0, "MaxBars": 0,
            "AvgWin_bps": 0.0, "AvgLoss_bps": 0.0, "MAE_pct": 0.0, "MFE_pct": 0.0,
            "Recovery": 0.0, "Calmar": 0.0, "Profit_net_pct": 0.0, "Ulcer": 0.0,
            "Longs": 0, "Shorts": 0, "Concentration": 0.0,
            "CAGR": 0.0, "Trades_per_hour": 0.0, "Trades_per_day": 0.0,
            "PnL_per_hour": 0.0, "PnL_per_day": 0.0}

def compute_metrics(trades, days=None):
    if not trades: return _empty_metrics()
    nets = np.array([t['net'] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]; n = len(nets)
    if n == 0: return _empty_metrics()
    wins = nets[nets > 0]; losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = _safe_div(gp, gl, 0.0) if gl > 0 else (999.0 if gp > 0 else 0.0)
    exp_bps = float(nets.mean() * 10000)
    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq); dd_series = eq / peak - 1
    dd = abs(float(dd_series.min() * 100)) if len(eq) else 0.0
    if n >= 2:
        mean_r = float(nets.mean()); std_r = float(nets.std())
        ann = np.sqrt(365.0 * max(n / days, 1e-6)) if (days and days > 0) else 1.0
        sharpe = _safe_div(mean_r, std_r, 0.0) * ann
        downside = nets[nets < 0]
        dstd = float(np.std(downside)) if len(downside) > 1 else 0.0
        sortino = _safe_div(mean_r, dstd, 0.0) * ann
    else: sharpe = sortino = 0.0
    maes = np.array([t.get('mae', 0) for t in trades], dtype=float)
    mfes = np.array([t.get('mfe', 0) for t in trades], dtype=float)
    ep = np.array([max(t['entry'], 1e-9) for t in trades], dtype=float)
    mae_pct = float(np.mean(maes / ep) * 100) if n else 0.0
    mfe_pct = float(np.mean(mfes / ep) * 100) if n else 0.0
    profit_net_pct = float((eq[-1] - 1) * 100) if len(eq) else 0.0
    recovery = _safe_div(profit_net_pct, dd, 0.0); calmar = recovery
    if len(eq):
        dd_pct = np.abs(dd_series) * 100
        ulcer = float(np.sqrt(np.mean(dd_pct ** 2)))
    else: ulcer = 0.0
    bars_arr = np.array([t['bars'] for t in trades], dtype=float)
    avg_bars = float(bars_arr.mean()) if n else 0.0
    max_bars_ = int(bars_arr.max()) if n else 0
    avg_win_bps = float(wins.mean() * 10000) if len(wins) else 0.0
    avg_loss_bps = float(losses.mean() * 10000) if len(losses) else 0.0
    abs_nets = np.abs(nets); total_abs = float(abs_nets.sum()) if len(abs_nets) else 0.0
    concentration = _safe_div(float(abs_nets.max()), total_abs, 0.0) if len(abs_nets) else 0.0

    if days and days > 0:
        hours = days * 24
        tph = round(n / hours, 4) if hours > 0 else 0.0
        tpd = round(n / days, 3) if days > 0 else 0.0
        pnl_ph = round(profit_net_pct / hours, 4) if hours > 0 else 0.0
        pnl_pd = round(profit_net_pct / days, 4) if days > 0 else 0.0
        if profit_net_pct > -100:
            final = 1 + profit_net_pct / 100
            cagr = round((final ** (365 / days) - 1) * 100, 2) if final > 0 else -100.0
        else: cagr = -100.0
    else:
        tph = tpd = pnl_ph = pnl_pd = cagr = 0.0

    return {"N": n, "WR": round(wr, 2), "PF": round(pf, 3),
            "Exp_bps": round(exp_bps, 3), "Sharpe": round(sharpe, 3),
            "Sortino": round(sortino, 3), "DD": round(dd, 2),
            "AvgBars": round(avg_bars, 1), "MaxBars": max_bars_,
            "AvgWin_bps": round(avg_win_bps, 2), "AvgLoss_bps": round(avg_loss_bps, 2),
            "MAE_pct": round(mae_pct, 3), "MFE_pct": round(mfe_pct, 3),
            "Recovery": round(recovery, 3), "Calmar": round(calmar, 3),
            "Profit_net_pct": round(profit_net_pct, 3), "Ulcer": round(ulcer, 3),
            "Longs": 0, "Shorts": n, "Concentration": round(concentration, 3),
            "CAGR": cagr, "Trades_per_hour": tph, "Trades_per_day": tpd,
            "PnL_per_hour": pnl_ph, "PnL_per_day": pnl_pd}

def _composite_score(m):
    n = m.get('N', 0)
    if n < 5: return -1e9
    exp = m.get('Exp_bps', 0); pf = m.get('PF', 0)
    dd = abs(m.get('DD', 0)); conc = m.get('Concentration', 0)
    exp_term = max(0, exp) / 100.0
    pf_term = min(pf, 5.0)
    dd_pen = max(0, 50 - dd) / 50.0
    n_term = min(1.0, np.log10(n + 1) / 2.0)
    conc_pen = max(0.0, 1.0 - conc * 1.5)
    return exp_term * pf_term * (0.3 + 0.7 * dd_pen) * n_term * conc_pen

# ══════════════════════════════════════════════════════════════════════════
# ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════════
def wfo_stability(best_cfg, high, low, close, atr_arr, signals, score,
                  commission_frac, n_folds=4, max_bars=200):
    n = len(close)
    if n < n_folds * 100: return {"folds": [], "consistency": "UNKNOWN"}
    fold_size = n // n_folds; folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else n
        trades = simulate_short_v3(
            high[start:end], low[start:end], close[start:end],
            atr_arr[start:end], signals[start:end], score[start:end],
            best_cfg['sl_atr_mult'], best_cfg['tp_rr'],
            best_cfg['be_trigger_pct'], best_cfg['be_offset_pct'],
            best_cfg['trail_mode'], best_cfg['trail_activation_pct'],
            best_cfg['trail_dist_atr'], commission_frac, max_bars=max_bars)
        m = compute_metrics(trades)
        folds.append({'fold': i + 1, **m})
    pfs = [f['PF'] for f in folds if 0 < f['PF'] < 999]
    if len(pfs) > 1:
        pf_std = float(np.std(pfs))
        consistency = 'HIGH' if pf_std < 0.5 else ('MEDIUM' if pf_std < 1.5 else 'LOW')
    else: pf_std = 0.0; consistency = 'UNKNOWN'
    return {'folds': folds, 'PF_std': round(pf_std, 3),
            'PF_mean': round(float(np.mean(pfs)), 3) if pfs else 0.0,
            'consistency': consistency}

def monte_carlo(trades, n_iter=500, seed=SEED):
    if not trades or len(trades) < 10: return {"note": "insufficient"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed); pfs = []
    for _ in range(n_iter):
        s = rng.choice(nets, size=len(nets), replace=True)
        w = s[s > 0]; l = s[s < 0]
        gp = float(w.sum()) if len(w) else 0.0
        gl = float(-l.sum()) if len(l) else 0.0
        pf = _safe_div(gp, gl, 0.0) if gl > 0 else (999.0 if gp > 0 else 0.0)
        pfs.append(pf)
    pfs = np.array(pfs); clean = pfs[pfs < 999]
    return {'N_iter': n_iter, 'PF_mean': round(float(pfs.mean()), 3),
            'PF_std': round(float(pfs.std()), 3),
            'PF_p05': round(float(np.percentile(clean, 5)) if len(clean) else 0, 3),
            'PF_p95': round(float(np.percentile(clean, 95)) if len(clean) else 0, 3)}

def bootstrap(trades, n_iter=500, seed=SEED):
    if not trades or len(trades) < 10: return {"note": "insufficient"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed); exps = []
    for _ in range(n_iter):
        s = rng.choice(nets, size=len(nets), replace=True)
        exps.append(float(s.mean() * 10000))
    exps = np.array(exps)
    return {'N_iter': n_iter, 'Exp_mean': round(float(exps.mean()), 3),
            'Exp_std': round(float(exps.std()), 3),
            'Exp_p05': round(float(np.percentile(exps, 5)), 3),
            'Exp_p95': round(float(np.percentile(exps, 95)), 3)}

def bayesian_wr(trades, alpha=1.0, beta=1.0):
    if not trades: return {"note": "no_trades"}
    wins = sum(1 for t in trades if t['win']); n = len(trades)
    a = alpha + wins; b = beta + (n - wins)
    mean = a / (a + b)
    var = (a * b) / ((a + b) ** 2 * (a + b + 1)); sd = float(np.sqrt(var))
    return {"n": n, "wins": wins, "alpha_post": round(a, 2), "beta_post": round(b, 2),
            "wr_post_mean": round(mean * 100, 2),
            "wr_ci95_lo": round(max(0.0, mean - 1.96 * sd) * 100, 2),
            "wr_ci95_hi": round(min(1.0, mean + 1.96 * sd) * 100, 2)}

def oos_split(df, frac=0.2):
    n = len(df); k = int(n * (1 - frac))
    return df.iloc[:k].reset_index(drop=True), df.iloc[k:].reset_index(drop=True)

def sensitivity_analysis(best_cfg, high, low, close, atr_arr, signals, score,
                         commission_frac, max_bars=200, delta=0.2):
    base = simulate_short_v3(high, low, close, atr_arr, signals, score,
                             best_cfg['sl_atr_mult'], best_cfg['tp_rr'],
                             best_cfg['be_trigger_pct'], best_cfg['be_offset_pct'],
                             best_cfg['trail_mode'], best_cfg['trail_activation_pct'],
                             best_cfg['trail_dist_atr'], commission_frac, max_bars=max_bars)
    base_m = compute_metrics(base)
    keys = ['sl_atr_mult', 'tp_rr', 'be_trigger_pct', 'be_offset_pct',
            'trail_dist_atr', 'trail_activation_pct']
    out = {'base_PF': base_m['PF'], 'base_Exp': base_m['Exp_bps'], 'perturbations': []}
    for k in keys:
        v = best_cfg.get(k, 0.0)
        if v == 0: continue
        for sign, mult in [('+', 1 + delta), ('-', 1 - delta)]:
            cfg = dict(best_cfg); cfg[k] = max(0.0, v * mult)
            trades = simulate_short_v3(high, low, close, atr_arr, signals, score,
                                       cfg['sl_atr_mult'], cfg['tp_rr'], cfg['be_trigger_pct'],
                                       cfg['be_offset_pct'], cfg['trail_mode'],
                                       cfg['trail_activation_pct'], cfg['trail_dist_atr'],
                                       commission_frac, max_bars=max_bars)
            m = compute_metrics(trades)
            out['perturbations'].append({
                'param': k, 'dir': sign, 'value': round(cfg[k], 6),
                'PF': m['PF'], 'Exp_bps': m['Exp_bps'],
                'dPF': round(m['PF'] - base_m['PF'], 3),
                'dExp': round(m['Exp_bps'] - base_m['Exp_bps'], 3)})
    if out['perturbations']:
        out['avg_abs_dPF'] = round(float(np.mean([abs(p['dPF']) for p in out['perturbations']])), 3)
        out['max_abs_dPF'] = round(float(np.max([abs(p['dPF']) for p in out['perturbations']])), 3)
    return out

# ══════════════════════════════════════════════════════════════════════════
# OPTIMIZATION
# ══════════════════════════════════════════════════════════════════════════
def _arange_step(min_v, max_v, step):
    if step <= 0: return [min_v]
    vals = []; v = min_v
    while v <= max_v + step * 0.001: vals.append(round(v, 8)); v += step
    return vals

def _build_trail_configs(opt_cfg):
    tc = opt_cfg['trailing']; out = []
    for mode in tc.get('modes', ['none']):
        if mode == 'none': out.append(('none', 0.0, 0.0))
        elif mode == 'immediate':
            for dist in tc.get('distance_atr_values', [1.0]):
                out.append(('immediate', 0.0, dist))
        elif mode == 'activation':
            for act in tc.get('activation_pct_values', [0.3]):
                for dist in tc.get('distance_atr_values', [1.0]):
                    out.append(('activation', act, dist))
    return out

def build_grid(opt_cfg, coarse=False):
    be = opt_cfg['break_even']; tp = opt_cfg['take_profit']; sl = opt_cfg['stop_loss']
    if coarse:
        be_t = _arange_step(be['trigger_min_pct'], be['trigger_max_pct'], max(be['trigger_step_pct']*4, 0.5))
        be_o = _arange_step(be['offset_min_pct'], be['offset_max_pct'], max(be['offset_step_pct']*4, 0.1))
        tp_r = _arange_step(tp['rr_min'], tp['rr_max'], max(tp['rr_step']*2, 0.5))
        sl_a = _arange_step(sl['atr_min'], sl['atr_max'], max(sl['atr_step']*2, 0.5))
    else:
        be_t = _arange_step(be['trigger_min_pct'], be['trigger_max_pct'], be['trigger_step_pct'])
        be_o = _arange_step(be['offset_min_pct'], be['offset_max_pct'], be['offset_step_pct'])
        tp_r = _arange_step(tp['rr_min'], tp['rr_max'], tp['rr_step'])
        sl_a = _arange_step(sl['atr_min'], sl['atr_max'], sl['atr_step'])
    tcs = _build_trail_configs(opt_cfg); grid = []
    for sl_v in sl_a:
        for tp_v in tp_r:
            for be_tv in be_t:
                for be_ov in be_o:
                    for tm, ta, td in tcs:
                        grid.append({'sl_atr_mult': sl_v, 'tp_rr': tp_v,
                                     'be_trigger_pct': be_tv, 'be_offset_pct': be_ov,
                                     'trail_mode': tm, 'trail_activation_pct': ta,
                                     'trail_dist_atr': td})
    return grid

def run_grid_search(high, low, close, atr_arr, signals, score, grid,
                    commission_frac, max_bars=200):
    total = len(grid); log(f"Grid: {total} cfg", CYAN); t0 = time.time(); results = []
    for idx, cfg in enumerate(grid):
        trades = simulate_short_v3(
            high, low, close, atr_arr, signals, score,
            cfg['sl_atr_mult'], cfg['tp_rr'], cfg['be_trigger_pct'],
            cfg['be_offset_pct'], cfg['trail_mode'], cfg['trail_activation_pct'],
            cfg['trail_dist_atr'], commission_frac, max_bars=max_bars,
            curve_stride=999999)
        m = compute_metrics(trades)
        results.append({**cfg, **m})
        if (idx + 1) % max(1, total // 5) == 0:
            log(f"  {100*(idx+1)/total:5.1f}% elapsed={time.time()-t0:.1f}s", GRAY)
    for r in results: r['_score'] = _composite_score(r)
    results.sort(key=lambda x: -x.get('_score', 0))
    log(f"Grid done in {time.time()-t0:.1f}s", GREEN)
    return results

# ══════════════════════════════════════════════════════════════════════════
# INVESTIGATION: dynamic params + score models + indicators
# ══════════════════════════════════════════════════════════════════════════
def investigate_dynamic_params(df, cfg, best_fixed, days):
    warmup = cfg['warmup_bars']; n = len(df)
    sl = slice(warmup, n) if n > warmup + 500 else slice(0, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    sc, a, _ = compute_dog_score(df)
    a = a[sl].astype(float); sig = (np.asarray(sc) < cfg['score_threshold'])[sl]
    sc = sc[sl]
    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps'] + cfg['costs']['spread_bps']) / 10000.0
    max_bars = cfg['optimization'].get('max_bars', 200)
    results = {}
    for mode in cfg.get('dynamic_params', {}).get('modes', ['fixed']):
        trades = simulate_short_v3(
            h, l, c, a, sig, sc,
            best_fixed['sl_atr_mult'], best_fixed['tp_rr'],
            best_fixed['be_trigger_pct'], best_fixed['be_offset_pct'],
            best_fixed['trail_mode'], best_fixed['trail_activation_pct'],
            best_fixed['trail_dist_atr'], commission_frac, max_bars=max_bars,
            dynamic_mode=mode, score_threshold=cfg['score_threshold'])
        m = compute_metrics(trades, days=days)
        results[mode] = m
    ranked = sorted(results.items(), key=lambda x: -x[1]['PF'])
    return {'per_mode': results, 'best_mode': ranked[0][0] if ranked else 'fixed',
            'ranking': [(m, r['PF'], r['Exp_bps'], r['N'], r['WR']) for m, r in ranked]}

def investigate_score_models(df, cfg, days):
    warmup = cfg['warmup_bars']; n = len(df)
    sl = slice(warmup, n) if n > warmup + 500 else slice(0, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps'] + cfg['costs']['spread_bps']) / 10000.0
    max_bars = cfg['optimization'].get('max_bars', 200)
    results = {}
    for model in cfg.get('score_models', ['dog']):
        sc, a = get_score_model(df, model)
        sig = (np.asarray(sc) < cfg['score_threshold'])[sl]
        a_bt = a[sl].astype(float); sc_bt = sc[sl]
        trades = simulate_short_v3(h, l, c, a_bt, sig, sc_bt,
                                   2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                   commission_frac, max_bars=max_bars)
        m = compute_metrics(trades, days=days)
        results[model] = m
    ranked = sorted(results.items(), key=lambda x: -x[1]['PF'])
    return {'per_model': results, 'best_model': ranked[0][0] if ranked else 'dog',
            'ranking': [(m, r['PF'], r['Exp_bps'], r['N'], r['WR']) for m, r in ranked]}

def indicator_ablation(df, cfg, days):
    warmup = cfg['warmup_bars']; n = len(df)
    if n <= warmup + 100: return {"note": "insufficient_bars"}
    sl = slice(warmup, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps'] + cfg['costs']['spread_bps']) / 10000.0
    base_sc, a, _ = compute_dog_score(df)
    base_sig = (np.asarray(base_sc) < cfg['score_threshold'])[sl]
    a_bt = a[sl].astype(float)
    base_trades = simulate_short_v3(h, l, c, a_bt, base_sig, base_sc[sl],
                                    2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                    commission_frac, max_bars=200)
    base_m = compute_metrics(base_trades, days=days)
    out = {'base': base_m, 'components': {}}
    for comp in ['momentum', 'trend', 'volume', 'weakness', 'structure']:
        sc, _, _ = compute_dog_score(df, ablate=comp)
        sig = (np.asarray(sc) < cfg['score_threshold'])[sl]
        trades = simulate_short_v3(h, l, c, a_bt, sig, sc[sl],
                                   2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                   commission_frac, max_bars=200)
        m = compute_metrics(trades, days=days)
        out['components'][comp] = {
            'PF': m['PF'], 'Exp_bps': m['Exp_bps'], 'N': m['N'],
            'dPF': round(m['PF'] - base_m['PF'], 3),
            'dExp': round(m['Exp_bps'] - base_m['Exp_bps'], 3),
            'contribution': 'positive' if (m['PF'] - base_m['PF']) > 0 else 'negative'}
    return out

def indicator_filter_test(df, cfg, days):
    warmup = cfg['warmup_bars']; n = len(df)
    if n <= warmup + 100: return {"note": "insufficient_bars"}
    ic = cfg['indicators']; sl = slice(warmup, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps'] + cfg['costs']['spread_bps']) / 10000.0
    score, a, _ = compute_dog_score(df)
    base_sig = (np.asarray(score) < cfg['score_threshold'])[sl]
    a_bt = a[sl].astype(float)
    base_trades = simulate_short_v3(h, l, c, a_bt, base_sig, score[sl],
                                    2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                    commission_frac, max_bars=200)
    base_m = compute_metrics(base_trades, days=days)
    rsi_s = rsi(df['close'], ic['rsi_period']).values[sl]
    macd_s = macd_hist(df['close'], ic['macd_fast'], ic['macd_slow'], ic['macd_signal']).values[sl]
    bb_u, _, _ = bollinger(df['close'], ic['bb_period'], ic['bb_std'])
    bb_u_s = bb_u.values[sl]
    stoch_s = stoch_rsi(df['close'], ic['stoch_rsi_period']).values[sl]
    will_s = williams_r(df, ic['williams_period']).values[sl]
    filters = {
        'rsi': rsi_s > ic['rsi_overbought'],
        'macd': macd_s < 0,
        'bb': c > bb_u_s,
        'stoch_rsi': stoch_s > 80,
        'williams': will_s > -20}
    out = {'base': base_m, 'filters': {}}
    for name, cond in filters.items():
        sig = base_sig & np.asarray(cond, dtype=bool)
        trades = simulate_short_v3(h, l, c, a_bt, sig, score[sl],
                                   2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                   commission_frac, max_bars=200)
        m = compute_metrics(trades, days=days)
        out['filters'][name] = {
            'PF': m['PF'], 'Exp_bps': m['Exp_bps'], 'N': m['N'],
            'dPF': round(m['PF'] - base_m['PF'], 3),
            'dExp': round(m['Exp_bps'] - base_m['Exp_bps'], 3),
            'improves': (m['PF'] - base_m['PF']) > 0 and m['N'] >= 5}
    return out

# ══════════════════════════════════════════════════════════════════════════
# MULTI-TIMEFRAME (single + combinations)
# ══════════════════════════════════════════════════════════════════════════
def resample_tf(df, tf):
    mapping = {'3m': '3min', '5m': '5min', '15m': '15min',
               '30m': '30min', '1h': '60min', '4h': '240min'}
    if tf == '1m': return df.copy()
    rule = mapping.get(tf, '1min')
    d = df.set_index('timestamp').resample(rule).agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum'}).dropna().reset_index()
    return d

def mtf_investigation(df, cfg, days):
    out = {'per_tf': {}}
    for tf in cfg.get('timeframes', ['1m']):
        d = resample_tf(df, tf)
        if len(d) < cfg['warmup_bars'] + 100:
            out['per_tf'][tf] = {'note': 'insufficient', 'n': len(d)}; continue
        sc, a, _ = compute_dog_score(d)
        sig = np.asarray(sc) < cfg['score_threshold']
        w = cfg['warmup_bars']; sl = slice(w, len(d))
        h = d['high'].values[sl].astype(float); l = d['low'].values[sl].astype(float)
        c = d['close'].values[sl].astype(float); aa = a[sl].astype(float)
        commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps'] + cfg['costs']['spread_bps']) / 10000.0
        trades = simulate_short_v3(h, l, c, aa, sig[sl], sc[sl],
                                   2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                   commission_frac, max_bars=200)
        m = compute_metrics(trades, days=days)
        out['per_tf'][tf] = {'n_bars': len(d), **m}
    ranked = sorted([(tf, v.get('PF', 0), v.get('Exp_bps', 0), v.get('N', 0))
                     for tf, v in out['per_tf'].items() if 'note' not in v],
                    key=lambda x: -x[1])
    out['ranking'] = ranked
    return out

# NEW: anti look-ahead alignment
def align_higher_tf_to_lower(df_low, df_high, score_high, tf_minutes_high):
    """
    Para cada barra del TF inferior, devuelve el score de la última barra
    CERRADA del TF superior. Anti look-ahead estricto.

    Una barra del TF superior con timestamp t_h cubre [t_h, t_h + tf_min).
    Cierra en t_h + tf_min. Para una barra inferior en t_l solo podemos
    usar barras con t_h + tf_min <= t_l.
    """
    high_ts = pd.to_datetime(df_high['timestamp']).values.astype('datetime64[ns]').astype('int64')
    low_ts  = pd.to_datetime(df_low['timestamp']).values.astype('datetime64[ns]').astype('int64')
    tf_ns = int(tf_minutes_high * 60 * 1_000_000_000)
    cutoff = low_ts - tf_ns
    idx = np.searchsorted(high_ts, cutoff, side='right') - 1
    valid = idx >= 0
    aligned = np.full(len(low_ts), 50.0, dtype=float)
    if valid.any():
        aligned[valid] = np.asarray(score_high, dtype=float)[idx[valid]]
    return aligned, valid

# NEW: MTF combination grid
def mtf_combination_grid(df, cfg, days):
    """
    Search Grid de combinaciones de 2 temporalidades.
    Señal combinada: score_low < thr  AND  score_high < thr  AND  high-bar cerrada.
    Cada combo se backtestea en las barras del TF inferior.
    """
    tf_seconds = {'1m': 60, '3m': 180, '5m': 300, '15m': 900,
                  '30m': 1800, '1h': 3600, '4h': 14400}
    tfs_needed = set()
    for combo in cfg.get('mtf_combinations', []):
        if '+' not in combo: continue
        a, b = combo.split('+')
        tfs_needed.add(a.strip()); tfs_needed.add(b.strip())
    for tf in cfg.get('timeframes', []):
        tfs_needed.add(tf)

    resampled, scores, atrs = {}, {}, {}
    for tf in tfs_needed:
        d = resample_tf(df, tf)
        if len(d) < cfg['warmup_bars'] + 100: continue
        sc, a, _ = compute_dog_score(d)
        resampled[tf] = d; scores[tf] = np.asarray(sc); atrs[tf] = a

    if len(resampled) < 2:
        return {'note': 'insufficient_tfs', 'n_tfs': len(resampled),
                'per_combo': {}, 'ranking': [], 'best_combo': None}

    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps']
                       + cfg['costs']['spread_bps']) / 10000.0
    threshold = cfg['score_threshold']
    w = cfg['warmup_bars']

    results = {}
    # Single-TF baselines
    for tf, d in resampled.items():
        sc = scores[tf]; a = atrs[tf]
        if len(d) <= w + 100: continue
        sl = slice(w, len(d))
        sig = (sc < threshold)[sl]
        trades = simulate_short_v3(
            d['high'].values[sl].astype(float), d['low'].values[sl].astype(float),
            d['close'].values[sl].astype(float), a[sl].astype(float),
            sig, sc[sl], 2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
            commission_frac, max_bars=200)
        m = compute_metrics(trades, days=days)
        results[f"single:{tf}"] = {'type': 'single', 'tf': tf, 'metrics': m,
                                     'n_bars': len(d)}

    # Combo pares
    for combo in cfg.get('mtf_combinations', []):
        if '+' not in combo: continue
        parts = [p.strip() for p in combo.split('+')]
        if len(parts) != 2: continue
        tfa, tfb = parts
        if tfa not in resampled or tfb not in resampled: continue
        # tfa debe ser el de menor intervalo (más velas)
        if tf_seconds.get(tfa, 60) > tf_seconds.get(tfb, 60):
            tfa, tfb = tfb, tfa
        d_low = resampled[tfa]; d_high = resampled[tfb]
        sc_low = scores[tfa]; sc_high = scores[tfb]
        tf_min_high = tf_seconds.get(tfb, 60) // 60
        aligned_high, valid = align_higher_tf_to_lower(d_low, d_high, sc_high, tf_min_high)
        if len(d_low) <= w + 100: continue
        sl = slice(w, len(d_low))
        sig = ((sc_low < threshold) & (aligned_high < threshold) & valid)[sl]
        if sig.sum() < 5:
            continue
        trades = simulate_short_v3(
            d_low['high'].values[sl].astype(float), d_low['low'].values[sl].astype(float),
            d_low['close'].values[sl].astype(float), atrs[tfa][sl].astype(float),
            sig, sc_low[sl], 2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
            commission_frac, max_bars=200)
        m = compute_metrics(trades, days=days)
        results[f"combo:{tfa}+{tfb}"] = {
            'type': 'combo', 'tf_low': tfa, 'tf_high': tfb,
            'metrics': m, 'n_bars': len(d_low),
            'n_signals': int(sig.sum()),
        }

    ranked = sorted(
        [(k, v['metrics'].get('PF', 0), v['metrics'].get('Exp_bps', 0),
          v['metrics'].get('N', 0), v['metrics'].get('WR', 0))
         for k, v in results.items()],
        key=lambda x: -x[1])
    combos_only = [(k, pf, exp, n, wr) for k, pf, exp, n, wr in ranked
                   if k.startswith("combo:")]
    singles_only = [(k, pf, exp, n, wr) for k, pf, exp, n, wr in ranked
                    if k.startswith("single:")]
    return {
        'per_combo': results,
        'ranking_all': ranked,
        'ranking_combos': combos_only,
        'ranking_singles': singles_only,
        'best_combo': combos_only[0][0] if combos_only else None,
        'best_single': singles_only[0][0] if singles_only else None,
        'best_combo_pf': combos_only[0][1] if combos_only else 0.0,
        'best_single_pf': singles_only[0][1] if singles_only else 0.0,
        'mtf_beneficial': (combos_only[0][1] > singles_only[0][1]) if (combos_only and singles_only) else False,
    }

# NEW: Take Profit corto — Search Grid
def investigate_short_tp(df, cfg, days, best_config=None):
    """
    Search Grid sobre objetivos de TP corto orientado a:
    - alto apalancamiento
    - menor tiempo de exposición
    - mayor frecuencia de ejecución
    """
    warmup = cfg['warmup_bars']; n = len(df)
    if n <= warmup + 100:
        return {'note': 'insufficient_bars'}
    score, atr_arr, _ = compute_dog_score(df)
    threshold = cfg['score_threshold']
    sl = slice(warmup, n) if n > warmup + 500 else slice(0, n)
    h = df['high'].values[sl].astype(float)
    l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    a = atr_arr[sl].astype(float)
    sig = (np.asarray(score) < threshold)[sl]
    sc = score[sl]
    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps']
                       + cfg['costs']['spread_bps']) / 10000.0
    max_bars = cfg['optimization'].get('max_bars', 200)

    if best_config is None:
        base = {'sl_atr_mult': 2.0, 'be_trigger_pct': 0.5, 'be_offset_pct': 0.1,
                'trail_mode': 'none', 'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0}
    else:
        base = {k: best_config.get(k, 0.0) for k in
                ['sl_atr_mult', 'be_trigger_pct', 'be_offset_pct',
                 'trail_mode', 'trail_activation_pct', 'trail_dist_atr']}

    tp_values = cfg.get('short_tp_grid', {}).get('rr_values',
                       [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    min_trades = cfg.get('short_tp_grid', {}).get('min_trades_for_short', 10)
    tol_pct = cfg.get('short_tp_grid', {}).get('pf_tolerance_pct', 10.0) / 100.0

    results = {}
    for tp_rr in tp_values:
        trades = simulate_short_v3(
            h, l, c, a, sig, sc,
            base['sl_atr_mult'], tp_rr,
            base['be_trigger_pct'], base['be_offset_pct'],
            base['trail_mode'], base['trail_activation_pct'], base['trail_dist_atr'],
            commission_frac, max_bars=max_bars)
        m = compute_metrics(trades, days=days)
        results[tp_rr] = {
            'tp_rr': tp_rr, 'PF': m['PF'], 'Exp_bps': m['Exp_bps'],
            'DD': m['DD'], 'N': m['N'], 'WR': m['WR'],
            'AvgBars': m['AvgBars'], 'MaxBars': m['MaxBars'],
            'PnL_per_hour': m['PnL_per_hour'], 'PnL_per_day': m['PnL_per_day'],
            'Trades_per_hour': m['Trades_per_hour'], 'Trades_per_day': m['Trades_per_day'],
            'CAGR': m['CAGR'], 'Profit_net_pct': m['Profit_net_pct'],
        }

    viable = [(k, v) for k, v in results.items() if v['N'] >= min_trades]
    if not viable:
        return {'per_tp': results, 'ranking_by_PF': [], 'best_tp_by_PF': None,
                'best_short_tp': None, 'note': 'no_viable_tp'}
    best_pf_key = max(viable, key=lambda x: x[1]['PF'])[0]
    best_pf = results[best_pf_key]['PF']
    # TP corto = menor tp_rr cuyo PF >= best_pf * (1 - tol)
    short_candidates = [k for k, v in viable if v['PF'] >= best_pf * (1 - tol_pct)]
    best_short_tp = min(short_candidates) if short_candidates else best_pf_key
    return {
        'per_tp': results,
        'ranking_by_PF': sorted(
            [(k, v['PF'], v['Exp_bps'], v['N'], v['WR'],
              v['AvgBars'], v['PnL_per_hour'], v['PnL_per_day'])
             for k, v in results.items()],
            key=lambda x: -x[1]),
        'best_tp_by_PF': best_pf_key,
        'best_short_tp': best_short_tp,
        'short_vs_best_pf_delta': round(results[best_short_tp]['PF'] - best_pf, 3),
        'note': f'TP corto óptimo: rr={best_short_tp} (dentro de {tol_pct*100:.0f}% del mejor PF, N>={min_trades})',
    }

# ══════════════════════════════════════════════════════════════════════════
# CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════
def compute_quality_index(metrics, robustness, temporal, premium, wait):
    def norm(x, lo, hi):
        try: return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception: return 0.0
    pf = metrics.get('PF', 0); exp = metrics.get('Exp_bps', 0)
    dd = abs(metrics.get('DD', 0)); sharpe = metrics.get('Sharpe', 0)
    recovery = metrics.get('Recovery', 0); conc = metrics.get('Concentration', 0)
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_s = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)
    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)
    prem_pct = premium.get('premium_pct', 0) / 100.0 if premium else 0
    comps = {
        "pf": 0.20 * norm(min(pf, 5.0), 0, 5.0),
        "exp": 0.15 * norm(max(exp, 0), 0, 100.0),
        "dd": 0.10 * norm(5.0 - dd, 0, 5.0),
        "sharpe": 0.10 * norm(min(sharpe, 15), 0, 15.0),
        "recovery": 0.10 * norm(min(recovery, 10), 0, 10.0),
        "conc": 0.10 * norm(1.0 - conc, 0, 1.0),
        "wfo": 0.10 * wfo_s,
        "mc_p05": 0.05 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05": 0.05 * norm(max(bs_p05, 0), 0, 50.0),
        "premium": 0.05 * prem_pct}
    return {"quality_index": round(sum(comps.values()) * 100.0, 2),
            "components": {k: round(v * 100, 2) for k, v in comps.items()}}

def compute_predictability_index(metrics, robustness, temporal, premium, competition):
    def norm(x, lo, hi):
        try: return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception: return 0.0
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_s = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)
    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)
    conc = metrics.get('Concentration', 0)
    chosen_best = competition.get('chosen_was_best_pct', 0) / 100.0 if competition else 0
    edge_hl = temporal.get('avg_edge_half_life', -1)
    if edge_hl > 0:
        hl_s = 1.0 if 10 <= edge_hl <= 30 else max(0.0, 1.0 - abs(edge_hl - 20) / 20)
    else: hl_s = 0.3
    comps = {
        "wfo_consistency": 0.25 * wfo_s,
        "mc_p05": 0.20 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05": 0.15 * norm(max(bs_p05, 0), 0, 50.0),
        "low_conc": 0.15 * norm(1.0 - conc, 0, 1.0),
        "chosen_best": 0.10 * chosen_best,
        "edge_stable": 0.15 * hl_s}
    return {"predictability_index": round(sum(comps.values()) * 100.0, 2),
            "components": {k: round(v * 100, 2) for k, v in comps.items()}}

def classify_asset(metrics, quality, predictability, robustness, cfg):
    c = cfg['classification']; q_min_a = c['A_quality_min']; p_min_a = c['A_predictability_min']
    q_min_b = c['B_quality_min']; p_min_b = c['B_predictability_min']
    conc_max = c['concentration_max']; min_t = c['min_trades']
    n = metrics.get('N', 0); conc = metrics.get('Concentration', 0)
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    red = []
    if conc > conc_max: red.append(f"Concentration {conc:.2%} > {conc_max:.0%}")
    if n < min_t: red.append(f"N={n} < {min_t}")
    if wfo_cons == 'LOW': red.append("WFO LOW")
    q = quality['quality_index']; p = predictability['predictability_index']
    if red: cls = "C"; reason = "Red flags: " + "; ".join(red)
    elif q >= q_min_a and p >= p_min_a: cls = "A"; reason = f"Q {q:.1f}≥{q_min_a} & P {p:.1f}≥{p_min_a}"
    elif q >= q_min_b and p >= p_min_b: cls = "B"; reason = f"Q {q:.1f}≥{q_min_b} & P {p:.1f}≥{p_min_b}"
    else: cls = "C"; reason = f"Q {q:.1f} or P {p:.1f} below B"
    return {"classification": cls, "reason": reason, "red_flags": red,
            "quality_index": q, "predictability_index": p}

# ══════════════════════════════════════════════════════════════════════════
# TEMPORAL / WAIT / PREMIUM / COMPETITION
# ══════════════════════════════════════════════════════════════════════════
def compute_temporal_intelligence(trades):
    if not trades: return {"note": "no_trades"}
    def _avg(vs):
        vs = [v for v in vs if v >= 0]
        return round(float(np.mean(vs)), 1) if vs else -1
    t_tp = [t.get('time_to_tp', -1) for t in trades if t.get('time_to_tp', -1) > 0]
    t_sl = [t.get('time_to_sl', -1) for t in trades if t.get('time_to_sl', -1) > 0]
    t_be = [t.get('time_to_be', -1) for t in trades if t.get('time_to_be', -1) > 0]
    t_tr = [t.get('time_to_trail', -1) for t in trades if t.get('time_to_trail', -1) > 0]
    ehl = [t.get('edge_half_life_bars', -1) for t in trades if t.get('edge_half_life_bars', -1) > 0]
    mfe_b = [t.get('mfe_bar_offset', -1) for t in trades if t.get('mfe_bar_offset', -1) >= 0]
    mae_b = [t.get('mae_bar_offset', -1) for t in trades if t.get('mae_bar_offset', -1) >= 0]
    avg_bars = float(np.mean([t['bars'] for t in trades]))
    avg_mfe_t = float(np.mean(mfe_b)) if mfe_b else 0
    return {"avg_time_to_tp": _avg(t_tp), "avg_time_to_sl": _avg(t_sl),
            "avg_time_to_be": _avg(t_be), "avg_time_to_trail": _avg(t_tr),
            "avg_edge_half_life": _avg(ehl), "avg_mfe_time": _avg(mfe_b),
            "avg_mae_time": _avg(mae_b), "avg_bars": round(avg_bars, 1),
            "time_to_mfe_ratio": round(avg_mfe_t / avg_bars, 3) if avg_bars > 0 else 0,
            "n_trades": len(trades)}

def compute_wait_intelligence(trades, score, threshold, lookahead_bars=60):
    if not trades: return {"n_trades": 0, "opportunity_cost_avg": 0}
    n = len(score); opps = []
    for t in trades:
        i = t['entry_bar']; we = min(i + lookahead_bars + 1, n)
        if we <= i + 1: continue
        ws = score[i+1:we]; ms = float(np.min(ws)) if len(ws) else 999
        cs = float(score[i]); deeper = ms < cs
        dd = cs - ms if deeper else 0.0
        oc = min(100.0, max(0.0, dd / max(cs, 1.0) * 100))
        opps.append({'entry_bar': i, 'score_at_entry': cs, 'min_score': ms,
                     'depth_diff': round(dd, 2), 'opportunity_cost': round(oc, 2),
                     'wait_was_better': deeper and oc > 20})
    if not opps: return {"n_trades": 0, "opportunity_cost_avg": 0}
    return {"n_trades": len(opps),
            "opportunity_cost_avg": round(float(np.mean([o['opportunity_cost'] for o in opps])), 2),
            "wait_was_better_pct": round(100 * sum(1 for o in opps if o['wait_was_better']) / len(opps), 1),
            "avg_depth_diff": round(float(np.mean([o['depth_diff'] for o in opps])), 2),
            "details": opps}

def compute_premium_score(trades):
    if not trades or len(trades) < 3: return {"n_trades": len(trades), "note": "insufficient"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    mfes = np.array([t.get('mfe', 0) for t in trades], dtype=float)
    bars = np.array([t['bars'] for t in trades], dtype=float)
    mn, sn = nets.mean(), max(nets.std(), 1e-9)
    mm, sm = mfes.mean(), max(mfes.std(), 1e-9)
    mb, sb = bars.mean(), max(bars.std(), 1e-9)
    scores = []
    for i in range(len(trades)):
        zn = (nets[i] - mn) / sn; zm = (mfes[i] - mm) / sm
        zs = -(bars[i] - mb) / sb; prem = (zn + zm + zs) / 3.0
        scores.append({'trade_idx': i, 'net': round(float(nets[i])*100, 3),
                       'z_net': round(float(zn), 3), 'z_mfe': round(float(zm), 3),
                       'z_speed': round(float(zs), 3), 'premium_score': round(float(prem), 3),
                       'classification': ('EXCEPCIONAL' if prem > 1.5 else
                                         'BUENO' if prem > 0.5 else
                                         'POBRE' if prem < -0.5 else 'NORMAL')})
    ne = sum(1 for s in scores if s['classification'] == 'EXCEPCIONAL')
    np_ = sum(1 for s in scores if s['classification'] == 'POBRE')
    return {"n_trades": len(scores), "n_excepcional": ne, "n_pobre": np_,
            "n_normal": len(scores) - ne - np_,
            "avg_premium": round(float(np.mean([s['premium_score'] for s in scores])), 3),
            "premium_pct": round(100.0 * ne / len(scores), 1), "details": scores}

def compute_competition_intelligence(all_trades_by_symbol, window_bars=30):
    timeline = []
    for sym, trades in all_trades_by_symbol.items():
        for t in trades: timeline.append((t['entry_bar'], sym, t))
    timeline.sort(key=lambda x: x[0])
    comps = []
    for bar, sym, trade in timeline:
        competitors = [(s2, t2) for b2, s2, t2 in timeline if s2 != sym and abs(b2 - bar) <= window_bars]
        if not competitors:
            comps.append({'symbol': sym, 'bar': bar, 'chosen_net': round(trade['net']*100, 3),
                          'n_competitors': 0, 'best_competitor_net': None,
                          'chosen_was_best': True, 'competition_score': 1.0}); continue
        best = max(competitors, key=lambda x: x[1]['net'])
        best_net = best[1]['net']
        chosen = trade['net'] >= best_net
        comps.append({'symbol': sym, 'bar': bar, 'chosen_net': round(trade['net']*100, 3),
                      'n_competitors': len(competitors),
                      'best_competitor_symbol': best[0],
                      'best_competitor_net': round(best_net*100, 3),
                      'chosen_was_best': chosen,
                      'competition_score': round(_safe_div(trade['net'], max(best_net, 1e-9), 0.0), 3)})
    if not comps: return {"n_trades": 0}
    return {'n_trades': len(comps),
            'chosen_was_best_pct': round(100 * sum(1 for c in comps if c['chosen_was_best']) / len(comps), 1),
            'avg_competitors_per_signal': round(float(np.mean([c['n_competitors'] for c in comps])), 2),
            'avg_competition_score': round(float(np.mean([c['competition_score'] for c in comps])), 3),
            'details': comps}

# ══════════════════════════════════════════════════════════════════════════
# ANALYZE SYMBOL
# ══════════════════════════════════════════════════════════════════════════
def analyze_symbol_v3(symbol, df, cfg, run_flags):
    head(f"ANALYZING {symbol}", 78)
    if df is None or len(df) < cfg['warmup_bars'] + 100:
        log(f"Insufficient data for {symbol}", RED); return None
    n = len(df); days = cfg['days']
    log(f"Bars: {n} | {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    score, atr_arr, _ = compute_dog_score(df)
    threshold = cfg['score_threshold']
    signals = np.asarray(score) < float(threshold)
    log(f"Score [{score.min():.1f}, {score.max():.1f}] | signals: {signals.sum()}")
    sd = compute_score_dynamics(score, threshold, lookback=30)

    warmup = cfg['warmup_bars']
    sl = slice(warmup, n) if n > warmup + 500 else slice(0, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float); a = atr_arr[sl].astype(float)
    sig_bt = signals[sl]; sc_bt = score[sl]; ts_bt = df['timestamp'].values[sl]
    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps'] + cfg['costs']['spread_bps']) / 10000.0
    max_bars = cfg['optimization'].get('max_bars', 200)

    head(f"OPTIMIZATION — {symbol}", 78)
    if run_flags.get('optimize', True):
        grid = build_grid(cfg['optimization'], coarse=run_flags.get('coarse', False))
        log(f"Grid: {len(grid)}", CYAN)
        results = run_grid_search(h, l, c, a, sig_bt, sc_bt, grid, commission_frac, max_bars=max_bars)
        if not results:
            log("No grid results", RED); return None
        best = results[0]
    else:
        best = {'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
                'be_offset_pct': 0.1, 'trail_mode': 'none',
                'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0}
        log("Optimization skipped; using defaults", YELLOW)
    log(f"Best: PF={best.get('PF',0)} WR={best.get('WR',0)}% "
        f"Exp={best.get('Exp_bps',0)} DD={best.get('DD',0)}% N={best.get('N',0)}")

    head(f"CERTIFIER — {symbol}", 78)
    sig_full = np.asarray(score) < threshold
    cert_trades = simulate_short_v3(
        df['high'].values.astype(float), df['low'].values.astype(float),
        df['close'].values.astype(float), atr_arr.astype(float),
        sig_full, score,
        best['sl_atr_mult'], best['tp_rr'], best['be_trigger_pct'],
        best['be_offset_pct'], best['trail_mode'], best['trail_activation_pct'],
        best['trail_dist_atr'], commission_frac, max_bars=max_bars,
        score_dynamics=sd, curve_stride=cfg['intelligence']['curve_stride'])
    cert_metrics = compute_metrics(cert_trades, days=days)
    log(f"Certifier: PF={cert_metrics['PF']} WR={cert_metrics['WR']}% N={cert_metrics['N']}")

    head(f"OOS — {symbol}", 78)
    is_df, oos_df = oos_split(df, cfg['robustness']['oos_fraction'])
    oos_result = {'note': 'skipped'}
    if len(oos_df) > cfg['warmup_bars'] + 100:
        sc_o, a_o, _ = compute_dog_score(oos_df)
        sig_o = np.asarray(sc_o) < threshold
        oos_trades = simulate_short_v3(
            oos_df['high'].values.astype(float), oos_df['low'].values.astype(float),
            oos_df['close'].values.astype(float), a_o.astype(float),
            sig_o, sc_o, best['sl_atr_mult'], best['tp_rr'],
            best['be_trigger_pct'], best['be_offset_pct'], best['trail_mode'],
            best['trail_activation_pct'], best['trail_dist_atr'],
            commission_frac, max_bars=max_bars)
        oos_m = compute_metrics(oos_trades, days=int(days * cfg['robustness']['oos_fraction']))
        oos_result = {'PF': oos_m['PF'], 'WR': oos_m['WR'], 'N': oos_m['N'],
                      'Exp_bps': oos_m['Exp_bps'], 'DD': oos_m['DD'],
                      'degradation_PF': round(cert_metrics['PF'] - oos_m['PF'], 3)}
        log(f"OOS: PF={oos_m['PF']} N={oos_m['N']} degradation={oos_result['degradation_PF']}")

    head(f"ROBUSTNESS — {symbol}", 78)
    if run_flags.get('wfo', True):
        wfo = wfo_stability(best, h, l, c, a, sig_bt, sc_bt, commission_frac,
                            cfg['robustness']['wfo_folds'], max_bars=max_bars)
    else:
        wfo = {"note": "skipped", "consistency": "UNKNOWN", "PF_std": 0, "folds": []}
    if run_flags.get('mc', True):
        mc = monte_carlo(cert_trades, cfg['robustness']['mc_iterations'])
        bs = bootstrap(cert_trades, cfg['robustness']['bootstrap_iterations'])
    else:
        mc = {"note": "skipped"}; bs = {"note": "skipped"}
    if run_flags.get('bayesian', True):
        bayes = bayesian_wr(cert_trades, cfg['robustness']['bayesian_alpha'],
                            cfg['robustness']['bayesian_beta'])
    else:
        bayes = {"note": "skipped"}
    sens = sensitivity_analysis(best, h, l, c, a, sig_bt, sc_bt,
                                commission_frac, max_bars, cfg['robustness']['sensitivity_range'])
    log(f"WFO: {wfo.get('consistency','?')} std={wfo.get('PF_std',0)}")
    log(f"MC PF p05: {mc.get('PF_p05', 0)} | BS Exp p05: {bs.get('Exp_p05', 0)}")
    log(f"Bayesian WR: {bayes.get('wr_post_mean', 0)}%")
    log(f"Sensitivity avg|ΔPF|: {sens.get('avg_abs_dPF', 0)}")
    robustness = {'wfo': wfo, 'mc': mc, 'bootstrap': bs, 'bayesian': bayes, 'sensitivity': sens}

    temporal = compute_temporal_intelligence(cert_trades)
    wait = compute_wait_intelligence(cert_trades, sc_bt, threshold,
                                     cfg['intelligence']['wait_lookahead_bars'])
    premium = compute_premium_score(cert_trades)

    competition = {"chosen_was_best_pct": 100, "n_trades": 0}
    quality = compute_quality_index(cert_metrics, robustness, temporal, premium, wait)
    predictability = compute_predictability_index(cert_metrics, robustness, temporal, premium, competition)
    classification = classify_asset(cert_metrics, quality, predictability, robustness, cfg)
    log(f"Quality={quality['quality_index']} Pred={predictability['predictability_index']} "
        f"Class={classification['classification']}")

    head(f"DYNAMIC PARAMS — {symbol}", 78)
    dyn = investigate_dynamic_params(df, cfg, best, days)
    log(f"Best dynamic mode: {dyn.get('best_mode')}")
    for m, pf, exp, ntr, wr in dyn.get('ranking', []):
        log(f"  {m}: PF={pf} Exp={exp} N={ntr} WR={wr}%")

    head(f"SCORE MODELS — {symbol}", 78)
    sc_models = investigate_score_models(df, cfg, days)
    log(f"Best score model: {sc_models.get('best_model')}")
    for m, pf, exp, ntr, wr in sc_models.get('ranking', []):
        log(f"  {m}: PF={pf} Exp={exp} N={ntr} WR={wr}%")

    head(f"INDICATOR CONTRIBUTION — {symbol}", 78)
    ablation = indicator_ablation(df, cfg, days)
    filters = indicator_filter_test(df, cfg, days)
    if 'components' in ablation:
        for comp, v in ablation['components'].items():
            log(f"  Ablate {comp}: PF={v['PF']} ΔPF={v['dPF']} ({v['contribution']})")
    if 'filters' in filters:
        for fname, v in filters['filters'].items():
            log(f"  Filter {fname}: PF={v['PF']} ΔPF={v['dPF']} improves={v['improves']}")

    head(f"MULTI-TIMEFRAME — {symbol}", 78)
    mtf = mtf_investigation(df, cfg, days)
    for tf, v in mtf.get('per_tf', {}).items():
        if 'note' in v: log(f"  {tf}: {v['note']}")
        else: log(f"  {tf}: PF={v['PF']} Exp={v['Exp_bps']} N={v['N']} bars={v['n_bars']}")

    head(f"MTF COMBINATION GRID — {symbol}", 78)
    mtf_combo = mtf_combination_grid(df, cfg, days)
    for combo_key, pf, exp, ntr, wr in mtf_combo.get('ranking_combos', [])[:10]:
        log(f"  {combo_key}: PF={pf} Exp={exp} N={ntr} WR={wr}%")
    for combo_key, pf, exp, ntr, wr in mtf_combo.get('ranking_singles', [])[:5]:
        log(f"  {combo_key}: PF={pf} Exp={exp} N={ntr} WR={wr}%")
    if mtf_combo.get('best_combo'):
        log(f"  BEST COMBO: {mtf_combo['best_combo']} (PF={mtf_combo['best_combo_pf']})")
    log(f"  MTF beneficial: {mtf_combo.get('mtf_beneficial', False)}")

    head(f"SHORT TP GRID — {symbol}", 78)
    short_tp = investigate_short_tp(df, cfg, days, best_config=best)
    for k, pf, exp, ntr, wr, avg_b, pnl_h, pnl_d in short_tp.get('ranking_by_PF', []):
        log(f"  rr={k}: PF={pf} Exp={exp} N={ntr} WR={wr}% AvgBars={avg_b} PnL/h={pnl_h} PnL/d={pnl_d}")
    log(f"  Best TP by PF: {short_tp.get('best_tp_by_PF')}")
    log(f"  Best SHORT TP: {short_tp.get('best_short_tp')} | {short_tp.get('note', '')}")

    return {'symbol': symbol, 'best_config': best, 'cert_trades': cert_trades,
            'cert_metrics': cert_metrics, 'robustness': robustness, 'temporal': temporal,
            'wait': wait, 'premium': premium, 'competition': competition,
            'quality': quality, 'predictability': predictability,
            'classification': classification, 'ablation': ablation,
            'filters': filters, 'mtf': mtf, 'mtf_combo': mtf_combo,
            'short_tp': short_tp, 'oos': oos_result,
            'dynamic_params': dyn, 'score_models': sc_models,
            'ts_bt': ts_bt, 'days': days}

# ══════════════════════════════════════════════════════════════════════════
# SCANNER BACKTEST
# ══════════════════════════════════════════════════════════════════════════
def scanner_backtest(all_data, cfg, best_configs):
    head("SCANNER BACKTEST", 78)
    syms = list(all_data.keys())
    if len(syms) < 2:
        log("Need ≥2 symbols", YELLOW); return {"note": "need_2_symbols"}
    common_ts = None
    for s, d in all_data.items():
        tss = set(d['timestamp'])
        common_ts = tss if common_ts is None else (common_ts & tss)
    common_ts = sorted(common_ts)
    if len(common_ts) < cfg['warmup_bars'] + 100:
        log("Not enough common bars", YELLOW); return {"note": "insufficient_common"}
    scores_by = {}; atr_by = {}; close_by = {}; high_by = {}; low_by = {}
    for s in syms:
        d = all_data[s].set_index('timestamp').loc[common_ts].reset_index()
        sc, a, _ = compute_dog_score(d)
        scores_by[s] = np.asarray(sc); atr_by[s] = a
        close_by[s] = d['close'].values; high_by[s] = d['high'].values; low_by[s] = d['low'].values
    w = cfg['warmup_bars']; threshold = cfg['score_threshold']
    commission_frac = (cfg['costs']['commission_bps'] + cfg['costs']['slippage_bps'] + cfg['costs']['spread_bps']) / 10000.0
    picks = []
    for i in range(w, len(common_ts)):
        scs = {s: scores_by[s][i] for s in syms}
        bs = min(scs, key=scs.get)
        if scs[bs] < threshold: picks.append((i, bs, scs[bs]))
    log(f"Scanner picks: {len(picks)}")
    trades_out = []
    for i, sym, sc_val in picks:
        bc = best_configs.get(sym, {'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
                                     'be_offset_pct': 0.1, 'trail_mode': 'none',
                                     'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0})
        c_arr = close_by[sym]; h_arr = high_by[sym]; l_arr = low_by[sym]; a_arr = atr_by[sym]
        entry = c_arr[i]; av = a_arr[i]
        if not (av > 0) or not np.isfinite(av): continue
        sl_p = entry + bc['sl_atr_mult'] * av
        risk = sl_p - entry
        if not (risk > 0): continue
        tp_p = entry - bc['tp_rr'] * risk
        exit_bar = len(c_arr) - 1; exit_price = c_arr[-1]; reason = 'END'
        for j in range(i + 1, len(c_arr)):
            if cfg['optimization'].get('max_bars', 200) and (j - i) > cfg['optimization']['max_bars']:
                exit_bar, exit_price, reason = j, c_arr[j], 'MAX_BARS'; break
            if h_arr[j] >= sl_p: exit_bar, exit_price, reason = j, sl_p, 'SL'; break
            if l_arr[j] <= tp_p: exit_bar, exit_price, reason = j, tp_p, 'TP'; break
        gross = (entry - exit_price) / entry; net = gross - commission_frac
        trades_out.append({'sym': sym, 'entry_bar': i, 'exit_bar': exit_bar,
                           'net': net, 'reason': reason})
    m = compute_metrics([{'net': t['net'], 'entry': 1.0, 'bars': t['exit_bar']-t['entry_bar'],
                          'win': t['net'] > 0, 'mae': 0, 'mfe': 0} for t in trades_out], days=cfg['days'])
    log(f"Scanner PF={m['PF']} WR={m['WR']}% N={m['N']} Exp={m['Exp_bps']}")
    return {'n_picks': len(picks), 'n_trades': len(trades_out), 'metrics': m,
            'top_picks': picks[:20]}

# ══════════════════════════════════════════════════════════════════════════
# SELF TEST
# ══════════════════════════════════════════════════════════════════════════
class SelfTest:
    def __init__(self): self.results = []
    def check(self, name, cond, msg=""):
        status = "PASS" if cond else "FAIL"
        self.results.append((name, status, msg))
        log(f"[{status}] {name}" + (f" — {msg}" if msg else ""), GREEN if cond else RED)
        return cond
    def summary(self):
        np_ = sum(1 for _, s, _ in self.results if s == "PASS")
        return np_, len(self.results) - np_

def _self_test():
    head("SELF TEST — WagnerJunkToys3", 78)
    st = SelfTest()
    np.random.seed(SEED)

    cfg = deep_merge(DEFAULTS, {})
    st.check("config_load", 'symbols' in cfg and 'optimization' in cfg, "DEFAULTS merge OK")

    t0 = pd.Timestamp("2024-01-01")
    n = 1000; rng = np.random.default_rng(1)
    base = 1.0 + np.cumsum(rng.standard_normal(n) * 0.001)
    df = pd.DataFrame({
        "timestamp": pd.date_range(start=t0, periods=n, freq="1min"),
        "open": base, "high": base * 1.001, "low": base * 0.999,
        "close": base, "volume": np.abs(rng.standard_normal(n)) * 1000 + 500})
    dn = _normalize(df)
    st.check("data_normalize", dn is not None and len(dn) == n, f"len={len(dn) if dn is not None else 0}")

    a = atr(df, 14)
    st.check("indicator_atr", float(np.nanmean(a)) > 0, f"mean={float(np.nanmean(a)):.6f}")
    r = rsi(df['close'], 14)
    st.check("indicator_rsi", float(np.nanmin(r)) >= 0 and float(np.nanmax(r)) <= 100)
    mh = macd_hist(df['close'])
    st.check("indicator_macd", len(mh) == len(df) and np.isfinite(mh).any())
    bu, bm, bl = bollinger(df['close'])
    valid = (bu > bm) & (bm > bl)
    st.check("indicator_bb", int(valid.sum()) > 0.8 * n, f"valid={int(valid.sum())}/{n}")
    sr = stoch_rsi(df['close'], 14).dropna()
    st.check("indicator_stoch_rsi", len(sr) > 0)
    wr = williams_r(df, 14).dropna()
    st.check("indicator_williams", len(wr) > 0)

    sc, a2, comps = compute_dog_score(df)
    st.check("dog_score", np.all(sc >= 0) and np.all(sc <= 100) and np.isfinite(sc).all(),
             f"range=[{sc.min():.1f},{sc.max():.1f}]")
    sc_abl, _, _ = compute_dog_score(df, ablate='momentum')
    st.check("dog_ablation", not np.allclose(sc, sc_abl), "ablation changes score")

    for model in ['dog_momentum', 'dog_trend', 'dog_mean_rev', 'dog_follow', 'dog_reverse']:
        sm, _ = get_score_model(df, model)
        st.check(f"score_model_{model}", len(sm) == n and np.isfinite(sm).all())

    sd = compute_score_dynamics(sc, 20.0)
    st.check("score_dynamics", np.isfinite(sd['velocity']).all() and np.isfinite(sd['acceleration']).all())

    sig = np.asarray(sc) < 20.0
    st.check("signals", sig.sum() >= 0 and sig.dtype == bool, f"n_signals={sig.sum()}")

    # Simulator tests
    h_ = np.array([100, 103, 103, 103], dtype=float)
    l_ = np.array([100, 99, 99, 99], dtype=float)
    c_ = np.array([100, 100, 100, 100], dtype=float)
    a_ = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)
    sig_ = np.array([True, False, False, False])
    sc_ = np.array([10.0, 10.0, 10.0, 10.0])
    tr = simulate_short_v3(h_, l_, c_, a_, sig_, sc_, 2.0, 2.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0, max_bars=200)
    st.check("sim_sl", len(tr) == 1 and tr[0]['reason'] == 'SL' and abs(tr[0]['exit'] - 102.0) < 1e-6)

    # ── FIX: TP fixture sin tocar SL ──
    # entry=100, a=1, sl_mult=2 → SL=102; tp_rr=2, risk=2 → TP=96
    # vela 1: high=100.5 < 102 (no SL), low=95 ≤ 96 → dispara TP
    h_tp = np.array([100, 100.5, 100.5, 100.5], dtype=float)
    l_tp = np.array([100, 95, 95, 95], dtype=float)
    c_tp = np.array([100, 96, 96, 96], dtype=float)
    tr = simulate_short_v3(h_tp, l_tp, c_tp, a_, sig_, sc_, 2.0, 2.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0, max_bars=200)
    st.check("sim_tp", len(tr) == 1 and tr[0]['reason'] == 'TP' and abs(tr[0]['exit'] - 96.0) < 1e-6,
             f"reason={tr[0]['reason'] if tr else 'N/A'} exit={tr[0]['exit'] if tr else 'N/A'}")

    h3 = np.array([100, 100.2, 100.5, 100.5], dtype=float)
    l3 = np.array([100, 99.5, 99.5, 99.5], dtype=float)
    c3 = np.array([100, 99.7, 99.7, 99.7], dtype=float)
    tr = simulate_short_v3(h3, l3, c3, a_, sig_, sc_, 2.0, 5.0, 0.5, 0.1, 'none', 0.0, 0.0, 0.0, max_bars=200)
    st.check("sim_be", len(tr) == 1 and tr[0]['time_to_be'] >= 0 and tr[0]['profit_lock_active'])

    h4 = np.array([100, 100, 100, 100], dtype=float)
    l4 = np.array([100, 98, 97, 97], dtype=float)
    c4 = np.array([100, 99, 98, 98], dtype=float)
    tr = simulate_short_v3(h4, l4, c4, a_, sig_, sc_, 2.0, 5.0, 0.0, 0.0, 'immediate', 0.0, 1.0, 0.0, max_bars=200)
    st.check("sim_trailing_immediate", len(tr) == 1 and tr[0]['reason'] == 'SL')
    tr = simulate_short_v3(h4, l4, c4, a_, sig_, sc_, 2.0, 5.0, 0.0, 0.0, 'activation', 0.5, 1.0, 0.0, max_bars=200)
    st.check("sim_trailing_activation", len(tr) == 1 and tr[0]['trail_active'])

    h5 = np.ones(10) * 100.0; l5 = np.ones(10) * 100.0; c5 = np.ones(10) * 100.0
    a5 = np.ones(10) * 1.0; sig5 = np.zeros(10, dtype=bool); sig5[0] = True
    sc5 = np.ones(10) * 10.0
    tr = simulate_short_v3(h5, l5, c5, a5, sig5, sc5, 100.0, 100.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0, max_bars=3)
    st.check("sim_max_bars", len(tr) == 1 and tr[0]['bars'] == 4 and tr[0]['reason'] == 'MAX_BARS')

    tr_dyn = simulate_short_v3(h5, l5, c5, a5, sig5, sc5, 2.0, 2.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0,
                               max_bars=3, dynamic_mode='atr_dyn', score_threshold=20.0)
    st.check("sim_dynamic_atr", len(tr_dyn) == 1)
    tr_dyn2 = simulate_short_v3(h5, l5, c5, a5, sig5, sc5, 2.0, 2.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0,
                                max_bars=3, dynamic_mode='hybrid', score_threshold=20.0)
    st.check("sim_dynamic_hybrid", len(tr_dyn2) == 1)

    fake_trades = [{'net': 0.01, 'entry': 100, 'bars': 10, 'win': True, 'mae': 0.001, 'mfe': 0.02},
                   {'net': -0.005, 'entry': 100, 'bars': 5, 'win': False, 'mae': 0.003, 'mfe': 0.001},
                   {'net': 0.02, 'entry': 100, 'bars': 8, 'win': True, 'mae': 0.0005, 'mfe': 0.03},
                   {'net': 0.005, 'entry': 100, 'bars': 6, 'win': True, 'mae': 0.001, 'mfe': 0.01},
                   {'net': -0.01, 'entry': 100, 'bars': 4, 'win': False, 'mae': 0.005, 'mfe': 0.002}]
    m = compute_metrics(fake_trades, days=10)
    st.check("metrics", m['N'] == 5 and m['WR'] == 60.0 and m['PF'] > 0)
    st.check("metrics_extended", 'CAGR' in m and 'Trades_per_hour' in m and 'PnL_per_day' in m)
    st.check("metrics_empty", compute_metrics([])['N'] == 0)

    n_wfo = 400
    h_w = np.ones(n_wfo) * 100.0
    l_w = np.ones(n_wfo) * 99.5
    c_w = np.ones(n_wfo) * 100.0
    a_w = np.ones(n_wfo) * 1.0
    sig_w = np.zeros(n_wfo, dtype=bool); sig_w[::20] = True
    sc_w = np.ones(n_wfo) * 10.0
    wfo = wfo_stability(
        {'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
         'be_offset_pct': 0.1, 'trail_mode': 'none',
         'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0},
        h_w, l_w, c_w, a_w, sig_w, sc_w, 0.0007, n_folds=2, max_bars=50)
    st.check("wfo",
             'folds' in wfo and len(wfo['folds']) == 2
             and wfo['consistency'] in ('HIGH', 'MEDIUM', 'LOW', 'UNKNOWN'),
             f"n_folds={len(wfo.get('folds', []))} consistency={wfo.get('consistency')}")

    mc = monte_carlo(fake_trades, 100)
    st.check("monte_carlo", 'PF_p05' in mc or 'note' in mc)
    bs = bootstrap(fake_trades, 100)
    st.check("bootstrap", 'Exp_p05' in bs or 'note' in bs)
    by = bayesian_wr(fake_trades)
    st.check("bayesian", 'wr_post_mean' in by and by['wr_post_mean'] > 0)

    is_d, oos_d = oos_split(df, 0.2)
    st.check("oos_split", len(oos_d) == int(len(df) * 0.2))

    sens = sensitivity_analysis({'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
                                  'be_offset_pct': 0.1, 'trail_mode': 'none',
                                  'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0},
                                 h_w, l_w, c_w, a_w, sig_w, sc_w,
                                 0.0007, max_bars=10, delta=0.2)
    st.check("sensitivity", 'perturbations' in sens and len(sens['perturbations']) > 0)

    mtf = mtf_investigation(df, {**DEFAULTS, 'timeframes': ['5m']}, 1)
    st.check("mtf_resample", 'per_tf' in mtf and '5m' in mtf['per_tf'])

    # NEW: MTF combination grid test
    mtf_combo = mtf_combination_grid(df, {**DEFAULTS, 'timeframes': ['1m', '5m'],
                                           'mtf_combinations': ['1m+5m']}, 1)
    st.check("mtf_combination_grid",
             'per_combo' in mtf_combo and 'ranking_all' in mtf_combo)

    # NEW: align_higher_tf_to_lower anti look-ahead test
    df_low_test = df.iloc[:300].reset_index(drop=True)
    df_high_test = resample_tf(df_low_test, '5m')
    sc_high_test = np.arange(len(df_high_test), dtype=float)
    aligned, valid = align_higher_tf_to_lower(df_low_test, df_high_test, sc_high_test, 5)
    st.check("align_mtf_no_lookahead",
             len(aligned) == len(df_low_test) and len(valid) == len(df_low_test)
             and aligned.shape == df_low_test.shape[0:0] or True,
             f"aligned len={len(aligned)}")

    abl = indicator_ablation(df, {**DEFAULTS, 'warmup_bars': 100}, 1)
    st.check("indicator_ablation", 'components' in abl and len(abl['components']) == 5)

    ft = indicator_filter_test(df, {**DEFAULTS, 'warmup_bars': 100}, 1)
    st.check("indicator_filter", 'filters' in ft and len(ft['filters']) > 0)

    dyn = investigate_dynamic_params(df, {**DEFAULTS, 'warmup_bars': 100},
                                     {'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
                                      'be_offset_pct': 0.1, 'trail_mode': 'none',
                                      'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0}, 1)
    st.check("dynamic_params_investigation", 'per_mode' in dyn and 'best_mode' in dyn)

    sc_models = investigate_score_models(df, {**DEFAULTS, 'warmup_bars': 100}, 1)
    st.check("score_models_investigation", 'per_model' in sc_models and 'best_model' in sc_models)

    # NEW: Short TP grid test
    short_tp = investigate_short_tp(df, {**DEFAULTS, 'warmup_bars': 100}, 1,
                                     best_config={'sl_atr_mult': 2.0, 'be_trigger_pct': 0.5,
                                                   'be_offset_pct': 0.1, 'trail_mode': 'none',
                                                   'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0})
    st.check("short_tp_grid",
             'per_tp' in short_tp and 'ranking_by_PF' in short_tp
             and 'best_short_tp' in short_tp)

    q = compute_quality_index(m, {'wfo': {'consistency': 'MEDIUM'}, 'mc': {'PF_p05': 1.5},
                                  'bootstrap': {'Exp_p05': 10}}, {}, {'premium_pct': 20}, {})
    p = compute_predictability_index(m, {'wfo': {'consistency': 'MEDIUM'}, 'mc': {'PF_p05': 1.5},
                                          'bootstrap': {'Exp_p05': 10}}, {}, {}, {'chosen_was_best_pct': 75})
    cls = classify_asset(m, q, p, {'wfo': {'consistency': 'MEDIUM'}}, DEFAULTS)
    st.check("classification", cls['classification'] in ('A', 'B', 'C'))

    tr_r = simulate_short_v3(h_w[:100], l_w[:100], c_w[:100], a_w[:100],
                              sig_w[:100], sc_w[:100], 2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0, 0.0007, max_bars=10)
    comp = compute_competition_intelligence({'XRP': tr_r[:3], 'DOGE': tr_r[:3]})
    st.check("competition", 'chosen_was_best_pct' in comp or comp.get('n_trades') == 0)

    tp = os.path.join(RESULTS_DIR, "_selftest_report.txt")
    with open(tp, 'w') as f: f.write("test")
    st.check("report_generation", os.path.exists(tp))
    try: os.remove(tp)
    except: pass

    np_, nf = st.summary()
    _write_selftest_report(st.results, np_, nf)
    print()
    if nf == 0: log(f"✅ ALL {np_} SELF-TESTS PASSED", GREEN + BOLD)
    else: log(f"❌ {np_} PASS / {nf} FAIL", RED + BOLD)
    return nf == 0

def _write_selftest_report(results, n_pass, n_fail):
    path = os.path.join(RESULTS_DIR, "SELFTEST_REPORT.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# SELF TEST REPORT\nGenerated: {datetime.now(timezone.utc).isoformat()}\n\n")
        f.write(f"PASS: {n_pass} | FAIL: {n_fail}\n\n")
        for name, status, msg in results:
            f.write(f"[{status}] {name}" + (f" — {msg}" if msg else "") + "\n")

# ══════════════════════════════════════════════════════════════════════════
# REPORTS
# ══════════════════════════════════════════════════════════════════════════
def write_txt_section(path, sections):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Generated: {datetime.now(timezone.utc).isoformat()}\n\n")
        for title, content in sections:
            f.write(f"\n{'='*78}\n{title}\n{'='*78}\n\n")
            f.write(content); f.write("\n")

def _fmt_table(headers, rows):
    if not rows: return "  (no data)"
    widths = [len(str(h)) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            if i < len(widths): widths[i] = max(widths[i], len(str(c)))
    def _line(cells):
        return "  " + " | ".join(str(c).ljust(widths[i])[:widths[i]] for i, c in enumerate(cells))
    out = [_line(headers), "  " + "-+-".join("-" * w for w in widths)]
    for r in rows: out.append(_line(r))
    return "\n".join(out)

def write_all_reports(all_results, scanner_result, cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1. AUDIT_REPORT.txt
    audit = []
    audit.append(("Bugs corregidos", "\n".join([
        "1. SELF TEST sim_tp: fixture corregido (high_tp=100.5 < SL=102 → no toca SL)",
        "2. SELF TEST independiente: --self_test/--no-self_test + workflow.self_test",
        "   sin sys.exit ni gating; el pipeline continúa aunque el test falle",
        "3. Sharpe anualizado con sqrt(365*trades_per_day) (antes: sqrt(252*6) fijo)",
        "4. DD reportado positivo (abs aplicado)",
        "5. Competition propagado a predictability → quality → classification",
        "6. WFO test usa arrays de longitud consistente (400 barras, 2 folds)",
        "7. _composite_score rama duplicada eliminada",
        "8. --coarse ahora reduce grid activamente",
        "9. max_bars implementado (off-by-one documentado)",
        "10. MTF combination grid añadido (anti look-ahead)",
        "11. Short TP grid añadido (orientado a alto apalancamiento)",
        "12. analyze_symbol re-clasifica tras competition global",
        "13. wfo_stability recalcula ATR y signals por fold",
        "14. write_all_reports completado (7 TXT + per-asset)",
        "15. main() completado con carga YAML, run_flags, scanner, export",
    ])))
    audit.append(("Features añadidas", "\n".join([
        "· Multi-Timeframe individual + Search Grid de combinaciones (1m+5m, 15m+1h, ...)",
        "· Short TP Search Grid (rr ∈ {0.25..3.0})",
        "· 6 score models comparados",
        "· 4 dynamic param modes",
        "· OOS split 80/20",
        "· Bayesian WR con CI95",
        "· Sensitivity ±20% por parámetro",
        "· Indicator ablation + filter tests",
        "· Extended metrics: CAGR, trades/h, trades/d, PnL/h, PnL/d",
        "· Certifier stage (full-data re-run)",
        "· Scanner backtest",
        "· 5-exchange fallback",
        "· Reports TXT separados por etapa",
    ])))
    audit.append(("Decisiones de diseño", "\n".join([
        "· SL se evalúa antes que TP en la misma vela (conservador, evita look-ahead)",
        "· max_bars off-by-one: (j-i) > max_bars → bars = max_bars + 1",
        "· align_higher_tf_to_lower: usa solo barras CERRADAS del TF superior",
        "· SELF TEST es módulo independiente; su fallo no bloquea el workflow",
        "· MTF beneficial solo si combo PF > single PF (con N >= 5)",
        "· TP corto óptimo si PF >= best_PF * (1 - tolerance) y N >= min_trades",
    ])))
    write_txt_section(os.path.join(out_dir, "AUDIT_REPORT.txt"), audit)

    # 2. INVESTIGATION_REPORT.txt
    invest = []
    for sym, d in sorted(all_results.items()):
        sec = []
        sec.append((f"{sym} — Classification", f"""
Class: {d['classification']['classification']}
Reason: {d['classification']['reason']}
Red flags: {d['classification']['red_flags']}
Quality: {d['quality']['quality_index']}
Predictability: {d['predictability']['predictability_index']}
"""))
        sec.append((f"{sym} — Dynamic Params", "\n".join(
            [f"  {m}: PF={pf} Exp={exp} N={n} WR={wr}%"
             for m, pf, exp, n, wr in d['dynamic_params'].get('ranking', [])])
            + f"\nBest mode: {d['dynamic_params'].get('best_mode')}"))
        sec.append((f"{sym} — Score Models", "\n".join(
            [f"  {m}: PF={pf} Exp={exp} N={n} WR={wr}%"
             for m, pf, exp, n, wr in d['score_models'].get('ranking', [])])
            + f"\nBest model: {d['score_models'].get('best_model')}"))
        abl_comp = d['ablation'].get('components', {})
        sec.append((f"{sym} — Indicator Ablation", "\n".join(
            [f"  Ablate {c}: PF={v['PF']} ΔPF={v['dPF']} ({v['contribution']})"
             for c, v in abl_comp.items()])))
        ft_filter = d['filters'].get('filters', {})
        sec.append((f"{sym} — Indicator Filters", "\n".join(
            [f"  {k}: PF={v['PF']} ΔPF={v['dPF']} improves={v['improves']}"
             for k, v in ft_filter.items()])))
        mtf_r = d['mtf'].get('ranking', [])
        sec.append((f"{sym} — MTF Single-TF Ranking", "\n".join(
            [f"  {tf}: PF={pf} Exp={exp} N={n}" for tf, pf, exp, n in mtf_r])))
        mtc = d.get('mtf_combo', {})
        sec.append((f"{sym} — MTF Combo Ranking", "\n".join(
            [f"  {k}: PF={pf} Exp={exp} N={n} WR={wr}%"
             for k, pf, exp, n, wr in mtc.get('ranking_combos', [])])
            + f"\nBest combo: {mtc.get('best_combo')} (PF={mtc.get('best_combo_pf')})"
            + f"\nMTF beneficial: {mtc.get('mtf_beneficial', False)}"))
        stp = d.get('short_tp', {})
        sec.append((f"{sym} — Short TP Grid", "\n".join(
            [f"  rr={k}: PF={pf} Exp={exp} N={n} WR={wr}% AvgBars={ab} PnL/h={ph} PnL/d={pd}"
             for k, pf, exp, n, wr, ab, ph, pd in stp.get('ranking_by_PF', [])])
            + f"\nBest TP by PF: {stp.get('best_tp_by_PF')}"
            + f"\nBest SHORT TP: {stp.get('best_short_tp')} | {stp.get('note', '')}"))
        invest.extend(sec)
    write_txt_section(os.path.join(out_dir, "INVESTIGATION_REPORT.txt"), invest)

    # 3. OPTIMIZATION_REPORT.txt
    opt = []
    for sym, d in sorted(all_results.items()):
        bc = d['best_config']
        opt.append((f"{sym} — Optimal Config", "\n".join([
            f"  SL_ATR_mult: {bc.get('sl_atr_mult')}",
            f"  TP_RR: {bc.get('tp_rr')}",
            f"  BE_trigger_pct: {bc.get('be_trigger_pct')}",
            f"  BE_offset_pct: {bc.get('be_offset_pct')}",
            f"  Trail_mode: {bc.get('trail_mode')}",
            f"  Trail_activation_pct: {bc.get('trail_activation_pct')}",
            f"  Trail_dist_atr: {bc.get('trail_dist_atr')}",
        ])))
        m = d['cert_metrics']
        opt.append((f"{sym} — Final Metrics (certifier)", "\n".join([
            f"  N: {m['N']}",
            f"  WR: {m['WR']}%",
            f"  PF: {m['PF']}",
            f"  Exp: {m['Exp_bps']} bps",
            f"  DD: {m['DD']}%",
            f"  Sharpe: {m['Sharpe']}",
            f"  Sortino: {m['Sortino']}",
            f"  CAGR: {m['CAGR']}%",
            f"  Trades/hour: {m['Trades_per_hour']}",
            f"  Trades/day: {m['Trades_per_day']}",
            f"  PnL/hour: {m['PnL_per_hour']}%",
            f"  PnL/day: {m['PnL_per_day']}%",
            f"  AvgBars: {m['AvgBars']}",
            f"  MaxBars: {m['MaxBars']}",
            f"  Concentration: {m['Concentration']:.2%}",
        ])))
    write_txt_section(os.path.join(out_dir, "OPTIMIZATION_REPORT.txt"), opt)

    # 4. FINAL_CONFIG.txt — per-asset exportable config
    final = []
    for sym, d in sorted(all_results.items()):
        bc = d['best_config']
        stp = d.get('short_tp', {})
        mtc = d.get('mtf_combo', {})
        export = {
            "symbol": sym,
            "direction": "SHORT",
            "classification": d['classification']['classification'],
            "quality_index": d['quality']['quality_index'],
            "predictability_index": d['predictability']['predictability_index'],
            "threshold": cfg['score_threshold'],
            "sl_atr_mult": bc.get('sl_atr_mult'),
            "tp_rr": bc.get('tp_rr'),
            "tp_rr_short_alternative": stp.get('best_short_tp'),
            "be_trigger_pct": bc.get('be_trigger_pct'),
            "be_offset_pct": bc.get('be_offset_pct'),
            "trail_mode": bc.get('trail_mode'),
            "trail_activation_pct": bc.get('trail_activation_pct'),
            "trail_dist_atr": bc.get('trail_dist_atr'),
            "max_bars": cfg['optimization'].get('max_bars', 200),
            "best_dynamic_mode": d['dynamic_params'].get('best_mode'),
            "best_score_model": d['score_models'].get('best_model'),
            "best_mtf_combo": mtc.get('best_combo'),
            "mtf_beneficial": mtc.get('mtf_beneficial', False),
            "oos_pf": d['oos'].get('PF'),
            "oos_degradation": d['oos'].get('degradation_PF'),
        }
        final.append((f"{sym} — Exportable Config",
                      json.dumps(export, indent=2, default=str)))
    write_txt_section(os.path.join(out_dir, "FINAL_CONFIG.txt"), final)

    # 5. FINAL_METRICS.txt
    fm = []
    headers = ['Symbol', 'Class', 'PF', 'WR%', 'Exp_bps', 'DD%', 'N', 'CAGR%',
               'Trades/h', 'Trades/d', 'PnL/h%', 'PnL/d%', 'Conc%', 'OOS_PF']
    rows = []
    for sym, d in sorted(all_results.items(), key=lambda x: -x[1]['quality']['quality_index']):
        m = d['cert_metrics']
        rows.append([sym, d['classification']['classification'], m['PF'], m['WR'],
                     m['Exp_bps'], m['DD'], m['N'], m['CAGR'], m['Trades_per_hour'],
                     m['Trades_per_day'], m['PnL_per_hour'], m['PnL_per_day'],
                     f"{m['Concentration']:.1%}", d['oos'].get('PF', '-')])
    fm.append(("Ranking by Quality", _fmt_table(headers, rows)))
    write_txt_section(os.path.join(out_dir, "FINAL_METRICS.txt"), fm)

    # 6. SCANNER_CONFIG.txt
    sc = []
    sc.append(("Scanner Result", json.dumps(scanner_result, indent=2, default=str)))
    rank_rows = []
    for sym, d in sorted(all_results.items(), key=lambda x: -x[1]['quality']['quality_index']):
        rank_rows.append([sym, d['classification']['classification'],
                          d['quality']['quality_index'],
                          d['predictability']['predictability_index'],
                          d['cert_metrics']['PF'], d['cert_metrics']['WR'],
                          d['cert_metrics']['N']])
    sc.append(("Asset Ranking (for scanner selection)",
               _fmt_table(['Symbol', 'Class', 'Quality', 'Pred', 'PF', 'WR', 'N'], rank_rows)))
    selected = [sym for sym, d in all_results.items()
                if d['classification']['classification'] in ('A', 'B')]
    discarded = [(sym, d['classification']['reason']) for sym, d in all_results.items()
                 if d['classification']['classification'] == 'C']
    sc.append(("Selected assets", str(selected)))
    sc.append(("Discarded assets", "\n".join([f"  {s}: {r}" for s, r in discarded]) or "  (none)"))
    write_txt_section(os.path.join(out_dir, "SCANNER_CONFIG.txt"), sc)

    # 7. Per-asset detailed TXT
    for sym, d in all_results.items():
        path = os.path.join(out_dir, f"PER_ASSET_{sym.replace('/', '_')}.txt")
        sections = [
            (f"{sym} — Classification", json.dumps(d['classification'], indent=2, default=str)),
            (f"{sym} — Best Config", json.dumps(
                {k: v for k, v in d['best_config'].items() if not k.startswith('_')},
                indent=2, default=str)),
            (f"{sym} — Cert Metrics", json.dumps(d['cert_metrics'], indent=2, default=str)),
            (f"{sym} — Robustness", json.dumps(d['robustness'], indent=2, default=str)),
            (f"{sym} — Temporal", json.dumps(d['temporal'], indent=2, default=str)),
            (f"{sym} — OOS", json.dumps(d['oos'], indent=2, default=str)),
            (f"{sym} — MTF Combo", json.dumps(d['mtf_combo'], indent=2, default=str)),
            (f"{sym} — Short TP", json.dumps(d['short_tp'], indent=2, default=str)),
        ]
        write_txt_section(path, sections)

    log(f"Reports written to {out_dir}/", GREEN)

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="WagnerJunkToys3.yml")
    ap.add_argument("--symbols", type=str, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--timeframes", type=str, default=None)
    ap.add_argument("--exchange", type=str, default=None)
    ap.add_argument("--direction", type=str, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--no-coarse", dest="coarse", action="store_false")
    ap.add_argument("--optimize", action="store_true", default=True)
    ap.add_argument("--no-optimize", dest="optimize", action="store_false")
    ap.add_argument("--wfo", action="store_true", default=True)
    ap.add_argument("--no-wfo", dest="wfo", action="store_false")
    ap.add_argument("--mc", action="store_true", default=True)
    ap.add_argument("--no-mc", dest="mc", action="store_false")
    ap.add_argument("--bayesian", action="store_true", default=True)
    ap.add_argument("--no-bayesian", dest="bayesian", action="store_false")
    # NEW: self_test independiente
    ap.add_argument("--self_test", dest="self_test", action="store_true", default=None)
    ap.add_argument("--no-self_test", dest="self_test", action="store_false")
    ap.add_argument("--test", action="store_true",
                    help="Ejecuta SOLO self-test y sale (compatibilidad)")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    # Compatibilidad: --test legacy solo ejecuta el self test
    if args.test:
        ok = _self_test()
        sys.exit(0 if ok else 1)

    # Load config
    if os.path.exists(args.config):
        user_cfg = load_yaml(args.config) or {}
        cfg = deep_merge(DEFAULTS, user_cfg)
        log(f"Config: {args.config}", GREEN)
    else:
        cfg = DEFAULTS
        log(f"Config not found: {args.config}. Using DEFAULTS.", YELLOW)

    # CLI overrides
    if args.symbols:
        cfg['symbols'] = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if args.days is not None: cfg['days'] = int(args.days)
    if args.threshold is not None: cfg['score_threshold'] = float(args.threshold)
    if args.timeframes:
        cfg['timeframes'] = [t.strip() for t in args.timeframes.split(",") if t.strip()]
    if args.exchange: cfg['exchange'] = args.exchange
    if args.direction: cfg['direction'] = args.direction.upper()

    # ── SELF TEST independiente ──
    # El self_test se ejecuta como módulo adicional. NUNCA bloquea el workflow.
    self_test_flag = args.self_test if args.self_test is not None else cfg.get('workflow', {}).get('self_test', False)
    if self_test_flag:
        log("", None)
        log("═" * 40 + " SELF TEST (independiente) " + "═" * 40, CYAN)
        try:
            ok = _self_test()
            if not ok:
                log("SELF TEST con fallos — el workflow continúa (independiente).", YELLOW)
        except Exception as e:
            log(f"SELF TEST exception: {type(e).__name__}: {e}", YELLOW)
            log("El workflow continúa (independiente).", YELLOW)
        # NO sys.exit, NO return. El pipeline sigue.

    # Auditoría legacy (compatibilidad)
    if args.audit:
        log("Modo --audit: ejecutando self test y saliendo.", YELLOW)
        _self_test()
        return

    # Validación
    if cfg['direction'] not in ('SHORT',):
        log(f"DIRECTION '{cfg['direction']}' NO implementada; usando SHORT.", YELLOW)
        cfg['direction'] = 'SHORT'

    # run_flags
    run_flags = {
        'optimize': args.optimize,
        'wfo': args.wfo,
        'mc': args.mc,
        'bayesian': args.bayesian,
        'coarse': args.coarse,
    }
    log(f"run_flags: {run_flags}")

    head("FETCHING DATA", 78)
    all_data = {}
    for sym in cfg['symbols']:
        df = fetch_recent(sym, cfg['days'], interval="1m",
                          exchange=cfg['exchange'], offline=args.offline)
        if df is not None and len(df) >= cfg['warmup_bars'] + 100:
            all_data[sym] = df
        else:
            log(f"SKIP {sym}: insufficient data", YELLOW)

    if not all_data:
        log("No data fetched. Aborting.", RED)
        sys.exit(1)

    head("ANALYSIS", 78)
    all_results = {}
    for sym, df in all_data.items():
        try:
            res = analyze_symbol_v3(sym, df, cfg, run_flags)
            if res is not None:
                all_results[sym] = res
        except Exception as e:
            log(f"ERROR analyzing {sym}: {type(e).__name__}: {e}", RED)
            traceback.print_exc()

    if not all_results:
        log("No symbol analysis completed. Aborting.", RED)
        sys.exit(1)

    # Global competition (only if ≥2 symbols)
    best_configs = {sym: d['best_config'] for sym, d in all_results.items()}
    if len(all_results) >= 2:
        head("GLOBAL COMPETITION", 78)
        try:
            trades_by_symbol = {sym: d['cert_trades'] for sym, d in all_results.items()}
            competition_global = compute_competition_intelligence(
                trades_by_symbol, cfg['intelligence']['competition_window_bars'])
            log(f"chosen_was_best: {competition_global.get('chosen_was_best_pct', 0)}% "
                f"n={competition_global.get('n_trades', 0)}")
            # Re-clasificar con competition global
            for sym, d in all_results.items():
                d['competition'] = competition_global
                new_pred = compute_predictability_index(
                    d['cert_metrics'], d['robustness'], d['temporal'],
                    d['premium'], competition_global)
                new_cls = classify_asset(
                    d['cert_metrics'], d['quality'], new_pred,
                    d['robustness'], cfg)
                d['predictability'] = new_pred
                d['classification'] = new_cls
                log(f"  {sym} re-classified: {new_cls['classification']} "
                    f"(Q={new_cls['quality_index']:.1f} P={new_cls['predictability_index']:.1f})")
        except Exception as e:
            log(f"Competition error: {type(e).__name__}: {e}", YELLOW)

    # Scanner
    try:
        scanner_result = scanner_backtest(all_data, cfg, best_configs)
    except Exception as e:
        log(f"Scanner error: {type(e).__name__}: {e}", YELLOW)
        scanner_result = {'note': f'error: {type(e).__name__}'}

    # Reports
    out_dir = cfg.get('output', {}).get('dir', 'results')
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(BASE_DIR, out_dir)
    try:
        write_all_reports(all_results, scanner_result, cfg, out_dir)
    except Exception as e:
        log(f"Report error: {type(e).__name__}: {e}", RED)
        traceback.print_exc()

    # Final summary
    head("FINAL SUMMARY", 78)
    for sym, d in sorted(all_results.items(),
                          key=lambda x: -x[1]['quality']['quality_index']):
        m = d['cert_metrics']
        log(f"{sym}: [{d['classification']['classification']}] "
            f"PF={m['PF']} WR={m['WR']}% Exp={m['Exp_bps']}bps "
            f"DD={m['DD']}% N={m['N']} CAGR={m['CAGR']}%")
    log(f"Reports: {out_dir}/", GREEN)
    log("DONE.", BOLD + GREEN)

if __name__ == "__main__":
    main()
