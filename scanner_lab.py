#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_lab.py — Laboratorio de descubrimiento del Scanner de Producción.

Se apoya en WagnerJunkToys4.py (NO lo modifica):
  · fetch_recent, compute_dog_score, simulate_short_v3, compute_metrics
  · monte_carlo, bootstrap, resample_tf, costos v2

Aporta:
  · Trade DNA completo (trade_knowledge_database.csv)
  · Umbral adaptativo por activo/timeframe (garantiza N >= min_trades)
  · Optimización TP / SL / Profit Lock / Trailing / MTF / Threshold
  · WFO propio (wfo_lab) coherente con el simulador del laboratorio
  · Simulación del escáner como producto (top-K por día)
  · Validación (IS/OOS, WFO, MC, bootstrap, PBO, DSR)
  · Generación automática de scanner_config.yaml

v1.1 — correcciones de auditoría:
  · min_trades configurable (default 30) aplicado a TODOS los timeframes.
  · Si el umbral configurado produce muy pocas señales en un timeframe
    (caso típico 15m/30m), se adapta por cuantiles para que el timeframe
    pueda encontrar configuraciones con N >= min_trades.
  · wfo_lab: walk-forward real con el simulador del lab (profit lock real
    y umbral del activo) en lugar del grid coarse de v4.0.
  · Ranking de timeframes sin empate artificial en -1e9.
  · Fallback "best_any": si ningún TF alcanza min_trades se evalúa el mejor
    esfuerzo con N >= 5 y se marca below_min_trades (no aprobado).
"""
from __future__ import annotations

import os
import sys
import json
import math
import time
import itertools
from collections import defaultdict
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np
import pandas as pd
import yaml

try:
    from WagnerJunkToys4 import (
        load_config, fetch_recent, compute_dog_score, simulate_short_v3,
        compute_metrics, monte_carlo, bootstrap, resample_tf,
        _interval_minutes, _legacy_commission, compute_score_dynamics,
        rsi as rsi_fn, macd_hist as macd_fn, bollinger, williams_r,
        costs_v2_roundtrip, apply_entry_slippage, apply_exit_slippage,
        BASE_DIR, RESULTS_DIR, CACHE_DIR,
        log, head, sub, GREEN, RED, YELLOW, CYAN, GRAY,
    )
except Exception as e:  # pragma: no cover
    raise SystemExit(f"[scanner_lab] No se pudo importar WagnerJunkToys4.py: {e}")


# ══════════════════════════════════════════════════════════════════════════
# UTILIDADES
# ══════════════════════════════════════════════════════════════════════════
def _ema(s, span):
    return pd.Series(s).ewm(span=span, adjust=False).mean()


def _adx(df, period=14):
    """ADX clásico (Wilder simplificado)."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = np.maximum.reduce([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ])
    atr_ = pd.Series(tr).rolling(period, min_periods=max(2, period // 2)).mean()
    plus_di = 100 * pd.Series(plus_dm).rolling(
        period, min_periods=max(2, period // 2)).mean() / atr_.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm).rolling(
        period, min_periods=max(2, period // 2)).mean() / atr_.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(period, min_periods=max(2, period // 2)).mean()


def build_indicator_frame(df, atr_arr, cfg=None):
    """DataFrame de indicadores alineado a df (reutilizable por engine)."""
    ic = (cfg or {}).get("indicators", {}) if cfg else {}
    close = df["close"].astype(float)
    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi_fn(close, ic.get("rsi_period", 14)).values
    out["macd_hist"] = macd_fn(
        close, ic.get("macd_fast", 12), ic.get("macd_slow", 26),
        ic.get("macd_signal", 9)).values
    bu, bm, bl = bollinger(close, ic.get("bb_period", 20), ic.get("bb_std", 2.0))
    out["bb_upper"], out["bb_mid"], out["bb_lower"] = bu.values, bm.values, bl.values
    out["atr"] = np.asarray(atr_arr, dtype=float)
    out["atr_pct"] = out["atr"] / close.replace(0, np.nan) * 100.0
    out["ema9"] = _ema(close, 9).values
    out["ema21"] = _ema(close, 21).values
    out["ema50"] = _ema(close, 50).values
    vol = df["volume"].astype(float)
    out["vwap20"] = (close * vol).rolling(20, min_periods=10).sum() / \
        vol.rolling(20, min_periods=10).sum().replace(0, np.nan)
    out["adx"] = _adx(df, 14).values
    out["williams_r"] = williams_r(df, 14).values
    return out


def build_regime_frame(df, ind):
    out = pd.DataFrame(index=df.index)
    atr_pct = ind["atr_pct"]
    valid = atr_pct.dropna()
    if len(valid) > 10:
        q1, q2 = valid.quantile(0.33), valid.quantile(0.66)
        out["vol_regime"] = np.where(
            atr_pct <= q1, "low", np.where(atr_pct <= q2, "mid", "high"))
    else:
        out["vol_regime"] = "mid"
    trend = np.where(
        (ind["ema9"] > ind["ema21"]) & (ind["ema21"] > ind["ema50"]), "up",
        np.where((ind["ema9"] < ind["ema21"]) & (ind["ema21"] < ind["ema50"]),
                 "down", "range"))
    out["trend_regime"] = trend
    out["global_state"] = np.where(
        trend == "down", "bearish", np.where(trend == "up", "bullish", "neutral"))
    return out


def align_htf(df_low, df_high, values, tf_minutes_high):
    """Alinea un array del TF alto al TF bajo sin look-ahead."""
    high_ts = pd.to_datetime(df_high["timestamp"]).values.astype(
        "datetime64[ns]").astype("int64")
    low_ts = pd.to_datetime(df_low["timestamp"]).values.astype(
        "datetime64[ns]").astype("int64")
    tf_ns = int(tf_minutes_high * 60 * 1_000_000_000)
    cutoff = low_ts - tf_ns
    idx = np.searchsorted(high_ts, cutoff, side="right") - 1
    out = np.full(len(low_ts), np.nan, dtype=float)
    valid = idx >= 0
    if valid.any():
        arr = np.asarray(values, dtype=float)
        out[valid] = arr[idx[valid]]
    return out, valid


def _htf_arrays(df_entry, df_htf, threshold, minutes_htf):
    sc, _, _ = compute_dog_score(df_htf)
    sc = np.asarray(sc, dtype=float)
    close = df_htf["close"].astype(float)
    e9 = _ema(close, 9)
    e21 = _ema(close, 21)
    e50 = _ema(close, 50)
    trend = np.where((e9 > e21) & (e21 > e50), 1,
                     np.where((e9 < e21) & (e21 < e50), -1, 0))
    adx_v = _adx(df_htf).values
    s_al, valid = align_htf(df_entry, df_htf, sc, minutes_htf)
    t_al, _ = align_htf(df_entry, df_htf, trend, minutes_htf)
    a_al, _ = align_htf(df_entry, df_htf, adx_v, minutes_htf)
    return {"score": s_al, "trend": t_al, "adx": a_al, "valid": valid}


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _safe_pf(m):
    pf = m.get("PF", 0.0)
    if isinstance(pf, str):
        return 5.0 if pf == "inf" else 0.0
    try:
        pf = float(pf)
    except Exception:
        return 0.0
    if math.isnan(pf):
        return 0.0
    if math.isinf(pf):
        return 5.0 if pf > 0 else 0.0
    return pf


def _rank_score(m, min_n=10):
    """Score compuesto tolerante (no exige 30 trades como v4.0)."""
    n = int(m.get("N", 0) or 0)
    if n < min_n:
        return -1e9
    exp = float(m.get("Exp_bps", 0.0) or 0.0)
    pf = _safe_pf(m)
    dd = abs(float(m.get("DD", 0.0) or 0.0))
    conc = float(m.get("Concentration", 0.0) or 0.0)
    exp_term = max(0.0, exp) / 100.0
    pf_term = min(pf, 5.0)
    dd_pen = max(0.0, 50.0 - dd) / 50.0
    n_term = min(1.0, math.log10(n + 1) / 2.0)
    conc_pen = max(0.0, 1.0 - conc * 1.5)
    return exp_term * pf_term * (0.3 + 0.7 * dd_pen) * n_term * conc_pen


# ══════════════════════════════════════════════════════════════════════════
# SIMULADOR FLEX (TP/SL en % o ATR/RR, profit lock real para SHORT)
# ══════════════════════════════════════════════════════════════════════════
def simulate_trade_flex(high, low, close, atr_arr, signals, score,
                        sl_mode="atr", sl_value=2.0,
                        tp_mode="rr", tp_value=2.0,
                        be_trigger_pct=0.0, be_offset_pct=0.0,
                        trail_mode="none", trail_activation_pct=0.0,
                        trail_dist_atr=0.0,
                        commission_frac=0.0, max_bars=200,
                        cfg_costs_v2=None, direction="SHORT", interval_minutes=1,
                        **kwargs):
    """
    Envuelve simulate_short_v3 para el caso estándar (ATR/RR, sin BE) y
    lo extiende para TP/SL en % y profit lock real (stop por debajo de
    entrada en SHORT). El profit lock legacy de v4 mueve el stop a
    entry*(1+offset%) (reducción de riesgo); aquí el lock real usa
    entry*(1-offset%) una vez alcanzado trigger%.
    """
    if sl_mode == "atr" and tp_mode == "rr" and not (be_trigger_pct > 0):
        return simulate_short_v3(
            high, low, close, atr_arr, signals, score,
            sl_value, tp_value, be_trigger_pct, be_offset_pct,
            trail_mode, trail_activation_pct, trail_dist_atr,
            commission_frac, max_bars=max_bars,
            cfg_costs_v2=cfg_costs_v2, direction=direction,
            interval_minutes=interval_minutes,
        )

    n = len(close)
    high_l = np.asarray(high, dtype=float).tolist()
    low_l = np.asarray(low, dtype=float).tolist()
    close_l = np.asarray(close, dtype=float).tolist()
    atr_l = np.asarray(atr_arr, dtype=float).tolist()
    sig_l = np.asarray(signals, dtype=bool).tolist()
    score_l = np.asarray(score, dtype=float).tolist()
    use_v2 = bool(cfg_costs_v2 and cfg_costs_v2.get("use_v2", False))

    trades = []
    i = 0
    while i < n:
        if not sig_l[i]:
            i += 1
            continue
        entry_ref = close_l[i]
        a = atr_l[i]
        if not (a > 0) or not np.isfinite(a):
            i += 1
            continue

        if sl_mode == "atr":
            sl_price = entry_ref + sl_value * a
        else:
            sl_price = entry_ref * (1.0 + sl_value / 100.0)
        risk = sl_price - entry_ref
        if not (risk > 0):
            i += 1
            continue

        if tp_mode == "rr":
            tp_price = entry_ref - tp_value * risk
        else:
            tp_price = entry_ref * (1.0 - tp_value / 100.0)

        entry_fill = apply_entry_slippage(
            entry_ref, direction, cfg_costs_v2) if use_v2 else entry_ref

        be_active = False
        trail_active = False
        lock_price = entry_ref * (1.0 - be_offset_pct / 100.0) \
            if be_trigger_pct > 0 else None
        mfe = 0.0
        mae = 0.0
        time_to_be = time_to_trail = time_to_tp = time_to_sl = -1
        exit_bar = -1
        exit_ref = 0.0
        exit_reason = ""

        j = i + 1
        while j < n:
            if max_bars and (j - i) > max_bars:
                exit_bar, exit_ref, exit_reason = j, close_l[j], "MAX_BARS"
                break
            hj, lj = high_l[j], low_l[j]
            if hj >= sl_price:
                exit_bar, exit_ref = j, sl_price
                exit_reason = "BE" if be_active else ("TRAIL" if trail_active else "SL")
                time_to_sl = j - i
                break
            if lj <= tp_price:
                exit_bar, exit_ref, exit_reason = j, tp_price, "TP"
                time_to_tp = j - i
                break

            gain = entry_ref - lj
            loss = hj - entry_ref
            if gain > mfe:
                mfe = gain
            if loss > mae:
                mae = loss

            if be_trigger_pct > 0 and not be_active:
                if gain / entry_ref * 100.0 >= be_trigger_pct:
                    be_active = True
                    time_to_be = j - i
                    if lock_price is not None and lock_price < sl_price:
                        sl_price = lock_price

            if trail_mode == "immediate":
                new_sl = lj + trail_dist_atr * atr_l[j]
                if new_sl < sl_price:
                    sl_price = new_sl
                    trail_active = True
            elif trail_mode == "activation":
                if not trail_active and \
                        gain / entry_ref * 100.0 >= trail_activation_pct:
                    trail_active = True
                    time_to_trail = j - i
                if trail_active:
                    new_sl = lj + trail_dist_atr * atr_l[j]
                    if new_sl < sl_price:
                        sl_price = new_sl
            j += 1

        if exit_bar == -1:
            exit_bar = n - 1
            exit_ref = close_l[n - 1]
            exit_reason = "END"

        bars = exit_bar - i
        exit_fill = apply_exit_slippage(
            exit_ref, direction, cfg_costs_v2) if use_v2 else exit_ref
        gross = (entry_fill - exit_fill) / entry_fill
        if use_v2:
            ci = costs_v2_roundtrip(
                entry_ref, exit_ref, bars, direction, cfg_costs_v2,
                interval_minutes)
            net = gross - ci["commission_frac"] - ci["funding_frac"]
            cost_frac = ci["commission_frac"] + ci["funding_frac"]
        else:
            net = gross - commission_frac
            cost_frac = commission_frac

        trades.append({
            "entry_bar": i, "exit_bar": exit_bar, "bars": bars,
            "entry": entry_ref, "exit": exit_ref,
            "entry_fill": entry_fill, "exit_fill": exit_fill,
            "sl_price": sl_price, "tp_price": tp_price,
            "gross": gross, "net": net, "cost_frac": cost_frac,
            "direction": direction, "reason": exit_reason,
            "mfe": mfe, "mae": mae, "win": net > 0,
            "score_entry": score_l[i],
            "time_to_tp": time_to_tp, "time_to_sl": time_to_sl,
            "time_to_be": time_to_be, "time_to_trail": time_to_trail,
            "profit_lock_active": be_active, "trail_active": trail_active,
            "edge_half_life_bars": -1, "curve": [],
        })
        i = exit_bar + 1
    return trades


# ══════════════════════════════════════════════════════════════════════════
# ASSET DATA
# ══════════════════════════════════════════════════════════════════════════
class AssetData:
    def __init__(self, symbol, df, cfg, tf_name="1m"):
        self.symbol = symbol
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.tf_name = tf_name
        self.tf_minutes = _interval_minutes(tf_name)
        self.n = len(self.df)
        self.score, self.atr, self.comps = compute_dog_score(self.df)
        self.score = np.asarray(self.score, dtype=float)
        self.atr = np.asarray(self.atr, dtype=float)
        self.threshold = float(cfg["score_threshold"])
        self.signals = self.score < self.threshold
        self.ind = build_indicator_frame(self.df, self.atr, cfg)
        self.regime = build_regime_frame(self.df, self.ind)
        self.warmup = int(cfg.get("warmup_bars", 300))
        frac = float(cfg.get("robustness", {}).get("oos_fraction", 0.2))
        split = int(self.n * (1.0 - frac))
        self.split = max(self.warmup + 100, min(split, self.n - 50))
        self.dyn = compute_score_dynamics(self.score, self.threshold, lookback=30)

    def slice_arrays(self, start, end, mask=None, threshold=None):
        """Señales recalculadas con el umbral de params (threshold adaptativo)."""
        thr = self.threshold if threshold is None else float(threshold)
        sig = self.score[start:end] < thr
        if mask is not None:
            sig = sig & np.asarray(mask[start:end], dtype=bool)
        return (
            self.df["high"].values[start:end].astype(float),
            self.df["low"].values[start:end].astype(float),
            self.df["close"].values[start:end].astype(float),
            self.atr[start:end].astype(float),
            sig,
            self.score[start:end],
        )


def _days_between(ad, start, end):
    if end - start < 2:
        return None
    t0 = ad.df["timestamp"].iloc[start]
    t1 = ad.df["timestamp"].iloc[end - 1]
    return max((t1 - t0).total_seconds() / 86400.0, 1e-6)


def simulate_on(ad, start, end, params, cfg, mask=None):
    h, l, c, a, sig, sc = ad.slice_arrays(
        start, end, mask, threshold=params.get("threshold"))
    return simulate_trade_flex(
        h, l, c, a, sig, sc,
        sl_mode=params.get("sl_mode", "atr"),
        sl_value=params.get("sl_value", 2.0),
        tp_mode=params.get("tp_mode", "rr"),
        tp_value=params.get("tp_value", 2.0),
        be_trigger_pct=params.get("be_trigger_pct", 0.0),
        be_offset_pct=params.get("be_offset_pct", 0.0),
        trail_mode=params.get("trail_mode", "none"),
        trail_activation_pct=params.get("trail_activation_pct", 0.0),
        trail_dist_atr=params.get("trail_dist_atr", 0.0),
        commission_frac=_legacy_commission(cfg),
        max_bars=int(cfg["optimization"].get("max_bars", 200)),
        cfg_costs_v2=cfg.get("costs_v2"),
        direction=cfg.get("direction", "SHORT"),
        interval_minutes=ad.tf_minutes,
    )


def evaluate_on(ad, start, end, params, cfg, mask=None):
    trades = simulate_on(ad, start, end, params, cfg, mask)
    return compute_metrics(trades, days=_days_between(ad, start, end)), trades


# ══════════════════════════════════════════════════════════════════════════
# UMBRAL ADAPTATIVO
# ══════════════════════════════════════════════════════════════════════════
def _score_quantile(ad, q):
    lo = max(0, ad.warmup)
    hi = max(lo + 1, ad.split)
    vals = ad.score[lo:hi]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float(ad.threshold)
    return float(np.quantile(vals, q))


def _effective_threshold(ad, cfg, min_trades):
    """
    Garantiza señales suficientes para que el timeframe pueda producir
    al menos min_trades operaciones.

    Si con el umbral configurado ya hay señales suficientes → no toca nada.
    Si no, sube el umbral a un cuantil (5..60%) hasta alcanzar el objetivo.
    Devuelve (threshold, fue_ajustado).
    """
    thr = float(cfg.get("score_threshold", 20.0))
    lo = max(0, ad.warmup)
    hi = max(lo + 1, ad.split)
    vals = ad.score[lo:hi]
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return thr, False

    target = max(4 * int(min_trades), 40)      # señales necesarias
    n_sig = int((vals < thr).sum())
    if n_sig >= target:
        return thr, False

    for q in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60):
        cand = float(np.quantile(finite, q))
        if int((vals < cand).sum()) >= target:
            return float(max(thr, cand)), True
    return float(max(thr, float(np.quantile(finite, 0.60)))), True


# ══════════════════════════════════════════════════════════════════════════
# GRID Y OPTIMIZACIÓN
# ══════════════════════════════════════════════════════════════════════════
def _lab_grid(quick=False):
    if quick:
        sl_atr = [1.5, 2.0, 2.5]
        tp_rr = [1.0, 1.5, 2.0]
        be = [(0.0, 0.0), (0.5, 0.2)]
        trail = [("none", 0.0, 0.0)]
    else:
        sl_atr = [1.5, 2.0, 2.5, 3.0]
        tp_rr = [0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
        be = [(0.0, 0.0), (0.3, 0.1), (0.5, 0.2), (0.7, 0.3)]
        trail = [("none", 0.0, 0.0), ("activation", 0.5, 1.2),
                 ("activation", 1.0, 1.5)]
    grid = []
    for s in sl_atr:
        for t in tp_rr:
            for bt, bo in be:
                for tm, ta, td in trail:
                    grid.append({
                        "sl_mode": "atr", "sl_value": s,
                        "tp_mode": "rr", "tp_value": t,
                        "be_trigger_pct": bt, "be_offset_pct": bo,
                        "trail_mode": tm, "trail_activation_pct": ta,
                        "trail_dist_atr": td,
                    })
    return grid


def optimize_on_range(ad, start, end, grid, cfg, min_trades=30,
                      mask=None, keep_trades=False):
    """
    Evalúa el grid en [start, end). Devuelve (best, results, best_any):
      · best      → mejor config con N >= min_trades (o None)
      · results   → todas las configs ordenadas por score "any"
      · best_any  → mejor config con N >= 5 (fallback diagnóstico)
    """
    results = []
    best = None
    best_any = None
    for p in grid:
        trades = simulate_on(ad, start, end, p, cfg, mask)
        m = compute_metrics(trades, days=_days_between(ad, start, end))
        rec = dict(m)
        rec["_params"] = p
        rec["_score"] = _rank_score(m, min_trades)
        rec["_score_any"] = _rank_score(m, 5)
        if keep_trades:
            rec["_nets"] = [t["net"] for t in trades]
        results.append(rec)
        n = int(m.get("N", 0))
        if n >= min_trades and (best is None or rec["_score"] > best["_score"]):
            best = rec
        if n >= 5 and (best_any is None or
                       rec["_score_any"] > best_any["_score_any"]):
            best_any = rec
    results.sort(key=lambda r: -r.get("_score_any", -1e9))
    return best, results, best_any


def _variant_score(m_is, m_oos):
    if int(m_oos.get("N", 0)) >= 10:
        return _rank_score(m_oos, 10)
    if int(m_is.get("N", 0)) >= 30:
        return _rank_score(m_is, 30) - 1e6
    return -1e9


def _pick(variants):
    if not variants:
        return None
    return max(variants, key=lambda v: v["score"])


def _lab_variants(ad, base, cfg, variants, mask=None):
    res = []
    for label, override in variants:
        p = {**base, **override}
        m_is, _ = evaluate_on(ad, ad.warmup, ad.split, p, cfg, mask)
        m_oos, _ = evaluate_on(ad, ad.split, ad.n, p, cfg, mask)
        res.append({"label": label, "params": p, "is": m_is, "oos": m_oos,
                    "score": _variant_score(m_is, m_oos)})
    return res


# ── Labs ──────────────────────────────────────────────────────────────────
def _thr_lab(ad, base, cfg, quick=False):
    """Optimiza el umbral de score (clave para 15m/30m)."""
    cur = float(base.get("threshold", ad.threshold))
    cands = {round(cur, 2), round(float(cfg.get("score_threshold", 20.0)), 2)}
    for q in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
        cands.add(round(_score_quantile(ad, q), 2))
    vals = sorted(v for v in cands if 0.0 < v < 100.0)
    if quick and len(vals) > 4:
        vals = vals[:4]
    variants = [(f"thr={v}", {"threshold": v}) for v in vals]
    out = _lab_variants(ad, base, cfg, variants)
    return {"variants": out, "best": _pick(out)}


def _tp_lab(ad, base, cfg, quick=False):
    rr_values = cfg.get("short_tp_grid", {}).get(
        "rr_values", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    if quick:
        rr_values = rr_values[::2]
    pct_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
    if quick:
        pct_values = [0.2, 0.4, 0.7, 1.0]
    variants = [(f"rr={v}", {"tp_mode": "rr", "tp_value": v}) for v in rr_values]
    variants += [(f"pct={v}", {"tp_mode": "pct", "tp_value": v}) for v in pct_values]
    out = _lab_variants(ad, base, cfg, variants)
    return {"variants": out, "best": _pick(out)}


def _sl_lab(ad, base, cfg, quick=False):
    atr_vals = [1.0, 1.5, 2.0, 2.5, 3.0]
    pct_vals = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    if quick:
        atr_vals = [1.5, 2.0, 2.5]
        pct_vals = [0.2, 0.5, 1.0]
    variants = [(f"atr={v}", {"sl_mode": "atr", "sl_value": v}) for v in atr_vals]
    variants += [(f"pct={v}", {"sl_mode": "pct", "sl_value": v}) for v in pct_vals]
    out = _lab_variants(ad, base, cfg, variants)
    return {"variants": out, "best": _pick(out)}


def _pl_lab(ad, base, cfg, quick=False):
    triggers = [0.2, 0.3, 0.5, 0.7, 1.0]
    offsets = [0.1, 0.2, 0.4]
    if quick:
        triggers = [0.3, 0.5, 0.7]
        offsets = [0.1, 0.2]
    variants = [("none", {"be_trigger_pct": 0.0, "be_offset_pct": 0.0})]
    for t in triggers:
        for o in offsets:
            if o >= t:
                continue
            variants.append((f"pl={t}/{o}", {"be_trigger_pct": t, "be_offset_pct": o}))
    for t in triggers:
        for o in offsets:
            if o >= t:
                continue
            variants.append((f"pl_only={t}/{o}", {
                "be_trigger_pct": t, "be_offset_pct": o,
                "tp_mode": "rr", "tp_value": 8.0,
            }))
    out = _lab_variants(ad, base, cfg, variants)
    return {"variants": out, "best": _pick(out)}


def _trailing_lab(ad, base, cfg, quick=False):
    variants = [("none", {"trail_mode": "none",
                          "trail_activation_pct": 0.0, "trail_dist_atr": 0.0})]
    dists = [1.0, 1.2, 1.5, 2.0]
    if quick:
        dists = [1.2, 1.5]
    for d in dists:
        variants.append((f"immediate_{d}", {
            "trail_mode": "immediate", "trail_activation_pct": 0.0,
            "trail_dist_atr": d}))
    acts = [0.3, 0.5, 0.7, 1.0]
    if quick:
        acts = [0.5, 1.0]
    for a in acts:
        for d in dists:
            variants.append((f"activation_{a}_{d}", {
                "trail_mode": "activation", "trail_activation_pct": a,
                "trail_dist_atr": d}))
    out = _lab_variants(ad, base, cfg, variants)
    return {"variants": out, "best": _pick(out)}


def _mtf_lab(ad, base, cfg, quick=False):
    htf_map = {
        "1m": ["15m", "1h"], "3m": ["15m", "1h"], "5m": ["1h", "4h"],
        "15m": ["1h", "4h"], "30m": ["4h"], "1h": ["4h"], "4h": [],
    }
    htfs = htf_map.get(ad.tf_name, ["1h"])
    if quick:
        htfs = htfs[:1]
    thr = float(base.get("threshold", ad.threshold))
    out = []
    for htf in htfs:
        df_h = resample_tf(ad.df, htf)
        if df_h is None or len(df_h) < 100:
            continue
        h = _htf_arrays(ad.df, df_h, thr, _interval_minutes(htf))
        valid = h["valid"]
        sc = h["score"] < thr
        tr = h["trend"] == -1
        ax = h["adx"] > 20
        masks = {
            "none": None,
            "score": valid & sc,
            "trend": valid & tr,
            "score+trend": valid & sc & tr,
            "score+trend+adx": valid & sc & tr & ax,
        }
        for label, mask in masks.items():
            m_is, _ = evaluate_on(ad, ad.warmup, ad.split, base, cfg, mask)
            m_oos, _ = evaluate_on(ad, ad.split, ad.n, base, cfg, mask)
            out.append({
                "label": label, "mask": mask, "htf": htf,
                "is": m_is, "oos": m_oos,
                "score": _variant_score(m_is, m_oos),
            })
    best = max(out, key=lambda v: v["score"]) if out else None
    return {"variants": out, "best": best}


# ══════════════════════════════════════════════════════════════════════════
# WFO DEL LABORATORIO (coherente con el simulador del lab)
# ══════════════════════════════════════════════════════════════════════════
def _wfo_grid(base):
    """Perturbaciones alrededor de la config base (mismo umbral)."""
    sl = float(base.get("sl_value", 2.0) or 2.0)
    tp = float(base.get("tp_value", 1.5) or 1.5)
    sl_vals = sorted({round(max(0.5, sl * 0.75), 4), round(sl, 4),
                      round(sl * 1.25, 4)})
    tp_vals = sorted({round(max(0.25, tp * 0.75), 4), round(tp, 4),
                      round(tp * 1.25, 4)})
    be = [(0.0, 0.0)]
    if float(base.get("be_trigger_pct", 0.0) or 0.0) > 0:
        be.append((float(base["be_trigger_pct"]),
                   float(base.get("be_offset_pct", 0.0) or 0.0)))
    trail = [("none", 0.0, 0.0)]
    tm = base.get("trail_mode", "none")
    if tm and tm != "none":
        trail.append((tm, float(base.get("trail_activation_pct", 0.0) or 0.0),
                      float(base.get("trail_dist_atr", 0.0) or 0.0)))
    out = []
    for s in sl_vals:
        for t in tp_vals:
            for bt, bo in be:
                for tr_m, ta, td in trail:
                    p = dict(base)
                    p.update({"sl_value": s, "tp_value": t,
                              "be_trigger_pct": bt, "be_offset_pct": bo,
                              "trail_mode": tr_m, "trail_activation_pct": ta,
                              "trail_dist_atr": td})
                    out.append(p)
    return out


def wfo_lab(ad, base, cfg, min_is_trades=30, min_oos_trades=10, quick=False):
    """
    Walk-Forward real con el simulador del laboratorio (profit lock real
    y umbral del activo). Replica la estructura de salida de wfo_real de
    v4.0: n_folds, folds, summary, config.
    """
    w = cfg.get("wfo", {}) or {}
    n = ad.n
    if n < 2 * ad.warmup + 200:
        return {"note": "insufficient_bars", "n": n, "summary": {}}

    is_frac = float(w.get("is_fraction", 0.6))
    is_frac = min(max(is_frac, 0.3), 0.8)
    n_folds = int(w.get("n_folds", 5) or 5)
    if quick:
        n_folds = min(n_folds, 3)

    is_bars = int(n * is_frac)
    oos_bars = (n - is_bars) // max(1, n_folds)
    while n_folds > 2 and oos_bars < 50:
        n_folds -= 1
        oos_bars = (n - is_bars) // max(1, n_folds)

    if is_bars < ad.warmup + 200 or oos_bars < 20:
        return {"note": "windows_too_small", "is_bars": is_bars,
                "oos_bars": oos_bars, "n": n, "summary": {}}

    windows = []
    for k in range(n_folds):
        is_s = k * oos_bars
        is_e = is_s + is_bars
        oos_s = is_e
        oos_e = oos_s + oos_bars
        if oos_e > n:
            break
        windows.append((is_s, is_e, oos_s, oos_e))
    if not windows:
        return {"note": "no_windows", "summary": {}}

    grid = _wfo_grid(base)
    log(f"WFO lab: {len(windows)} folds × {len(grid)} configs", CYAN)

    folds = []
    for fidx, (is_s, is_e, oos_s, oos_e) in enumerate(windows):
        log(f"  Fold {fidx + 1}/{len(windows)}: IS[{is_s}:{is_e}] "
            f"OOS[{oos_s}:{oos_e}]", GRAY)

        best, res, best_any = optimize_on_range(
            ad, is_s, is_e, grid, cfg, min_trades=min_is_trades)
        if best is None:
            best = best_any
        if best is None:
            folds.append({"fold": fidx + 1, "is_range": (is_s, is_e),
                          "oos_range": (oos_s, oos_e), "note": "no_is_config",
                          "oos_valid": False})
            continue

        oos_m, _ = evaluate_on(ad, oos_s, oos_e, best["_params"], cfg)
        pf_is = _safe_pf(best)
        pf_oos = _safe_pf(oos_m)
        folds.append({
            "fold": fidx + 1,
            "is_range": (is_s, is_e), "oos_range": (oos_s, oos_e),
            "best_is_params": {k: best["_params"].get(k) for k in
                               ("threshold", "sl_mode", "sl_value", "tp_mode",
                                "tp_value", "be_trigger_pct", "be_offset_pct",
                                "trail_mode", "trail_activation_pct",
                                "trail_dist_atr")},
            "is_metrics": {k: best.get(k) for k in
                           ("N", "WR", "PF", "Exp_bps", "DD", "Sharpe")},
            "oos_metrics": {k: oos_m.get(k) for k in
                            ("N", "WR", "PF", "Exp_bps", "DD", "Sharpe")},
            "degradation_PF": round(pf_is - pf_oos, 3),
            "degradation_Exp": round(
                float(best.get("Exp_bps", 0.0) or 0.0)
                - float(oos_m.get("Exp_bps", 0.0) or 0.0), 3),
            "oos_valid": int(oos_m.get("N", 0)) >= min_oos_trades,
        })

    valid = [f for f in folds if f.get("oos_valid")]
    if valid:
        oos_pfs = [_safe_pf({"PF": f["oos_metrics"].get("PF")}) for f in valid]
        oos_exps = [float(f["oos_metrics"].get("Exp_bps", 0.0) or 0.0)
                    for f in valid]
        is_exps = [float(f["is_metrics"].get("Exp_bps", 0.0) or 0.0)
                   for f in valid]
        mean_is = float(np.mean(is_exps)) if is_exps else 0.0
        mean_oos = float(np.mean(oos_exps)) if oos_exps else 0.0
        summary = {
            "n_folds_valid": len(valid),
            "oos_pf_mean": round(float(np.mean(oos_pfs)), 3) if oos_pfs else 0.0,
            "oos_pf_std": round(float(np.std(oos_pfs)), 3) if oos_pfs else 0.0,
            "oos_exp_mean": round(mean_oos, 3),
            "oos_exp_std": round(float(np.std(oos_exps)), 3) if oos_exps else 0.0,
            "is_exp_mean": round(mean_is, 3),
            "degradation_ratio": round(mean_oos / mean_is, 3) if mean_is != 0 else 0.0,
            "consistency": (
                "HIGH" if (oos_pfs and np.std(oos_pfs) < 0.5) else
                "MEDIUM" if (oos_pfs and np.std(oos_pfs) < 1.5) else
                "LOW" if oos_pfs else "UNKNOWN"),
        }
    else:
        summary = {"note": "no_valid_folds"}

    return {
        "n_folds": len(folds),
        "folds": folds,
        "summary": summary,
        "config": {"is_fraction": is_frac, "min_is_trades": min_is_trades,
                   "min_oos_trades": min_oos_trades, "n_folds": n_folds,
                   "selection_metric": "rank_score"},
    }


# ══════════════════════════════════════════════════════════════════════════
# TRADE DNA
# ══════════════════════════════════════════════════════════════════════════
DNA_COLUMNS = [
    "symbol", "timestamp_entry", "timestamp_exit", "timeframe", "direction",
    "threshold",
    "score", "score_momentum", "score_trend", "score_volume", "score_weakness",
    "score_structure", "score_velocity", "score_acceleration", "score_curvature",
    "score_persistence", "score_rebound_count",
    "rsi", "macd_hist", "bb_upper", "bb_mid", "bb_lower",
    "atr", "atr_pct", "ema9", "ema21", "ema50", "vwap20", "adx", "williams_r",
    "htf_tf", "htf_score", "htf_trend", "htf_adx",
    "vol_regime", "trend_regime", "global_state",
    "entry", "exit", "entry_fill", "exit_fill", "tp_price", "sl_price",
    "tp_mode", "tp_value", "sl_mode", "sl_value",
    "be_trigger_pct", "be_offset_pct", "trail_mode",
    "trail_activation_pct", "trail_dist_atr",
    "bars", "duration_minutes", "exit_reason",
    "gross", "net", "cost_frac", "r_multiple",
    "mfe", "mae", "mfe_pct", "mae_pct", "win",
]


def build_dna(ad, trades, base_idx, params, mtf_ctx=None):
    rows = []
    for t in trades:
        i = base_idx + t["entry_bar"]
        if i < 0 or i >= ad.n:
            continue
        ex_i = min(base_idx + t["exit_bar"], ad.n - 1)
        ind = ad.ind.iloc[i]
        reg = ad.regime.iloc[i]
        a = float(ad.atr[i]) if np.isfinite(ad.atr[i]) else float("nan")

        sl_mode = params.get("sl_mode", "atr")
        sl_value = params.get("sl_value", 2.0)
        tp_mode = params.get("tp_mode", "rr")
        tp_value = params.get("tp_value", 2.0)
        entry = float(t["entry"])
        if sl_mode == "atr":
            sl_price = entry + sl_value * a if np.isfinite(a) else float("nan")
        else:
            sl_price = entry * (1.0 + sl_value / 100.0)
        risk = sl_price - entry
        if tp_mode == "rr":
            tp_price = entry - tp_value * risk if risk > 0 else float("nan")
        else:
            tp_price = entry * (1.0 - tp_value / 100.0)
        r_mult = (t["net"] / (risk / entry)) if (risk > 0 and np.isfinite(risk)) \
            else float("nan")

        row = {
            "symbol": ad.symbol,
            "timestamp_entry": ad.df["timestamp"].iloc[i],
            "timestamp_exit": ad.df["timestamp"].iloc[ex_i],
            "timeframe": ad.tf_name,
            "direction": params.get("direction", ad.cfg.get("direction", "SHORT")),
            "threshold": float(params.get("threshold", ad.threshold)),
            "score": float(t.get("score_entry", np.nan)),
            "score_momentum": float(ad.comps["momentum"][i]) if "momentum" in ad.comps else np.nan,
            "score_trend": float(ad.comps["trend"][i]) if "trend" in ad.comps else np.nan,
            "score_volume": float(ad.comps["volume"][i]) if "volume" in ad.comps else np.nan,
            "score_weakness": float(ad.comps["weakness"][i]) if "weakness" in ad.comps else np.nan,
            "score_structure": float(ad.comps["structure"][i]) if "structure" in ad.comps else np.nan,
            "score_velocity": float(ad.dyn["velocity"][i]),
            "score_acceleration": float(ad.dyn["acceleration"][i]),
            "score_curvature": float(ad.dyn["curvature"][i]),
            "score_persistence": int(ad.dyn["persistence"][i]),
            "score_rebound_count": int(ad.dyn["rebound_count"][i]),
            "rsi": ind["rsi"], "macd_hist": ind["macd_hist"],
            "bb_upper": ind["bb_upper"], "bb_mid": ind["bb_mid"],
            "bb_lower": ind["bb_lower"],
            "atr": ind["atr"], "atr_pct": ind["atr_pct"],
            "ema9": ind["ema9"], "ema21": ind["ema21"], "ema50": ind["ema50"],
            "vwap20": ind["vwap20"], "adx": ind["adx"],
            "williams_r": ind["williams_r"],
            "htf_tf": None, "htf_score": np.nan, "htf_trend": np.nan,
            "htf_adx": np.nan,
            "vol_regime": reg["vol_regime"], "trend_regime": reg["trend_regime"],
            "global_state": reg["global_state"],
            "entry": entry, "exit": float(t["exit"]),
            "entry_fill": float(t.get("entry_fill", entry)),
            "exit_fill": float(t.get("exit_fill", t["exit"])),
            "tp_price": tp_price, "sl_price": sl_price,
            "tp_mode": tp_mode, "tp_value": tp_value,
            "sl_mode": sl_mode, "sl_value": sl_value,
            "be_trigger_pct": params.get("be_trigger_pct", 0.0),
            "be_offset_pct": params.get("be_offset_pct", 0.0),
            "trail_mode": params.get("trail_mode", "none"),
            "trail_activation_pct": params.get("trail_activation_pct", 0.0),
            "trail_dist_atr": params.get("trail_dist_atr", 0.0),
            "bars": int(t["bars"]),
            "duration_minutes": int(t["bars"]) * ad.tf_minutes,
            "exit_reason": t["reason"],
            "gross": float(t["gross"]), "net": float(t["net"]),
            "cost_frac": float(t.get("cost_frac", 0.0)),
            "r_multiple": r_mult,
            "mfe": float(t["mfe"]), "mae": float(t["mae"]),
            "mfe_pct": float(t["mfe"]) / max(entry, 1e-9) * 100.0,
            "mae_pct": float(t["mae"]) / max(entry, 1e-9) * 100.0,
            "win": bool(t["win"]),
        }
        if mtf_ctx is not None:
            row["htf_tf"] = mtf_ctx.get("htf")
            row["htf_score"] = float(mtf_ctx["score"][i]) if i < len(mtf_ctx["score"]) else np.nan
            row["htf_trend"] = float(mtf_ctx["trend"][i]) if i < len(mtf_ctx["trend"]) else np.nan
            row["htf_adx"] = float(mtf_ctx["adx"][i]) if i < len(mtf_ctx["adx"]) else np.nan
        rows.append(row)
    return rows


# ══════════════════════════════════════════════════════════════════════════
# VALIDACIÓN: PBO (CSCV) + DSR
# ══════════════════════════════════════════════════════════════════════════
def compute_pbo_cscv(returns_matrix, S=10):
    T, N = returns_matrix.shape
    if T < S or N < 2:
        return None
    block = T // S
    if block < 1:
        return None
    blocks = [returns_matrix[i * block:(i + 1) * block] for i in range(S)]
    half = S // 2
    overfit = 0
    total = 0
    for is_idx in itertools.combinations(range(S), half):
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_ret = np.vstack([blocks[i] for i in is_idx]).mean(axis=0)
        oos_ret = np.vstack([blocks[i] for i in oos_idx]).mean(axis=0)
        best_is = int(np.argmax(is_ret))
        rank = (oos_ret < oos_ret[best_is]).sum() / N
        if rank < 0.5:
            overfit += 1
        total += 1
    return overfit / total if total else None


def deflated_sharpe(sr_hat, n_trials, T, skew=0.0, kurt=3.0):
    if T < 2 or n_trials < 1:
        return None
    nd = NormalDist()
    euler = 0.5772156649
    try:
        e_max = (1 - euler) * nd.inv_cdf(1 - 1.0 / n_trials) + \
            euler * nd.inv_cdf(1 - 1.0 / (n_trials * math.e))
    except Exception:
        return None
    var = (1 - skew * sr_hat + (kurt - 1) / 4.0 * sr_hat ** 2) / max(T - 1, 1)
    if var <= 0:
        return 0.0
    return float(nd.cdf((sr_hat - e_max) / math.sqrt(var)))


# ══════════════════════════════════════════════════════════════════════════
# SIMULACIÓN DEL ESCÁNER COMO PRODUCTO
# ══════════════════════════════════════════════════════════════════════════
def _pf_of(nets):
    if len(nets) == 0:
        return 0.0
    arr = np.asarray(nets, dtype=float)
    gp = float(arr[arr > 0].sum())
    gl = float(-arr[arr < 0].sum())
    if gl > 0:
        return round(gp / gl, 3)
    return float("inf") if gp > 0 else 0.0


def _pf_by(df, key_fn):
    groups = defaultdict(list)
    for _, r in df.iterrows():
        groups[key_fn(r)].append(float(r["net"]))
    out = {}
    for k, nets in groups.items():
        arr = np.array(nets)
        out[str(k)] = {
            "N": int(len(arr)),
            "PF": _pf_of(arr),
            "WR": round(100.0 * float((arr > 0).sum()) / len(arr), 2)
            if len(arr) else 0.0,
        }
    return out


def simulate_scanner_portfolio(trades, top_k=5, max_positions=None):
    if not trades:
        return {"selected": [], "metrics": {}, "equity": []}
    df = pd.DataFrame(trades)
    df["ts_entry"] = pd.to_datetime(df["timestamp_entry"])
    df["ts_exit"] = pd.to_datetime(df["timestamp_exit"])
    df["day"] = df["ts_entry"].dt.date

    selected = []
    for _, grp in df.groupby("day"):
        cands = grp.sort_values(["score"], ascending=True)
        chosen = []
        occupied = {}
        for _, r in cands.iterrows():
            if len(chosen) >= top_k:
                break
            if max_positions and len(occupied) >= max_positions:
                break
            sym = r["symbol"]
            if sym in occupied and r["ts_entry"] <= occupied[sym]:
                continue
            chosen.append(r)
            occupied[sym] = r["ts_exit"]
        selected.extend(chosen)

    if not selected:
        return {"selected": [], "metrics": {}, "equity": []}
    sel = pd.DataFrame(selected)
    nets = sel["net"].astype(float).values
    order = sel.sort_values("ts_exit").index
    eq = (1.0 + sel.loc[order, "net"].astype(float).values).cumprod()
    equity = [{"t": str(sel.loc[idx, "ts_exit"]), "equity": float(v)}
              for idx, v in zip(order, eq)]

    span_days = max(
        (sel["ts_entry"].max() - sel["ts_entry"].min()).total_seconds() / 86400.0,
        1e-6)
    metrics = {
        "N": int(len(nets)),
        "WR": round(100.0 * float((nets > 0).sum()) / len(nets), 2),
        "PF": _pf_of(nets),
        "Exp_bps": round(float(nets.mean() * 10000.0), 3),
        "DD": round(abs(float((eq / np.maximum.accumulate(eq) - 1).min() * 100.0)), 2),
        "trades_per_day": round(len(nets) / span_days, 2),
        "pf_by_hour": _pf_by(sel, lambda r: int(
            pd.to_datetime(r["timestamp_entry"]).hour)),
        "pf_by_day": _pf_by(sel, lambda r: str(
            pd.to_datetime(r["timestamp_entry"]).day_name())),
    }
    return {"selected": sel.to_dict("records"), "metrics": metrics, "equity": equity}


# ══════════════════════════════════════════════════════════════════════════
# CONFIG GENERATION
# ══════════════════════════════════════════════════════════════════════════
def _asset_config(info):
    p = info["params"]
    m = info["mtf"]
    return {
        "enabled": bool(info["approved"]),
        "timeframe": info["timeframe"],
        "htf": info.get("htf"),
        "threshold": float(info["threshold"]),
        "direction": info.get("direction", "SHORT"),
        "tp": {"type": p.get("tp_mode", "rr"),
               "value": float(p.get("tp_value", 1.5))},
        "sl": {"type": p.get("sl_mode", "atr"),
               "value": float(p.get("sl_value", 2.0))},
        "profit_lock": {
            "enabled": bool(p.get("be_trigger_pct", 0.0) > 0),
            "trigger_pct": float(p.get("be_trigger_pct", 0.0)),
            "offset_pct": float(p.get("be_offset_pct", 0.0)),
        },
        "trailing": {
            "enabled": bool(p.get("trail_mode", "none") != "none"),
            "mode": p.get("trail_mode", "none"),
            "activation_pct": float(p.get("trail_activation_pct", 0.0)),
            "dist_atr": float(p.get("trail_dist_atr", 0.0)),
        },
        "mtf_filter": {
            "enabled": bool(m and m.get("enabled")),
            "mode": m.get("mode", "none") if m else "none",
        },
        "validation": info["validation"],
    }


def build_scanner_config(assets_info, portfolio, cfg, quick=False):
    assets = {}
    for info in assets_info:
        assets[info["symbol"]] = _asset_config(info)
    global_cfg = {
        "warmup_bars": int(cfg.get("warmup_bars", 300)),
        "max_positions": 5,
        "top_k_per_day": 5,
        "ranking_method": "score_ascending",
        "risk_per_trade": 0.01,
        "min_pf_oos": float(cfg.get("acceptance", {}).get("min_pf_oos", 1.2)),
        "require_mtf": False,
        "require_profit_lock": False,
        "modes": {
            "manual": {"selection": "all_signals", "top_k": None,
                       "explainability": True},
            "automatic": {"selection": "top_k_per_day", "top_k": 5,
                          "max_positions": 5},
        },
    }
    return {
        "meta": {
            "version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": "scanner_lab.py",
            "days": int(cfg.get("days", 30)),
            "exchange": cfg.get("exchange", "auto"),
            "quick": bool(quick),
            "lab_min_trades": int((cfg.get("lab") or {}).get("min_trades", 30)),
        },
        "global": global_cfg,
        "assets": assets,
        "portfolio_summary": portfolio,
    }


# ══════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════
def _min_trades(cfg):
    try:
        v = int((cfg.get("lab") or {}).get("min_trades", 30))
    except Exception:
        v = 30
    return max(5, v)


def _min_oos_trades(cfg):
    try:
        v = int((cfg.get("lab") or {}).get("min_oos_trades", 10))
    except Exception:
        v = 10
    return max(1, v)


def _lab_csv_rows(symbol, tf, stage, variants, base=None):
    rows = []
    for v in variants:
        p = v.get("params") or base or {}
        rows.append({
            "symbol": symbol, "timeframe": tf, "stage": stage,
            "label": v.get("label"),
            "threshold": p.get("threshold"),
            "sl_mode": p.get("sl_mode"), "sl_value": p.get("sl_value"),
            "tp_mode": p.get("tp_mode"), "tp_value": p.get("tp_value"),
            "be_trigger_pct": p.get("be_trigger_pct"),
            "be_offset_pct": p.get("be_offset_pct"),
            "trail_mode": p.get("trail_mode"),
            "trail_activation_pct": p.get("trail_activation_pct"),
            "trail_dist_atr": p.get("trail_dist_atr"),
            "n_is": v["is"].get("N"), "pf_is": v["is"].get("PF"),
            "exp_is": v["is"].get("Exp_bps"),
            "n_oos": v["oos"].get("N"), "pf_oos": v["oos"].get("PF"),
            "exp_oos": v["oos"].get("Exp_bps"),
            "score": v.get("score"),
        })
    return rows


# ══════════════════════════════════════════════════════════════════════════
# RUN FULL LAB
# ══════════════════════════════════════════════════════════════════════════
def run_full_lab(symbols=None, days=None, timeframes=None, exchange=None,
                 quick=False, output_dir=None, config_out=None, cfg=None,
                 min_trades=None):
    cfg = cfg or load_config()
    if days is not None:
        cfg["days"] = int(days)
    if exchange:
        cfg["exchange"] = exchange
    if symbols:
        cfg["symbols"] = list(symbols)
    if timeframes:
        cfg["timeframes"] = list(timeframes)
    if min_trades is not None:
        cfg.setdefault("lab", {})["min_trades"] = int(min_trades)
    if quick:
        cfg["optimization"]["max_bars"] = min(
            int(cfg["optimization"].get("max_bars", 200)), 120)
        cfg.setdefault("wfo", {})["n_folds"] = 3

    min_tr = _min_trades(cfg)
    min_oos_tr = _min_oos_trades(cfg)

    output_dir = output_dir or os.path.join(RESULTS_DIR, "scanner_lab")
    os.makedirs(output_dir, exist_ok=True)
    config_out = config_out or os.path.join(BASE_DIR, "scanner_config.yaml")

    dna_rows = []
    results_rows = []
    assets_info = []
    best_trades = []

    for sym in cfg["symbols"]:
        head(f"ASSET {sym}", 78)
        df_base = fetch_recent(sym, cfg["days"], interval="1m",
                               exchange=cfg["exchange"])
        if df_base is None or len(df_base) < cfg["warmup_bars"] + 200:
            log("datos insuficientes", RED)
            continue

        entry_tfs = [t for t in cfg["timeframes"]
                     if t in ("1m", "3m", "5m", "15m", "30m", "1h", "4h")]
        if quick:
            entry_tfs = entry_tfs[:2]
        if not entry_tfs:
            entry_tfs = ["1m"]

        best_entry = None
        for tf in entry_tfs:
            df_tf = df_base.reset_index(drop=True) if tf == "1m" \
                else resample_tf(df_base, tf)
            if df_tf is None or len(df_tf) < cfg["warmup_bars"] + 150:
                continue
            ad = AssetData(sym, df_tf, cfg, tf_name=tf)

            thr_cfg = float(cfg["score_threshold"])
            eff_thr, thr_adjusted = _effective_threshold(ad, cfg, min_tr)
            if thr_adjusted:
                log(f"  {tf}: umbral adaptado {thr_cfg:.1f} → {eff_thr:.2f} "
                    f"(para N>={min_tr})", GRAY)

            base_init = {
                "threshold": eff_thr,
                "sl_mode": "atr", "sl_value": 2.0,
                "tp_mode": "rr", "tp_value": 1.5,
                "be_trigger_pct": 0.0, "be_offset_pct": 0.0,
                "trail_mode": "none", "trail_activation_pct": 0.0,
                "trail_dist_atr": 0.0,
            }
            grid = [{**base_init, **g} for g in _lab_grid(quick=quick)]
            best, results, best_any = optimize_on_range(
                ad, ad.warmup, ad.split, grid, cfg,
                min_trades=min_tr, keep_trades=True)

            used_fallback = False
            if best is None:
                if best_any is not None and int(best_any.get("N", 0)) >= 5:
                    best = best_any
                    used_fallback = True
                    log(f"  {tf}: sin configs con N>={min_tr}; mejor esfuerzo "
                        f"N={best.get('N')} PF={best.get('PF')}", YELLOW)
                else:
                    log(f"  {tf}: sin configs con N>={min_tr}", YELLOW)
                    continue

            oos_m, _ = evaluate_on(ad, ad.split, ad.n, best["_params"], cfg)
            if int(oos_m.get("N", 0)) >= min_oos_tr:
                rank_key = (1, _rank_score(oos_m, min_oos_tr))
            else:
                rank_key = (0, _rank_score(best, min_tr))
            log(f"  {tf}: IS PF={best.get('PF')} N={best.get('N')} | "
                f"OOS PF={oos_m.get('PF')} N={oos_m.get('N')} | "
                f"thr={float(best['_params'].get('threshold', eff_thr)):.2f}",
                GRAY)
            if best_entry is None or rank_key > best_entry["rank"]:
                best_entry = {"tf": tf, "ad": ad, "best": best,
                              "results": results, "oos": oos_m,
                              "rank": rank_key, "fallback": used_fallback}

        if best_entry is None:
            log(f"{sym}: sin timeframe válido", RED)
            continue

        ad = best_entry["ad"]
        base_p = dict(best_entry["best"]["_params"])
        tf = best_entry["tf"]
        used_fallback = bool(best_entry.get("fallback"))

        # ── Labs secuenciales ─────────────────────────────────────────────
        head(f"LABS — {sym} [{tf}]", 78)

        thr_lab = _thr_lab(ad, base_p, cfg, quick)
        if thr_lab["best"] is not None:
            base_p = dict(thr_lab["best"]["params"])

        tp = _tp_lab(ad, base_p, cfg, quick)
        if tp["best"]:
            base_p = dict(tp["best"]["params"])
        sl = _sl_lab(ad, base_p, cfg, quick)
        if sl["best"]:
            base_p = dict(sl["best"]["params"])
        pl = _pl_lab(ad, base_p, cfg, quick)
        if pl["best"]:
            base_p = dict(pl["best"]["params"])
        tr = _trailing_lab(ad, base_p, cfg, quick)
        if tr["best"]:
            base_p = dict(tr["best"]["params"])
        mtf_lab = _mtf_lab(ad, base_p, cfg, quick)

        # ── Elección MTF (solo si mejora OOS >5% y conserva N) ────────────
        mtf_chosen = None
        mtf_none = next((v for v in mtf_lab["variants"] if v["label"] == "none"),
                        None)
        if mtf_lab["best"] and mtf_lab["best"]["label"] != "none":
            cand = mtf_lab["best"]
            if (mtf_none is not None and cand["oos"].get("N", 0) >= 10
                    and _safe_pf(cand["oos"]) > _safe_pf(mtf_none["oos"]) * 1.05
                    and cand["oos"]["N"] >= 0.5 * mtf_none["oos"].get("N", 1)):
                mtf_chosen = cand
        if mtf_chosen is None:
            mtf_chosen = mtf_none
        mask = mtf_chosen["mask"] \
            if mtf_chosen and mtf_chosen["label"] != "none" else None

        # ── Evaluación final ──────────────────────────────────────────────
        m_is, _ = evaluate_on(ad, ad.warmup, ad.split, base_p, cfg, mask)
        m_oos, oos_trades = evaluate_on(ad, ad.split, ad.n, base_p, cfg, mask)
        full_trades = simulate_on(ad, ad.warmup, ad.n, base_p, cfg, mask)
        m_full = compute_metrics(full_trades,
                                 days=_days_between(ad, ad.warmup, ad.n))

        # ── Validación: WFO lab, MC, bootstrap, PBO, DSR ──────────────────
        wfo = wfo_lab(ad, base_p, cfg, min_is_trades=min_tr,
                      min_oos_trades=min_oos_tr, quick=quick)
        mc = monte_carlo(full_trades, n_iter=200 if quick else 500)
        bs = bootstrap(full_trades, n_iter=200 if quick else 500)

        pbo = None
        try:
            nets_list = []
            for r in best_entry["results"]:
                if r.get("N", 0) >= 30 and len(r.get("_nets", [])) >= 30:
                    nets_list.append(np.asarray(r["_nets"], dtype=float))
            if len(nets_list) >= 2:
                T = min(len(x) for x in nets_list)
                mat = np.column_stack([x[:T] for x in nets_list])
                pbo = compute_pbo_cscv(mat, S=10)
        except Exception:
            pbo = None

        dsr = None
        try:
            nets_full = np.array([t["net"] for t in full_trades], dtype=float)
            if len(nets_full) > 5:
                sr = float(nets_full.mean() / max(nets_full.std(), 1e-9))
                dsr = deflated_sharpe(
                    sr, n_trials=max(len(best_entry["results"]), 1),
                    T=len(nets_full))
        except Exception:
            dsr = None

        # ── DNA ───────────────────────────────────────────────────────────
        mtf_ctx = None
        if mtf_chosen and mtf_chosen["label"] != "none":
            df_h = resample_tf(ad.df, mtf_chosen["htf"])
            mtf_ctx = _htf_arrays(ad.df, df_h,
                                  float(base_p.get("threshold", ad.threshold)),
                                  _interval_minutes(mtf_chosen["htf"]))
            mtf_ctx["htf"] = mtf_chosen["htf"]
        dna = build_dna(ad, full_trades, ad.warmup, base_p, mtf_ctx=mtf_ctx)
        dna_rows.extend(dna)
        best_trades.extend(dna)

        # ── Aprobación ────────────────────────────────────────────────────
        acc = cfg.get("acceptance", {}) or {}
        min_pf_oos = float(acc.get("min_pf_oos", 1.2))
        max_pbo = float(acc.get("max_pbo", 0.5))
        min_dsr = float(acc.get("min_dsr", 0.0))

        pf_oos = _safe_pf(m_oos)
        n_oos = int(m_oos.get("N", 0))
        approved = True
        reasons = []
        if used_fallback:
            approved = False
            reasons.append("below_min_trades (fallback N>=5)")
        if n_oos < min_oos_tr:
            approved = False
            reasons.append(f"N_oos={n_oos} < {min_oos_tr}")
        if pf_oos < min_pf_oos:
            approved = False
            reasons.append(f"PF_oos={pf_oos} < {min_pf_oos}")
        if pbo is not None and pbo > max_pbo:
            approved = False
            reasons.append(f"PBO={pbo:.2f} > {max_pbo}")
        if dsr is not None and dsr < min_dsr:
            approved = False
            reasons.append(f"DSR={dsr:.2f} < {min_dsr}")

        info = {
            "symbol": sym,
            "timeframe": tf,
            "htf": mtf_chosen["htf"] if mtf_chosen and mtf_chosen["label"] != "none" else None,
            "threshold": float(base_p.get("threshold", cfg["score_threshold"])),
            "direction": cfg.get("direction", "SHORT"),
            "params": {k: v for k, v in base_p.items() if k != "direction"},
            "mtf": ({"enabled": True, "mode": mtf_chosen["label"],
                     "htf": mtf_chosen["htf"]}
                    if mtf_chosen and mtf_chosen["label"] != "none"
                    else {"enabled": False, "mode": "none"}),
            "approved": bool(approved),
            "validation": {
                "n_trades": int(m_full.get("N", 0)),
                "pf_oos": round(pf_oos, 3),
                "wr_oos": round(float(m_oos.get("WR", 0.0)), 2),
                "n_oos": n_oos,
                "exp_oos": round(float(m_oos.get("Exp_bps", 0.0)), 3),
                "dd_oos": round(float(m_oos.get("DD", 0.0)), 2),
                "pf_is": round(_safe_pf(m_is), 3),
                "n_is": int(m_is.get("N", 0)),
                "pbo": (round(pbo, 3) if pbo is not None else None),
                "dsr": (round(dsr, 3) if dsr is not None else None),
                "mc_pf_p05": mc.get("PF_p05"),
                "bootstrap_exp_p05": bs.get("Exp_p05"),
                "wfo_consistency": (wfo.get("summary", {}) or {}).get(
                    "consistency", "UNKNOWN"),
                "below_min_trades": bool(used_fallback),
                "approved": bool(approved),
                "reason": ("OK" if approved else "; ".join(reasons)),
            },
            "metrics": {"is": _slim(m_is), "oos": _slim(m_oos),
                        "full": _slim(m_full)},
            "labs": {"threshold": thr_lab["best"]["label"] if thr_lab["best"] else None,
                     "tp": tp["best"]["label"] if tp["best"] else None,
                     "sl": sl["best"]["label"] if sl["best"] else None,
                     "pl": pl["best"]["label"] if pl["best"] else None,
                     "trailing": tr["best"]["label"] if tr["best"] else None},
            "wfo": wfo.get("summary", {}) if isinstance(wfo, dict) else {},
        }
        assets_info.append(info)

        # ── CSV de resultados ─────────────────────────────────────────────
        for stage, lab in (("tp", tp), ("sl", sl), ("pl", pl), ("trailing", tr)):
            results_rows.extend(_lab_csv_rows(sym, tf, stage, lab["variants"]))
        results_rows.extend(_lab_csv_rows(sym, tf, "mtf", mtf_lab["variants"],
                                          base=base_p))

        log(f"{sym} [{tf}] → approved={approved} PF_OOS={pf_oos} N_OOS={n_oos} "
            f"PBO={pbo} DSR={dsr}", GREEN if approved else YELLOW)

    # ── Portfolio simulation ──────────────────────────────────────────────
    head("SCANNER PORTFOLIO SIMULATION", 78)
    portfolio = {}
    if best_trades:
        for k in (1, 3, 5, 10):
            portfolio[f"top_{k}"] = simulate_scanner_portfolio(best_trades, top_k=k)
        portfolio["all"] = simulate_scanner_portfolio(best_trades, top_k=10 ** 6)

    # ── Config YAML ───────────────────────────────────────────────────────
    port_summary = {k: (v.get("metrics", {}) or {}) for k, v in portfolio.items()}
    scanner_cfg = build_scanner_config(assets_info, port_summary, cfg, quick=quick)
    with open(config_out, "w", encoding="utf-8") as f:
        yaml.safe_dump(_clean(scanner_cfg), f, allow_unicode=True,
                       sort_keys=False)
    log(f"Config escrita en {config_out}", GREEN)

    # ── Report JSON ───────────────────────────────────────────────────────
    ranked = sorted(assets_info, key=lambda x: -x["validation"]["pf_oos"])
    best_k = portfolio.get("top_5") or {}
    equity = best_k.get("equity", [])
    pf_by_hour = (best_k.get("metrics", {}) or {}).get("pf_by_hour", {})
    pf_by_day = (best_k.get("metrics", {}) or {}).get("pf_by_day", {})

    report = {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {"days": cfg.get("days"), "exchange": cfg.get("exchange"),
                   "threshold": cfg.get("score_threshold"),
                   "min_trades": min_tr, "quick": quick},
        "assets": assets_info,
        "asset_ranking": [
            {"symbol": a["symbol"], "approved": a["approved"],
             "pf_oos": a["validation"]["pf_oos"],
             "wr_oos": a["validation"]["wr_oos"],
             "n_oos": a["validation"]["n_oos"],
             "timeframe": a["timeframe"],
             "threshold": a["threshold"]}
            for a in ranked
        ],
        "portfolio": port_summary,
        "equity_curve": equity,
        "pf_by_hour": pf_by_hour,
        "pf_by_day": pf_by_day,
        "best_config": _clean(scanner_cfg["assets"]),
    }
    report_path = os.path.join(output_dir, "research_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(_clean(report), f, indent=2, ensure_ascii=False)
    log(f"Report escrita en {report_path}", GREEN)

    # ── CSVs ──────────────────────────────────────────────────────────────
    if dna_rows:
        pd.DataFrame(dna_rows, columns=DNA_COLUMNS).to_csv(
            os.path.join(output_dir, "trade_knowledge_database.csv"), index=False)
    if results_rows:
        pd.DataFrame(results_rows).to_csv(
            os.path.join(output_dir, "scanner_results.csv"), index=False)

    # ── Consola final ─────────────────────────────────────────────────────
    head("TOP CONFIGURACIÓN DEL SCANNER", 78)
    for a in ranked:
        v = a["validation"]
        p = a["params"]
        print(f"  Activo: {a['symbol']}")
        print(f"  TF: {a['timeframe']} / {a['htf'] or '—'}")
        print(f"  Threshold: {a['threshold']:.2f}")
        print(f"  PF OOS: {v['pf_oos']}   WR: {v['wr_oos']}%   N OOS: {v['n_oos']}")
        print(f"  TP: {p.get('tp_mode')} {p.get('tp_value')}    "
              f"SL: {p.get('sl_mode')} {p.get('sl_value')}")
        print(f"  Profit Lock: {p.get('be_trigger_pct')} / {p.get('be_offset_pct')}")
        print(f"  Trailing: {p.get('trail_mode')} "
              f"act={p.get('trail_activation_pct')} "
              f"dist={p.get('trail_dist_atr')}")
        print(f"  MTF: {a['mtf'].get('mode')}  {a['mtf'].get('htf') or ''}")
        print(f"  Aprobado: {'SÍ' if a['approved'] else 'NO'}  ({v['reason']})")
        print()

    return report


def _slim(m):
    keys = ["N", "WR", "PF", "Exp_bps", "DD", "Sharpe", "Sortino",
            "AvgBars", "Profit_net_pct", "CAGR", "Concentration"]
    return {k: m.get(k) for k in keys}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Scanner Lab")
    p.add_argument("--symbols", default=None)
    p.add_argument("--days", type=int, default=None)
    p.add_argument("--timeframes", default=None)
    p.add_argument("--exchange", default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--min-trades", type=int, default=None)
    args = p.parse_args()
    run_full_lab(
        symbols=args.symbols.split(",") if args.symbols else None,
        days=args.days,
        timeframes=args.timeframes.split(",") if args.timeframes else None,
        exchange=args.exchange,
        quick=args.quick,
        min_trades=args.min_trades,
    )
