#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_engine.py — Motor de producción del scanner (v2).

Lee scanner_config.yaml, analiza el mercado actual y devuelve señales
para ejecución manual o automática. No ejecuta backtesting.

v2 (cambios):
  · analyze_asset_with_diag(): devuelve (signals, diag) donde diag SIEMPRE
    trae el estado del activo (score actual, distancia al umbral, error)
    aunque no haya señal. Permite que el dashboard responda "¿qué está
    pasando ahora?" cuando n_signals == 0.
  · scan_market(): añade per_asset, n_scanned, progress_cb para barra de
    progreso en Streamlit.
  · analyze_asset(): wrapper retro-compatible sobre analyze_asset_with_diag.
"""
from __future__ import annotations

import os
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

from WagnerJunkToys4 import (
    fetch_recent, compute_dog_score, resample_tf, _interval_minutes,
)
from scanner_lab import build_indicator_frame, _htf_arrays


def load_config(path=None):
    path = path or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "scanner_config.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe {path}. Ejecutá: python run_scanner.py lab")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _days_for(bars, tf_minutes):
    return max(2, int(math.ceil(bars * tf_minutes / 1440.0)) + 1)


def _htf_context(df, htf, threshold):
    try:
        df_h = resample_tf(df, htf)
    except Exception:
        return None
    if df_h is None or len(df_h) < 50:
        return None
    h = _htf_arrays(df, df_h, threshold, _interval_minutes(htf))
    h["htf"] = htf
    return h


def _is_approved(acfg):
    """Solo se escanean activos con validación aprobada.
    Si el config no tiene bloque `validation` (config legacy) se permite.
    Si `validation.approved` es False explícitamente → se ignora.
    """
    val = acfg.get("validation")
    if isinstance(val, dict) and val.get("approved") is False:
        return False
    return True


def _f(v):
    try:
        v = float(v)
        return None if not np.isfinite(v) else round(v, 6)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATION (núcleo)
# ══════════════════════════════════════════════════════════════════════════
def _generate_signals_from(df, score, atr_arr, comps, asset_cfg,
                           global_cfg, threshold, lookback, warmup):
    """Genera señales a partir de df + score ya computados.
    No hace fetch; el caller se encarga de eso.
    """
    ind = build_indicator_frame(
        df, atr_arr, {"indicators": global_cfg.get("indicators", {})})
    signals_mask = score < threshold

    mtf_cfg = asset_cfg.get("mtf_filter", {}) or {}
    htf = asset_cfg.get("htf")
    ctx = _htf_context(df, htf, threshold) \
        if (htf and mtf_cfg.get("enabled")) else None
    mtf_mode = mtf_cfg.get("mode", "none")

    n = len(df)
    out = []
    for i in range(max(warmup, n - lookback), n):
        if not signals_mask[i]:
            continue
        if ctx is not None:
            if mtf_mode == "score" and not (
                    ctx["valid"][i] and ctx["score"][i] < threshold):
                continue
            if mtf_mode == "trend" and not (
                    ctx["valid"][i] and ctx["trend"][i] == -1):
                continue
            if mtf_mode == "score+trend" and not (
                ctx["valid"][i] and ctx["score"][i] < threshold
                and ctx["trend"][i] == -1
            ):
                continue
            if mtf_mode == "score+trend+adx" and not (
                ctx["valid"][i] and ctx["score"][i] < threshold
                and ctx["trend"][i] == -1 and ctx["adx"][i] > 20
            ):
                continue

        entry = float(df["close"].iloc[i])
        a = float(atr_arr[i])
        if not (a > 0):
            continue

        sl_cfg = asset_cfg.get("sl", {"type": "atr", "value": 2.0})
        if sl_cfg.get("type") == "atr":
            sl_price = entry + float(sl_cfg["value"]) * a
        else:
            sl_price = entry * (1.0 + float(sl_cfg["value"]) / 100.0)
        risk = sl_price - entry
        if risk <= 0:
            continue

        tp_cfg = asset_cfg.get("tp", {"type": "rr", "value": 1.5})
        if tp_cfg.get("type") == "rr":
            tp_price = entry - float(tp_cfg["value"]) * risk
        else:
            tp_price = entry * (1.0 - float(tp_cfg["value"]) / 100.0)

        pl_cfg = asset_cfg.get("profit_lock", {}) or {}
        pl_info = {"enabled": bool(pl_cfg.get("enabled", False))}
        if pl_info["enabled"]:
            tr = float(pl_cfg.get("trigger_pct", 0.5))
            off = float(pl_cfg.get("offset_pct", 0.2))
            pl_info.update({
                "trigger_pct": tr, "offset_pct": off,
                "trigger_price": entry * (1.0 - tr / 100.0),
                "lock_price": entry * (1.0 - off / 100.0),
            })

        tr_cfg = asset_cfg.get("trailing", {}) or {}
        tr_info = {"enabled": bool(tr_cfg.get("enabled", False))}
        if tr_info["enabled"]:
            tr_info.update({
                "mode": tr_cfg.get("mode", "activation"),
                "activation_pct": float(tr_cfg.get("activation_pct", 0.5)),
                "dist_atr": float(tr_cfg.get("dist_atr", 1.2)),
                "activation_price": entry * (
                    1.0 - float(tr_cfg.get("activation_pct", 0.5)) / 100.0),
            })

        strength = max(0.0, min(1.0,
                                (threshold - score[i]) / max(threshold, 1e-9)))
        conf = 50.0 + 40.0 * strength
        reasons = [f"score {score[i]:.1f} < {threshold:.1f}"]
        mtf_ctx_out = None
        if ctx is not None:
            tval = ctx["trend"][i]
            aval = ctx["adx"][i]
            if tval == -1:
                conf += 5.0
                reasons.append(f"HTF {htf} trend=down")
            if aval > 20:
                conf += 5.0
                reasons.append(f"HTF ADX={aval:.1f} > 20")
            mtf_ctx_out = {
                "htf": htf, "score": float(ctx["score"][i]),
                "trend": float(tval), "adx": float(aval),
            }

        out.append({
            "symbol": asset_cfg.get("symbol", "?"),
            "direction": asset_cfg.get("direction", "SHORT"),
            "timeframe": asset_cfg.get("timeframe", "5m"),
            "score": round(float(score[i]), 2),
            "confidence": round(min(100.0, conf), 1),
            "entry": round(entry, 8),
            "tp": round(tp_price, 8),
            "sl": round(sl_price, 8),
            "profit_lock": pl_info,
            "trailing": tr_info,
            "reason": " | ".join(reasons),
            "indicators": {
                "rsi": _f(ind["rsi"].iloc[i]),
                "macd_hist": _f(ind["macd_hist"].iloc[i]),
                "atr": _f(ind["atr"].iloc[i]),
                "atr_pct": _f(ind["atr_pct"].iloc[i]),
                "adx": _f(ind["adx"].iloc[i]),
                "ema9": _f(ind["ema9"].iloc[i]),
                "ema21": _f(ind["ema21"].iloc[i]),
                "ema50": _f(ind["ema50"].iloc[i]),
                "williams_r": _f(ind["williams_r"].iloc[i]),
            },
            "mtf_context": mtf_ctx_out,
            "timestamp": str(df["timestamp"].iloc[i]),
        })
    return out


# ══════════════════════════════════════════════════════════════════════════
# ANALYZE WITH DIAGNOSTIC (nuevo)
# ══════════════════════════════════════════════════════════════════════════
def analyze_asset_with_diag(asset_cfg, global_cfg, lookback=2):
    """
    Analiza un activo y devuelve (signals, diag).

    diag SIEMPRE contiene el estado del activo aunque no haya señal:
      · symbol, timeframe, threshold
      · score_last   → score de la última barra
      · distance     → threshold − score_last (>0: falta caer; <0: ya pasó)
      · n_signals    → cantidad de señales generadas
      · fetched_bars → cantidad de barras descargadas
      · error        → None si OK, string si falló
    """
    sym = asset_cfg.get("symbol", "?")
    tf = asset_cfg.get("timeframe", "5m")
    warmup = int(global_cfg.get("warmup_bars", 300))
    bars_needed = warmup + lookback + 60
    days = _days_for(bars_needed, _interval_minutes(tf))
    threshold = float(asset_cfg.get("threshold", 20.0))

    diag = {
        "symbol": sym,
        "timeframe": tf,
        "threshold": threshold,
        "score_last": None,
        "distance": None,
        "n_signals": 0,
        "fetched_bars": 0,
        "error": None,
    }

    try:
        df = fetch_recent(sym, days, interval=tf,
                          exchange=global_cfg.get("exchange", "auto"))
    except Exception as e:
        diag["error"] = f"fetch: {type(e).__name__}: {e}"
        return [], diag

    if df is None or df.empty:
        diag["error"] = "sin datos"
        return [], diag

    diag["fetched_bars"] = len(df)

    if len(df) < warmup + 20:
        diag["error"] = f"datos insuficientes: {len(df)} < {warmup + 20}"
        return [], diag

    try:
        score, atr_arr, comps = compute_dog_score(df)
    except Exception as e:
        diag["error"] = f"score: {type(e).__name__}: {e}"
        return [], diag

    score = np.asarray(score, dtype=float)
    atr_arr = np.asarray(atr_arr, dtype=float)

    if len(score) > 0 and np.isfinite(score[-1]):
        diag["score_last"] = round(float(score[-1]), 2)
        diag["distance"] = round(threshold - float(score[-1]), 2)

    signals = _generate_signals_from(
        df, score, atr_arr, comps, asset_cfg, global_cfg,
        threshold, lookback, warmup,
    )
    diag["n_signals"] = len(signals)
    return signals, diag


def analyze_asset(asset_cfg, global_cfg, lookback=2):
    """Wrapper retro-compatible: devuelve solo signals."""
    signals, _ = analyze_asset_with_diag(
        asset_cfg, global_cfg, lookback=lookback)
    return signals


def rank_signals(signals, top_k=5, max_positions=None):
    ranked = sorted(signals,
                    key=lambda s: (-s.get("confidence", 0.0), s["score"]))
    out = []
    seen = set()
    for s in ranked:
        if s["symbol"] in seen:
            continue
        out.append(s)
        seen.add(s["symbol"])
        if len(out) >= top_k:
            break
    if max_positions:
        out = out[:int(max_positions)]
    return out


def scan_market(config, mode="manual", top_k=None, lookback=2,
                progress_cb=None):
    """
    Escanea el mercado completo.

    progress_cb: callable(i, total, symbol) opcional para barra de progreso.
    Devuelve dict con: mode, generated_at, n_signals, n_scanned,
                      signals, per_asset, errors, skipped_unapproved.
    """
    assets = config.get("assets", {}) or {}
    global_cfg = config.get("global", {}) or {}
    signals = []
    per_asset = {}
    errors = []
    skipped = []

    items = list(assets.items())
    total = len(items)

    for i, (sym, acfg) in enumerate(items):
        if progress_cb:
            progress_cb(i, total, sym)

        if not acfg.get("enabled", False):
            continue
        if not _is_approved(acfg):
            skipped.append(sym)
            continue

        acfg2 = dict(acfg)
        acfg2["symbol"] = sym

        try:
            sigs, diag = analyze_asset_with_diag(
                acfg2, global_cfg, lookback=lookback)
            signals.extend(sigs)
            per_asset[sym] = diag
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            errors.append({"symbol": sym, "error": err})
            per_asset[sym] = {
                "symbol": sym,
                "timeframe": acfg.get("timeframe", "?"),
                "threshold": acfg.get("threshold"),
                "score_last": None,
                "distance": None,
                "n_signals": 0,
                "fetched_bars": 0,
                "error": err,
            }

    if progress_cb:
        progress_cb(total, total, "done")

    signals.sort(key=lambda s: s["score"])
    if mode == "automatic":
        k = top_k or (global_cfg.get("modes", {})
                      .get("automatic", {}) or {}).get("top_k", 5)
        signals = rank_signals(signals, top_k=int(k),
                               max_positions=global_cfg.get("max_positions"))

    return {
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_signals": len(signals),
        "n_scanned": len(per_asset),
        "signals": signals,
        "per_asset": per_asset,
        "errors": errors,
        "skipped_unapproved": skipped,
    }


if __name__ == "__main__":
    cfg = load_config()
    out = scan_market(cfg, mode="manual")
    print(f"Señales: {out['n_signals']} · "
          f"activos escaneados: {out['n_scanned']} · "
          f"saltados (no aprobados): {len(out['skipped_unapproved'])}")
    for s in out["signals"]:
        print(f"  {s['symbol']:<12} {s['direction']:<6} "
              f"score={s['score']:<6} conf={s['confidence']:<5} "
              f"entry={s['entry']} tp={s['tp']} sl={s['sl']}")
