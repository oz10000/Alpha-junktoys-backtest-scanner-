"""Próximo cierre de vela y próxima evaluación del scanner (cron */15)."""
from __future__ import annotations
import math
from datetime import datetime, timedelta, timezone
from typing import Optional
import pandas as pd
from .artifacts import AssetRecord

_TF_MIN = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240,
           "6h": 360, "8h": 480, "12h": 720, "1d": 1440, "1w": 10080}


def _next(timeframe: str, now: Optional[datetime] = None) -> tuple[datetime, float]:
    now = now or datetime.now(timezone.utc)
    minutes = _TF_MIN[timeframe]
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    total = (now - epoch).total_seconds() / 60.0
    next_total = math.ceil(total / minutes) * minutes
    next_dt = epoch + timedelta(minutes=next_total)
    return next_dt, max(0.0, (next_dt - now).total_seconds() / 60.0)


def build_next_trade_table(records: list[AssetRecord], now: Optional[datetime] = None) -> pd.DataFrame:
    approved = [r for r in records if r.approved]
    if not approved:
        return pd.DataFrame()
    grouped = {}
    for rec in approved:
        grouped.setdefault((rec.symbol, rec.timeframe), []).append(rec)
    rows = []
    for (symbol, tf), recs in grouped.items():
        best = max(recs, key=lambda r: (r.exp_oos or -1e9, r.pf_oos or -1e9))
        candle_dt, candle_min = _next(tf, now)
        scan_dt, scan_min = _next("15m", now)
        rows.append({
            "Activo": symbol, "Timeframe": tf,
            "Próximo_cierre_vela_UTC": candle_dt.strftime("%Y-%m-%d %H:%M"),
            "Minutos_para_cierre": round(candle_min, 2),
            "Próxima_evaluación_scanner_UTC": scan_dt.strftime("%Y-%m-%d %H:%M"),
            "Minutos_para_evaluación": round(scan_min, 2),
            "Mejor_PF": best.pf_oos, "Mejor_Exp": best.exp_oos,
        })
    return pd.DataFrame(rows)
