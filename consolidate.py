"""Tablas consolidadas: aprobados, descartados, ranking, historial, estabilidad, MTF."""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Optional
import numpy as np, pandas as pd
from .artifacts import AssetRecord


def _compact_params(p: dict) -> str:
    p = p or {}
    return (f"tp={p.get('tp_mode')}:{p.get('tp_value')} | "
            f"sl={p.get('sl_mode')}:{p.get('sl_value')} | "
            f"pl={p.get('be_trigger_pct')}/{p.get('be_offset_pct')} | "
            f"trail={p.get('trail_mode')}:{p.get('trail_activation_pct')}/{p.get('trail_dist_atr')}")


def build_approved_assets_table(records: list[AssetRecord]) -> pd.DataFrame:
    approved = [r for r in records if r.approved]
    if not approved:
        return pd.DataFrame()
    grouped = defaultdict(list)
    for rec in approved:
        grouped[(rec.symbol, rec.timeframe)].append(rec)
    rows = []
    for (symbol, tf), recs in grouped.items():
        best = max(recs, key=lambda r: (r.exp_oos or -1e9, r.pf_oos or -1e9))
        pf = [r.pf_oos for r in recs if r.pf_oos is not None]
        exp = [r.exp_oos for r in recs if r.exp_oos is not None]
        pbo = [r.pbo for r in recs if r.pbo is not None]
        rows.append({
            "Activo": symbol, "Timeframe": tf,
            "Long": "Sí" if best.direction.upper() == "LONG" else "No",
            "Short": "Sí" if best.direction.upper() == "SHORT" else "No",
            "PF": best.pf_oos, "WR": best.validation.get("wr_oos"),
            "Expectancy": best.exp_oos, "Drawdown": best.validation.get("dd_oos"),
            "Trades": best.validation.get("n_trades"), "PBO": best.pbo,
            "DSR": best.validation.get("dsr"), "Robustness": best.wfo_consistency,
            "Parámetros": _compact_params(best.params),
            "Runner": best.run_number, "Fecha": best.created_at.strftime("%Y-%m-%d %H:%M"),
            "Artifact": best.artifact_name, "Runs": len(recs),
            "PF_std": float(np.std(pf)) if pf else None,
            "Exp_std": float(np.std(exp)) if exp else None,
            "PBO_medio": float(np.mean(pbo)) if pbo else None,
        })
    return pd.DataFrame(rows)


def build_discarded_table(records: list[AssetRecord]) -> pd.DataFrame:
    grouped = defaultdict(list)
    for rec in records:
        grouped[(rec.symbol, rec.timeframe)].append(rec)
    rows = []
    for (symbol, tf), recs in grouped.items():
        if any(r.approved for r in recs):
            continue
        latest = max(recs, key=lambda r: r.created_at)
        rows.append({
            "Activo": symbol, "Timeframe": tf, "Runs": len(recs),
            "Último_motivo": latest.validation.get("reason"),
            "PF_oos": latest.pf_oos, "Exp_oos": latest.exp_oos,
            "PBO": latest.pbo, "WFO": latest.wfo_consistency,
            "Runner": latest.run_number,
            "Fecha": latest.created_at.strftime("%Y-%m-%d %H:%M"),
        })
    return pd.DataFrame(rows)


def build_ranking(approved: pd.DataFrame) -> pd.DataFrame:
    if approved.empty:
        return approved
    df = approved.sort_values(by=["Expectancy", "PF"], ascending=False, na_position="last").reset_index(drop=True)
    df.insert(0, "Ranking", range(1, len(df) + 1))
    return df


def build_history(records: list[AssetRecord], symbol: str, timeframe: str) -> pd.DataFrame:
    subset = [r for r in records if r.symbol == symbol and r.timeframe == timeframe]
    subset.sort(key=lambda r: r.created_at)
    return pd.DataFrame([{
        "Fecha": r.created_at.strftime("%Y-%m-%d %H:%M"), "Runner": r.run_number,
        "Aprobado": r.approved, "PF_oos": r.pf_oos, "Exp_oos": r.exp_oos,
        "PBO": r.pbo, "WR_oos": r.validation.get("wr_oos"),
        "Trades": r.validation.get("n_trades"), "WFO": r.wfo_consistency,
        "Motivo": r.validation.get("reason"),
    } for r in subset])


def build_stability_table(records: list[AssetRecord]) -> pd.DataFrame:
    grouped = defaultdict(list)
    for rec in records:
        grouped[(rec.symbol, rec.timeframe)].append(rec)
    rows = []
    for (symbol, tf), recs in grouped.items():
        pf = [r.pf_oos for r in recs if r.pf_oos is not None]
        exp = [r.exp_oos for r in recs if r.exp_oos is not None]
        pbo = [r.pbo for r in recs if r.pbo is not None]
        wfo = [r.wfo_consistency for r in recs if r.wfo_consistency]
        rows.append({
            "Activo": symbol, "Timeframe": tf, "Runs": len(recs),
            "Aprobados": len([r for r in recs if r.approved]),
            "Tasa_aprobación": len([r for r in recs if r.approved]) / len(recs),
            "PF_medio": float(np.mean(pf)) if pf else None,
            "PF_std": float(np.std(pf)) if pf else None,
            "Exp_medio": float(np.mean(exp)) if exp else None,
            "Exp_std": float(np.std(exp)) if exp else None,
            "PBO_medio": float(np.mean(pbo)) if pbo else None,
            "WFO_moda": Counter(wfo).most_common(1)[0][0] if wfo else None,
        })
    return pd.DataFrame(rows)


_TF_ORDER = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "1w"]


def build_mtf_table(records: list[AssetRecord], min_pf_oos: float = 1.2) -> pd.DataFrame:
    approved = [r for r in records if r.approved]
    if not approved:
        return pd.DataFrame()
    grouped = defaultdict(list)
    for rec in approved:
        grouped[rec.symbol].append(rec)
    rows = []
    for symbol, recs in grouped.items():
        tfs = sorted({r.timeframe for r in recs}, key=lambda t: (_TF_ORDER.index(t) if t in _TF_ORDER else 99))
        pf = [r.pf_oos for r in recs if r.pf_oos is not None]
        exp = [r.exp_oos for r in recs if r.exp_oos is not None]
        pbo = [r.pbo for r in recs if r.pbo is not None]
        wfo = [r.wfo_consistency for r in recs if r.wfo_consistency]
        all_pf = all((r.pf_oos or 0) >= min_pf_oos for r in recs)
        all_pbo = all((r.pbo or 1) <= 0.5 for r in recs)
        worst_wfo = min(wfo, key=lambda x: {"HIGH": 4, "MEDIUM": 3, "LOW": 2}.get((x or "").upper(), 0), default="UNKNOWN")
        n = len(tfs)
        if n >= 3 and all_pf and all_pbo and worst_wfo.upper() in ("HIGH", "MEDIUM"):
            conf = "Alta"
        elif n >= 2 and all_pf and all_pbo:
            conf = "Media"
        else:
            conf = "Baja"
        rows.append({
            "Activo": symbol, "Timeframes_aprobados": ", ".join(tfs),
            "N_timeframes": n,
            "PF_mediano": float(np.median(pf)) if pf else None,
            "PF_mínimo": min(pf) if pf else None,
            "Exp_mediano": float(np.median(exp)) if exp else None,
            "PBO_máximo": max(pbo) if pbo else None,
            "WFO_peor": worst_wfo, "Confianza_MTF": conf,
        })
    return pd.DataFrame(rows)


def select_best_timeframe(records: list[AssetRecord]) -> dict[str, AssetRecord]:
    grouped = defaultdict(list)
    for rec in records:
        grouped[rec.symbol].append(rec)
    selected = {}
    for symbol, recs in grouped.items():
        approved = [r for r in recs if r.approved] or recs
        selected[symbol] = max(approved, key=lambda r: (r.exp_oos or -1e9, r.pf_oos or -1e9, -(r.pbo or 1)))
    return selected
