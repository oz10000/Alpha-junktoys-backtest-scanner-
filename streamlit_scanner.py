#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
streamlit_scanner.py — Dashboard del scanner de producción (v2).

v2 (cambios respecto a v1):
  · Auto-scan al cargar: no requiere click para ver señales.
  · Barra de progreso durante el escaneo (usa progress_cb del engine).
  · Diagnóstico por activo SIEMPRE visible: score actual vs umbral,
    distancia, estado, barras descargadas, error.
  · Banner claro cuando 0 señales ("el scan corrió y devolvió 0").
  · Aviso explícito si hay activos con enabled=true pero approved=false.
  · Tabla de diagnóstico ordenable + resumen de distribución de scores.
  · Sección de laboratorio con comparación manual vs automático.
  · Fallback si falta research_report.json: mensaje semánticamente correcto.
"""
from __future__ import annotations

import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from scanner_engine import load_config, scan_market

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "scanner_config.yaml")
LAB_DIR = os.path.join(ROOT, "results", "scanner_lab")

st.set_page_config(
    page_title="Wagner Junk Toys Scanner",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════
# CARGAR CONFIG
# ══════════════════════════════════════════════════════════════════════════
if not os.path.exists(CONFIG_PATH):
    st.error("⛔ No existe `scanner_config.yaml`. "
             "Ejecutá `python run_scanner.py lab` para generarlo.")
    st.stop()

try:
    cfg = load_config(CONFIG_PATH)
except Exception as e:
    st.error(f"⛔ No se pudo cargar la config: {e}")
    st.stop()

meta = cfg.get("meta", {}) or {}
assets = cfg.get("assets", {}) or {}

n_total = len(assets)
n_enabled = sum(1 for a in assets.values() if a.get("enabled"))
n_approved = sum(1 for a in assets.values()
                 if (a.get("validation") or {}).get("approved") is True)


# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
st.title("🔍 Wagner Junk Toys Scanner")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Versión config", meta.get("version", "?"))
c2.metric("Generada", str(meta.get("generated_at", "?"))[:19])
c3.metric("Activos", n_total)
c4.metric("Aprobados", f"{n_approved}/{n_total}",
          delta=f"{n_enabled - n_approved}" if n_enabled != n_approved else None,
          delta_color="off")


# ══════════════════════════════════════════════════════════════════════════
# AVISOS SOBRE EL YAML
# ══════════════════════════════════════════════════════════════════════════
enabled_not_approved = [
    sym for sym, a in assets.items()
    if a.get("enabled") and (a.get("validation") or {}).get("approved") is False
]
if enabled_not_approved:
    st.warning(
        f"⚠️ **{len(enabled_not_approved)} activo(s) con `enabled: true` "
        f"pero `validation.approved: false`** serán saltados por el engine. "
        f"Esto puede ser la causa de \"0 señales\": "
        f"`{', '.join(enabled_not_approved[:5])}"
        f"{'...' if len(enabled_not_approved) > 5 else ''}`. "
        f"Revisá la coherencia del YAML o re-generalo con el lab."
    )

approved_not_enabled = [
    sym for sym, a in assets.items()
    if not a.get("enabled") and (a.get("validation") or {}).get("approved") is True
]
if approved_not_enabled:
    st.info(
        f"ℹ️ **{len(approved_not_enabled)} activo(s) aprobados pero con "
        f"`enabled: false`**. No se escanean. "
        f"`{', '.join(approved_not_enabled[:5])}"
        f"{'...' if len(approved_not_enabled) > 5 else ''}`"
    )


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR — CONTROLES
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Control del escaneo")
    mode = st.selectbox(
        "Modo",
        ["manual", "automatic"],
        index=0,
        help="Manual: todas las señales. Automático: top-K por confianza.",
    )
    top_k = st.number_input(
        "Top K (solo automático)",
        min_value=1, max_value=20, value=5,
    )
    lookback = st.number_input(
        "Barras a revisar",
        min_value=1, max_value=10, value=2,
        help="Cuántas barras recientes revisar para disparar señales.",
    )

    run_click = st.button(
        "🔍 Re-escanear",
        use_container_width=True,
        type="primary",
    )

    st.divider()
    if st.session_state.get("scan_result"):
        ts = st.session_state["scan_result"].get("generated_at", "")
        st.caption(f"Último escaneo: {ts[:19]}")
    if st.session_state.get("scan_error"):
        st.error(f"Último error: {st.session_state['scan_error']}")


# ══════════════════════════════════════════════════════════════════════════
# AUTO-SCAN
# ══════════════════════════════════════════════════════════════════════════
if "scan_result" not in st.session_state:
    st.session_state["scan_result"] = None
if "scan_error" not in st.session_state:
    st.session_state["scan_error"] = None

needs_scan = st.session_state["scan_result"] is None or run_click

if needs_scan:
    progress_bar = st.progress(0, text="Iniciando escaneo...")

    def _cb(i, total, sym):
        pct = (i + 1) / total if total > 0 else 1.0
        progress_bar.progress(min(pct, 1.0), text=f"Escaneando {sym} ({i+1}/{total})")

    try:
        st.session_state["scan_result"] = scan_market(
            cfg,
            mode=mode,
            top_k=int(top_k),
            lookback=int(lookback),
            progress_cb=_cb,
        )
        st.session_state["scan_error"] = None
    except Exception as e:
        st.session_state["scan_error"] = f"{type(e).__name__}: {e}"
        st.session_state["scan_result"] = None
    finally:
        progress_bar.empty()

out = st.session_state["scan_result"]

if st.session_state["scan_error"]:
    st.error(f"⛔ Error en el escaneo: {st.session_state['scan_error']}")
    st.stop()

if out is None:
    st.info("Presioná **🔍 Re-escanear** para ejecutar el escaneo.")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════
# BANNER DE ESTADO
# ══════════════════════════════════════════════════════════════════════════
n_sig = out.get("n_signals", 0)
n_scanned = out.get("n_scanned", 0)
skipped = out.get("skipped_unapproved", [])
errors = out.get("errors", [])
mode_shown = out.get("mode", "manual")

if n_sig > 0:
    st.success(
        f"✅ **{n_sig} señal(es)** en modo **{mode_shown}** · "
        f"{n_scanned} activos escaneados · "
        f"{len(skipped)} saltados (no aprobados)"
    )
else:
    st.info(
        f"ℹ️ **Escaneo ejecutado** en modo **{mode_shown}** · "
        f"**{n_scanned} activos escaneados** · **0 señales** en este momento. "
        f"Esto es normal: el DOG Score tiene distribución ≈N(50, 11) y "
        f"los umbrales optimizados (~15–25) están en la cola izquierda "
        f"(~0.3–3% de las barras). Ver diagnóstico abajo."
    )

if skipped:
    st.caption(
        f"⏭️ Saltados (validation.approved=false): "
        f"`{', '.join(skipped[:10])}"
        f"{'...' if len(skipped) > 10 else ''}`"
    )

if errors:
    with st.expander(f"⚠️ {len(errors)} error(es) durante el escaneo"):
        st.json(errors)


# ══════════════════════════════════════════════════════════════════════════
# SECCIÓN 1 — SEÑALES ACTIVAS
# ══════════════════════════════════════════════════════════════════════════
if n_sig > 0:
    st.subheader(f"📡 Señales activas ({n_sig})")

    rows = []
    for s in out["signals"]:
        pl = s.get("profit_lock", {}) or {}
        tr = s.get("trailing", {}) or {}
        rows.append({
            "Activo": s["symbol"],
            "Dir": s["direction"],
            "TF": s["timeframe"],
            "Score": s["score"],
            "Confianza": s["confidence"],
            "Entrada": s["entry"],
            "TP": s["tp"],
            "SL": s["sl"],
            "Profit Lock": (f"{pl.get('trigger_pct')}/{pl.get('offset_pct')}"
                            if pl.get("enabled") else "—"),
            "Trailing": (f"{tr.get('mode')} {tr.get('activation_pct')}%"
                         if tr.get("enabled") else "—"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("📖 Explicación de señales")
    for s in out["signals"]:
        title = (f"{s['symbol']} · {s['direction']} · "
                 f"score {s['score']} · conf {s['confidence']}")
        with st.expander(title):
            ca, cb = st.columns(2)
            with ca:
                st.write("**Motivo**")
                st.write(s.get("reason", ""))
                st.write("**Gestión**")
                st.json({
                    "entry": s["entry"],
                    "tp": s["tp"],
                    "sl": s["sl"],
                    "profit_lock": s.get("profit_lock"),
                    "trailing": s.get("trailing"),
                })
            with cb:
                st.write("**Indicadores en la señal**")
                st.json(s.get("indicators", {}))
                if s.get("mtf_context"):
                    st.write("**Contexto MTF**")
                    st.json(s["mtf_context"])


# ══════════════════════════════════════════════════════════════════════════
# SECCIÓN 2 — DIAGNÓSTICO POR ACTIVO (SIEMPRE VISIBLE)
# ══════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("🔬 Diagnóstico por activo (qué está pasando ahora)")

per_asset = out.get("per_asset", {})

if not per_asset:
    st.warning("No hay diagnóstico por activo. "
               "Puede que la config no tenga activos aprobados/enabled.")
else:
    def _estado(d):
        if d.get("error"):
            return "❌ Error"
        if d.get("n_signals", 0) > 0:
            return "✅ SEÑAL"
        dist = d.get("distance")
        if dist is None:
            return "— Sin datos"
        if dist <= 0:
            return "🔵 Sobre umbral"
        if dist <= 3:
            return "🟢 Muy cerca (≤3)"
        if dist <= 7:
            return "🟡 Cerca (≤7)"
        if dist <= 15:
            return "🟠 Moderado (≤15)"
        return "⚪ Lejos (>15)"

    rows = []
    for sym, d in per_asset.items():
        rows.append({
            "Activo": sym,
            "TF": d.get("timeframe", "?"),
            "Score actual": d.get("score_last") if d.get("score_last") is not None else "—",
            "Umbral": d.get("threshold") if d.get("threshold") is not None else "—",
            "Distancia": d.get("distance") if d.get("distance") is not None else "—",
            "Estado": _estado(d),
            "Barras": d.get("fetched_bars", 0),
            "Error": (d.get("error") or "")[:50],
        })

    df_diag = pd.DataFrame(rows).sort_values(
        "Distancia", key=lambda c: c.fillna(9999), na_position="last"
    )
    st.dataframe(df_diag, use_container_width=True, hide_index=True)

    # Resumen de distribución
    scores = [d["score_last"] for d in per_asset.values()
              if d.get("score_last") is not None]
    if scores:
        arr = np.array(scores)
        with st.expander("📊 Resumen de la distribución de scores"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Con datos", len(scores))
            c2.metric("Score medio", f"{arr.mean():.2f}")
            c3.metric("Score mínimo", f"{arr.min():.2f}")
            c4.metric("Score mediana", f"{np.median(arr):.2f}")

            st.caption(
                "💡 Distribución esperada del DOG Score: ≈N(50, 11). "
                "Los umbrales optimizados (~15–25) corresponden a "
                "la cola izquierda (−2.3σ a −2.8σ). "
                "Que todos los activos estén lejos del umbral "
                "es el comportamiento normal."
            )


# ══════════════════════════════════════════════════════════════════════════
# SECCIÓN 3 — LABORATORIO (si existe research_report.json)
# ══════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("📊 Laboratorio")

report_path = os.path.join(LAB_DIR, "research_report.json")

if os.path.exists(report_path):
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception as e:
        st.error(f"Error cargando `research_report.json`: {e}")
        report = None

    if report:
        # Ranking de activos
        ranking = report.get("asset_ranking", [])
        if ranking:
            st.write("**Ranking de activos**")
            rdf = pd.DataFrame(ranking)
            st.dataframe(rdf, use_container_width=True, hide_index=True)

            # Gráfico PF OOS
            if "pf_oos" in rdf.columns and "symbol" in rdf.columns:
                chart_data = rdf[["symbol", "pf_oos"]].copy()
                chart_data["pf_oos"] = pd.to_numeric(
                    chart_data["pf_oos"], errors="coerce")
                st.bar_chart(chart_data.set_index("symbol")["pf_oos"])

        # Comparación manual vs automático
        portfolio = report.get("portfolio", {})
        if portfolio:
            st.write("**Comparación de modos (evidencia del laboratorio)**")
            prow = []
            for k in ["top_1", "top_3", "top_5", "top_10", "all"]:
                if k in portfolio:
                    m = portfolio[k]
                    label = ("all (manual)" if k == "all"
                             else k.replace("top_", "top-") + " (autom.)")
                    prow.append({
                        "Modo": label,
                        "N": m.get("N"),
                        "PF": m.get("PF"),
                        "WR %": m.get("WR"),
                        "Exp bps": m.get("Exp_bps"),
                        "DD %": m.get("DD"),
                        "Trades/día": m.get("trades_per_day"),
                    })
            if prow:
                st.dataframe(pd.DataFrame(prow),
                             use_container_width=True, hide_index=True)
                st.caption(
                    "💡 **top-K** aproxima el modo automático; **all** "
                    "aproxima el modo manual. Si top-5 tiene mayor PF/WR "
                    "que all, la selección añade valor."
                )

        # PF por hora
        pf_hour = report.get("pf_by_hour", {})
        if pf_hour:
            st.write("**PF por hora UTC**")
            hdf = pd.DataFrame([
                {"hour": int(k), "PF": v.get("PF"), "N": v.get("N")}
                for k, v in pf_hour.items()
                if v.get("PF") is not None
            ]).sort_values("hour")
            hdf["PF"] = pd.to_numeric(hdf["PF"], errors="coerce")
            if not hdf.empty:
                st.bar_chart(hdf.set_index("hour")["PF"])

        # Equity
        equity = report.get("equity_curve", [])
        if equity:
            st.write("**Equity curve (portfolio top-5 simulado)**")
            edf = pd.DataFrame(equity)
            edf["t"] = pd.to_datetime(edf["t"], errors="coerce")
            edf = edf.dropna(subset=["t"]).sort_values("t")
            if not edf.empty:
                st.line_chart(edf.set_index("t")["equity"])
else:
    st.warning(
        "📄 **No encontré `results/scanner_lab/research_report.json`.** "
        "La configuración `scanner_config.yaml` está cargada (arriba se ven "
        f"los {n_total} activos y los {n_approved} aprobados), pero las "
        "métricas de laboratorio no están en el repo. "
        "Subí la carpeta `results/scanner_lab/` completa para verlas. "
        "**No es necesario volver a ejecutar el lab.**"
    )
