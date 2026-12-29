#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""streamlit_scanner.py — Dashboard del scanner de producción."""
from __future__ import annotations

import os
import json
import pandas as pd
import streamlit as st

from scanner_engine import load_config, scan_market

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "scanner_config.yaml")
LAB_DIR = os.path.join(ROOT, "results", "scanner_lab")

st.set_page_config(page_title="WagnerJunkToys Scanner", layout="wide")
st.title("🔍 Scanner de Producción")

cfg = None
if os.path.exists(CONFIG_PATH):
    try:
        cfg = load_config(CONFIG_PATH)
    except Exception as e:
        st.error(f"Error cargando config: {e}")
else:
    st.error("No existe `scanner_config.yaml`. Ejecutá: `python run_scanner.py lab`")

if cfg:
    meta = cfg.get("meta", {}) or {}
    assets = cfg.get("assets", {}) or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Versión", meta.get("version", "?"))
    c2.metric("Generado", str(meta.get("generated_at", "?"))[:19])
    c3.metric("Activos", len(assets))
    c4.metric("Aprobados", sum(1 for a in assets.values() if a.get("enabled")))

    with st.sidebar:
        st.header("Escaneo")
        mode = st.selectbox("Modo", ["manual", "automatic"])
        top_k = st.number_input("Top K (automático)", 1, 20, 5)
        lookback = st.number_input("Barras a revisar", 1, 10, 2)
        run = st.button("🔍 Escanear mercado", use_container_width=True)

    if run:
        with st.spinner("Analizando mercado..."):
            st.session_state["scan"] = scan_market(
                cfg, mode=mode, top_k=int(top_k), lookback=int(lookback)
            )

    out = st.session_state.get("scan")
    if out:
        st.subheader(f"Señales actuales — {out['mode']} ({out['n_signals']})")
        rows = []
        for s in out["signals"]:
            pl = s.get("profit_lock", {}) or {}
            tr = s.get("trailing", {}) or {}
            rows.append({
                "Activo": s["symbol"], "Dirección": s["direction"],
                "TF": s["timeframe"], "Score": s["score"],
                "Confianza": s["confidence"], "Entrada": s["entry"],
                "TP": s["tp"], "SL": s["sl"],
                "Profit Lock": (f"{pl.get('trigger_pct')}/{pl.get('offset_pct')}"
                                if pl.get("enabled") else "—"),
                "Trailing": (f"{tr.get('mode')} {tr.get('activation_pct')}%"
                             if tr.get("enabled") else "—"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.subheader("Explicación de señales")
        for s in out["signals"]:
            with st.expander(f"{s['symbol']} · {s['direction']} · score {s['score']}"):
                st.write(f"**Motivo:** {s['reason']}")
                st.write("**Indicadores:**")
                st.json(s["indicators"])
                if s.get("mtf_context"):
                    st.write("**Contexto MTF:**")
                    st.json(s["mtf_context"])

        if out.get("errors"):
            st.warning("Errores en algunos activos:")
            st.json(out["errors"])

    # ── Panel laboratorio ────────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Laboratorio")
    report_path = os.path.join(LAB_DIR, "research_report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        ranking = report.get("asset_ranking", [])
        if ranking:
            st.write("**Ranking de activos**")
            rdf = pd.DataFrame(ranking)
            st.bar_chart(rdf.set_index("symbol")["pf_oos"])
            st.dataframe(rdf, use_container_width=True, hide_index=True)

        pf_hour = report.get("pf_by_hour", {})
        if pf_hour:
            st.write("**PF por hora UTC**")
            hdf = pd.DataFrame([
                {"hour": k, "PF": v.get("PF")} for k, v in pf_hour.items()
            ]).sort_values("hour")
            hdf["PF"] = pd.to_numeric(hdf["PF"], errors="coerce")
            st.bar_chart(hdf.set_index("hour")["PF"])

        equity = report.get("equity_curve", [])
        if equity:
            st.write("**Equity curve (portfolio top-5)**")
            edf = pd.DataFrame(equity)
            edf["t"] = pd.to_datetime(edf["t"])
            st.line_chart(edf.set_index("t")["equity"])

        port = report.get("portfolio", {})
        if port:
            st.write("**Resumen de portfolio**")
            rows = []
            for k, v in port.items():
                rows.append({
                    "modo": k, "N": v.get("N"), "PF": v.get("PF"),
                    "WR": v.get("WR"), "Exp_bps": v.get("Exp_bps"),
                    "DD": v.get("DD"), "trades/día": v.get("trades_per_day"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Aún no hay reporte de laboratorio. Ejecutá `python run_scanner.py lab`.")
