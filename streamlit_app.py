"""
Scanner Assistant 2 — versión consolidada en UN SOLO ARCHIVO.
Compatible con Streamlit Cloud. Sin imports relativos. Sin paquetes propios.
Dependencias: streamlit, requests, pyyaml, pandas, numpy.
"""
import base64
import io
import json
import math
import os
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yaml

API = "https://api.github.com"


# ═══════════════════════════════════════════════════════════════
# TIPOS
# ═══════════════════════════════════════════════════════════════

@dataclass
class RunArtifact:
    run_id: int
    run_number: int
    workflow_name: str
    created_at: datetime
    artifact_id: int
    artifact_name: str
    size_in_bytes: int


@dataclass
class AssetRecord:
    symbol: str
    timeframe: str
    htf: Optional[str]
    threshold: float
    direction: str
    params: dict
    mtf: dict
    approved: bool
    validation: dict
    metrics: dict
    labs: dict
    wfo: dict
    config_meta: dict
    run_id: int
    run_number: int
    workflow_name: str
    created_at: datetime
    artifact_name: str
    artifact_id: int

    @property
    def exp_oos(self) -> Optional[float]:
        v = self.validation.get("exp_oos")
        return float(v) if v is not None else None

    @property
    def pf_oos(self) -> Optional[float]:
        v = self.validation.get("pf_oos")
        return float(v) if v is not None else None

    @property
    def pbo(self) -> Optional[float]:
        v = self.validation.get("pbo")
        return float(v) if v is not None else None

    @property
    def wfo_consistency(self) -> Optional[str]:
        return self.validation.get("wfo_consistency")


def _parse_gh_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


# ═══════════════════════════════════════════════════════════════
# GITHUB CLIENT
# ═══════════════════════════════════════════════════════════════

class GitHubClient:
    def __init__(self, token, owner, repo):
        self.owner = owner
        self.repo = repo
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "scanner-assistant/2.0",
        })

    def _get(self, path, params=None, timeout=60):
        r = self.session.get(f"{API}{path}", params=params, timeout=timeout)
        r.raise_for_status()
        return r

    def _put(self, path, body, timeout=60):
        r = self.session.put(f"{API}{path}", json=body, timeout=timeout)
        r.raise_for_status()
        return r

    def _post(self, path, body, timeout=60):
        r = self.session.post(f"{API}{path}", json=body, timeout=timeout)
        r.raise_for_status()
        return r

    def list_workflow_runs(self, workflow_file, created_from=None, created_to=None,
                           time_from=None, time_to=None,
                           run_number_min=None, run_number_max=None, per_page=100):
        params = {"per_page": per_page}
        path = f"/repos/{self.owner}/{self.repo}/actions/workflows/{workflow_file}/runs"
        page = 1
        while True:
            params["page"] = page
            data = self._get(path, params).json()
            runs = data.get("workflow_runs", [])
            if not runs:
                break
            for run in runs:
                created = _parse_gh_dt(run["created_at"])
                if created_from and created < created_from:
                    continue
                if created_to and created > created_to:
                    continue
                if time_from and created.time() < time_from:
                    continue
                if time_to and created.time() > time_to:
                    continue
                if run_number_min is not None and run.get("run_number", 0) < run_number_min:
                    continue
                if run_number_max is not None and run.get("run_number", 0) > run_number_max:
                    continue
                yield run
            if len(runs) < per_page:
                break
            page += 1

    def list_artifacts_for_run(self, run_id):
        path = f"/repos/{self.owner}/{self.repo}/actions/runs/{run_id}/artifacts"
        return self._get(path, {"per_page": 100}).json().get("artifacts", [])

    def iter_artifacts(self, workflow_file, artifact_name_contains=None, **filters):
        for run in self.list_workflow_runs(workflow_file, **filters):
            created = _parse_gh_dt(run["created_at"])
            for art in self.list_artifacts_for_run(run["id"]):
                if art.get("expired"):
                    continue
                if artifact_name_contains and artifact_name_contains.lower() not in art["name"].lower():
                    continue
                yield RunArtifact(
                    run_id=run["id"],
                    run_number=run.get("run_number", run["id"]),
                    workflow_name=run.get("name") or workflow_file,
                    created_at=created,
                    artifact_id=art["id"],
                    artifact_name=art["name"],
                    size_in_bytes=art.get("size_in_bytes", 0),
                )

    def download_artifact(self, artifact_id):
        path = f"/repos/{self.owner}/{self.repo}/actions/artifacts/{artifact_id}/zip"
        return self.session.get(f"{API}{path}", timeout=300).content

    def update_repo_file(self, path, content, message, branch="main"):
        url = f"/repos/{self.owner}/{self.repo}/contents/{path}"
        sha = None
        try:
            r = self._get(url, {"ref": branch})
            sha = r.json().get("sha")
        except requests.HTTPError:
            pass
        body = {
            "message": message,
            "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        if sha:
            body["sha"] = sha
        return self._put(url, body).json()

    def dispatch_workflow(self, workflow_file, ref="main", inputs=None):
        path = f"/repos/{self.owner}/{self.repo}/actions/workflows/{workflow_file}/dispatches"
        body = {"ref": ref}
        if inputs:
            body["inputs"] = inputs
        self._post(path, body)


# ═══════════════════════════════════════════════════════════════
# PARSEO
# ═══════════════════════════════════════════════════════════════

def _find_member(zf, basename):
    for name in zf.namelist():
        if name.split("/")[-1] == basename:
            return name
    return None


def parse_artifact_zip(zip_bytes, run_artifact):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        config_name = _find_member(zf, "scanner_config.yaml")
        report_name = _find_member(zf, "research_report.json")
        if not report_name:
            raise ValueError(f"{run_artifact.artifact_name} sin research_report.json")
        config = yaml.safe_load(zf.read(config_name)) if config_name else {}
        report = json.loads(zf.read(report_name))

    config_meta = config.get("meta", {}) or {}
    records = []
    for asset in report.get("assets", []):
        symbol = asset["symbol"]
        config_asset = (config.get("assets") or {}).get(symbol, {})
        validation = asset.get("validation") or config_asset.get("validation") or {}
        approved = bool(asset.get("approved", validation.get("approved", False)))
        records.append(AssetRecord(
            symbol=symbol,
            timeframe=asset.get("timeframe", ""),
            htf=asset.get("htf"),
            threshold=float(asset.get("threshold", 0.0)),
            direction=asset.get("direction", "SHORT"),
            params=asset.get("params", {}) or {},
            mtf=asset.get("mtf", {}) or {},
            approved=approved,
            validation=validation,
            metrics=asset.get("metrics", {}) or {},
            labs=asset.get("labs", {}) or {},
            wfo=asset.get("wfo", {}) or {},
            config_meta=config_meta,
            run_id=run_artifact.run_id,
            run_number=run_artifact.run_number,
            workflow_name=run_artifact.workflow_name,
            created_at=run_artifact.created_at,
            artifact_name=run_artifact.artifact_name,
            artifact_id=run_artifact.artifact_id,
        ))
    return records


# ═══════════════════════════════════════════════════════════════
# CONSOLIDACIÓN
# ═══════════════════════════════════════════════════════════════

def _compact_params(p):
    p = p or {}
    return (
        f"tp={p.get('tp_mode')}:{p.get('tp_value')} | "
        f"sl={p.get('sl_mode')}:{p.get('sl_value')} | "
        f"pl={p.get('be_trigger_pct')}/{p.get('be_offset_pct')} | "
        f"trail={p.get('trail_mode')}:{p.get('trail_activation_pct')}/{p.get('trail_dist_atr')}"
    )


def build_approved_table(records):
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
            "Activo": symbol,
            "Timeframe": tf,
            "Long": "Sí" if best.direction.upper() == "LONG" else "No",
            "Short": "Sí" if best.direction.upper() == "SHORT" else "No",
            "PF": best.pf_oos,
            "WR": best.validation.get("wr_oos"),
            "Expectancy": best.exp_oos,
            "Drawdown": best.validation.get("dd_oos"),
            "Trades": best.validation.get("n_trades"),
            "PBO": best.pbo,
            "DSR": best.validation.get("dsr"),
            "Robustness": best.wfo_consistency,
            "Parámetros": _compact_params(best.params),
            "Runner": best.run_number,
            "Run ID": best.run_id,
            "Workflow": best.workflow_name,
            "Fecha": best.created_at.strftime("%Y-%m-%d %H:%M"),
            "Artifact": best.artifact_name,
            "Runs": len(recs),
            "PF_std": float(np.std(pf)) if pf else None,
            "Exp_std": float(np.std(exp)) if exp else None,
            "PBO_medio": float(np.mean(pbo)) if pbo else None,
        })
    return pd.DataFrame(rows)


def build_discarded_table(records):
    grouped = defaultdict(list)
    for rec in records:
        grouped[(rec.symbol, rec.timeframe)].append(rec)
    rows = []
    for (symbol, tf), recs in grouped.items():
        if any(r.approved for r in recs):
            continue
        latest = max(recs, key=lambda r: r.created_at)
        rows.append({
            "Activo": symbol,
            "Timeframe": tf,
            "Runs": len(recs),
            "Último_motivo": latest.validation.get("reason"),
            "PF_oos": latest.pf_oos,
            "Exp_oos": latest.exp_oos,
            "PBO": latest.pbo,
            "WFO": latest.wfo_consistency,
            "Runner": latest.run_number,
            "Fecha": latest.created_at.strftime("%Y-%m-%d %H:%M"),
        })
    return pd.DataFrame(rows)


def build_ranking(approved_df):
    if approved_df.empty:
        return approved_df
    df = approved_df.sort_values(
        by=["Expectancy", "PF"], ascending=False, na_position="last"
    ).reset_index(drop=True)
    df.insert(0, "Ranking", range(1, len(df) + 1))
    return df


def build_history(records, symbol, timeframe):
    subset = [r for r in records if r.symbol == symbol and r.timeframe == timeframe]
    subset.sort(key=lambda r: r.created_at)
    return pd.DataFrame([{
        "Fecha": r.created_at.strftime("%Y-%m-%d %H:%M"),
        "Runner": r.run_number,
        "Run ID": r.run_id,
        "Aprobado": r.approved,
        "PF_oos": r.pf_oos,
        "Exp_oos": r.exp_oos,
        "PBO": r.pbo,
        "WR_oos": r.validation.get("wr_oos"),
        "Trades": r.validation.get("n_trades"),
        "WFO": r.wfo_consistency,
        "Motivo": r.validation.get("reason"),
    } for r in subset])


def build_stability_table(records):
    grouped = defaultdict(list)
    for rec in records:
        grouped[(rec.symbol, rec.timeframe)].append(rec)
    rows = []
    for (symbol, tf), recs in grouped.items():
        pf = [r.pf_oos for r in recs if r.pf_oos is not None]
        exp = [r.exp_oos for r in recs if r.exp_oos is not None]
        pbo = [r.pbo for r in recs if r.pbo is not None]
        wfo = [r.wfo_consistency for r in recs if r.wfo_consistency]
        n_approved = len([r for r in recs if r.approved])
        rows.append({
            "Activo": symbol,
            "Timeframe": tf,
            "Runs": len(recs),
            "Aprobados": n_approved,
            "Tasa_aprobación": n_approved / len(recs) if recs else 0.0,
            "PF_medio": float(np.mean(pf)) if pf else None,
            "PF_std": float(np.std(pf)) if pf else None,
            "Exp_medio": float(np.mean(exp)) if exp else None,
            "Exp_std": float(np.std(exp)) if exp else None,
            "PBO_medio": float(np.mean(pbo)) if pbo else None,
            "WFO_moda": Counter(wfo).most_common(1)[0][0] if wfo else None,
        })
    return pd.DataFrame(rows)


_TF_ORDER = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "1w"]
_WFO_RANK = {"HIGH": 4, "MEDIUM": 3, "LOW": 2, "UNKNOWN": 1}


def build_mtf_table(records, min_pf_oos=1.2):
    approved = [r for r in records if r.approved]
    if not approved:
        return pd.DataFrame()
    grouped = defaultdict(list)
    for rec in approved:
        grouped[rec.symbol].append(rec)
    rows = []
    for symbol, recs in grouped.items():
        tfs = sorted(
            {r.timeframe for r in recs},
            key=lambda t: _TF_ORDER.index(t) if t in _TF_ORDER else 99,
        )
        pf = [r.pf_oos for r in recs if r.pf_oos is not None]
        exp = [r.exp_oos for r in recs if r.exp_oos is not None]
        pbo = [r.pbo for r in recs if r.pbo is not None]
        wfo = [r.wfo_consistency for r in recs if r.wfo_consistency]
        all_pf = all((r.pf_oos or 0) >= min_pf_oos for r in recs)
        all_pbo = all((r.pbo or 1) <= 0.5 for r in recs)
        worst_wfo = min(wfo, key=lambda x: _WFO_RANK.get((x or "").upper(), 0), default="UNKNOWN")
        n = len(tfs)
        if n >= 3 and all_pf and all_pbo and _WFO_RANK.get(worst_wfo.upper(), 0) >= 3:
            conf = "Alta"
        elif n >= 2 and all_pf and all_pbo:
            conf = "Media"
        else:
            conf = "Baja"
        rows.append({
            "Activo": symbol,
            "Timeframes_aprobados": ", ".join(tfs),
            "N_timeframes": n,
            "PF_mediano": float(np.median(pf)) if pf else None,
            "PF_mínimo": min(pf) if pf else None,
            "Exp_mediano": float(np.median(exp)) if exp else None,
            "PBO_máximo": max(pbo) if pbo else None,
            "WFO_peor": worst_wfo,
            "Confianza_MTF": conf,
        })
    return pd.DataFrame(rows)


def select_best_timeframe(records):
    grouped = defaultdict(list)
    for rec in records:
        grouped[rec.symbol].append(rec)
    selected = {}
    for symbol, recs in grouped.items():
        approved = [r for r in recs if r.approved] or recs
        selected[symbol] = max(
            approved,
            key=lambda r: (r.exp_oos or -1e9, r.pf_oos or -1e9, -(r.pbo or 1)),
        )
    return selected


# ═══════════════════════════════════════════════════════════════
# YAML
# ═══════════════════════════════════════════════════════════════

def default_config():
    return {
        "meta": {
            "version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": "scanner_assistant_v2",
            "days": 365,
            "exchange": "auto",
            "quick": False,
            "lab_min_trades": 30,
        },
        "global": {
            "warmup_bars": 300,
            "max_positions": 5,
            "top_k_per_day": 5,
            "ranking_method": "score_ascending",
            "risk_per_trade": 0.01,
            "min_pf_oos": 1.2,
            "require_mtf": False,
            "require_profit_lock": False,
        },
        "modes": {
            "manual": {"selection": "all_signals", "top_k": None, "explainability": True},
            "automatic": {"selection": "top_k_per_day", "top_k": 5, "max_positions": 5},
        },
        "assets": {},
    }


def asset_from_record(rec):
    p = rec.params or {}
    return {
        "enabled": bool(rec.approved),
        "timeframe": rec.timeframe,
        "htf": rec.htf,
        "threshold": rec.threshold,
        "direction": rec.direction,
        "tp": {"type": p.get("tp_mode", "rr"), "value": p.get("tp_value", 0.0)},
        "sl": {"type": p.get("sl_mode", "atr"), "value": p.get("sl_value", 0.0)},
        "profit_lock": {
            "enabled": float(p.get("be_trigger_pct", 0)) > 0,
            "trigger_pct": p.get("be_trigger_pct", 0.0),
            "offset_pct": p.get("be_offset_pct", 0.0),
        },
        "trailing": {
            "enabled": p.get("trail_mode", "none") != "none",
            "mode": p.get("trail_mode", "none"),
            "activation_pct": p.get("trail_activation_pct", 0.0),
            "dist_atr": p.get("trail_dist_atr", 0.0),
        },
        "mtf_filter": {
            "enabled": bool((rec.mtf or {}).get("enabled", False)),
            "mode": (rec.mtf or {}).get("mode", "none"),
        },
        "validation": dict(rec.validation),
    }


def build_config(records):
    config = default_config()
    if records:
        meta = records[0].config_meta or {}
        for k in ("days", "exchange", "quick", "lab_min_trades"):
            if k in meta:
                config["meta"][k] = meta[k]
    for symbol, rec in select_best_timeframe(records).items():
        config["assets"][symbol] = asset_from_record(rec)
    return config


def dump_yaml(config):
    return yaml.safe_dump(
        config, sort_keys=False, default_flow_style=False, allow_unicode=True
    )


# ═══════════════════════════════════════════════════════════════
# TIME UTILS
# ═══════════════════════════════════════════════════════════════

_TF_MIN = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360,
    "8h": 480, "12h": 720, "1d": 1440, "1w": 10080,
}


def _next_close(tf, now=None):
    now = now or datetime.now(timezone.utc)
    if tf not in _TF_MIN:
        return now, 0.0
    minutes = _TF_MIN[tf]
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    total = (now - epoch).total_seconds() / 60.0
    next_total = math.ceil(total / minutes) * minutes
    next_dt = epoch + timedelta(minutes=next_total)
    return next_dt, max(0.0, (next_dt - now).total_seconds() / 60.0)


def build_next_trade_table(records, now=None):
    approved = [r for r in records if r.approved]
    if not approved:
        return pd.DataFrame()
    grouped = {}
    for rec in approved:
        grouped.setdefault((rec.symbol, rec.timeframe), []).append(rec)
    rows = []
    for (symbol, tf), recs in grouped.items():
        best = max(recs, key=lambda r: (r.exp_oos or -1e9, r.pf_oos or -1e9))
        candle_dt, candle_min = _next_close(tf, now)
        scan_dt, scan_min = _next_close("15m", now)
        rows.append({
            "Activo": symbol,
            "Timeframe": tf,
            "Próximo_cierre_vela_UTC": candle_dt.strftime("%Y-%m-%d %H:%M"),
            "Minutos_para_cierre": round(candle_min, 2),
            "Próxima_evaluación_scanner_UTC": scan_dt.strftime("%Y-%m-%d %H:%M"),
            "Minutos_para_evaluación": round(scan_min, 2),
            "Mejor_PF": best.pf_oos,
            "Mejor_Exp": best.exp_oos,
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# MANUAL
# ═══════════════════════════════════════════════════════════════

MANUAL = """
# Manual de Scanner Assistant 2

## Flujo completo

1. Ingresa el Personal Access Token (classic) con scopes `repo` y `workflow`.
2. Selecciona `scanner_lab.yml` y el rango de fechas (ej. 30/12/2026).
3. Pulsa **1) Descargar artifacts**.
4. Navega por las páginas de análisis.
5. En **YAML y ejecución**: guarda estado, hace commit del YAML y lanza el workflow.

## Páginas

- **Resumen**: métricas globales.
- **Aprobados**: tabla por activo/timeframe con PF, Expectancy, PBO, DSR, Robustness.
- **Descartados**: motivos de descarte.
- **Ranking**: orden por Expectancy OOS.
- **Historial**: evolución por activo/timeframe.
- **Estabilidad**: dispersión entre runs.
- **Multi Timeframe**: confianza basada en evidencia.
- **Próxima evaluación**: tiempo hasta cierre de vela y cron `*/15`.
- **YAML y ejecución**: generación, guardado, commit y lanzamiento.

## Confianza Multi-Timeframe

Basada en evidencia observable:
- Número de timeframes aprobados (`n`).
- Todos cumplen `PF_oos >= 1.2` y `PBO <= 0.5`.
- Peor `wfo_consistency` es al menos `MEDIUM`.

Niveles: **Alta** (n>=3 + todo ok), **Media** (n>=2 + PF/PBO ok), **Baja** (resto).

## Limitación del YAML

`scanner_engine.py` lee `assets[symbol]["timeframe"]` como cadena única.
El YAML elige **un timeframe por activo** (el de mayor Expectancy OOS).
"""


# ═══════════════════════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════════════════════

st.set_page_config(page_title="Scanner Assistant 2", layout="wide")

with st.sidebar.expander("🩺 Diagnóstico"):
    st.write("**cwd:**", os.getcwd())
    try:
        st.write("**Archivos en raíz:**", sorted(os.listdir("."))[:40])
    except Exception as e:
        st.write(f"Error listando: {e}")
    st.write("**¿Existe scanner_assistant_v2?**", os.path.isdir("scanner_assistant_v2"))

st.sidebar.header("GitHub")
token = st.sidebar.text_input("Personal Access Token (classic)", type="password")
owner = st.sidebar.text_input("Owner", value="oz10000")
repo = st.sidebar.text_input("Repositorio", value="Alpha-junktoys-backtest-scanner-")
workflow = st.sidebar.selectbox("Workflow de artifacts", ["scanner_lab.yml", "scanner_run.yml"])

st.sidebar.subheader("Filtros de fecha")
d_from = st.sidebar.date_input("Desde", value=None)
d_to = st.sidebar.date_input("Hasta", value=None)
h_from = st.sidebar.time_input("Hora inicial", value=None)
h_to = st.sidebar.time_input("Hora final", value=None)
run_min = st.sidebar.number_input("Runner mínimo", min_value=0, value=0)
run_max = st.sidebar.number_input("Runner máximo", min_value=0, value=0)
artifact_filter = st.sidebar.text_input("Artifact contiene", value="scanner-lab")

if st.sidebar.button("1) Descargar artifacts"):
    if not token:
        st.sidebar.error("Ingresa token.")
    else:
        client = GitHubClient(token, owner, repo)
        cf = (
            datetime.combine(d_from, datetime.min.time()).replace(tzinfo=timezone.utc)
            if d_from else None
        )
        ct = (
            datetime.combine(d_to, datetime.max.time()).replace(tzinfo=timezone.utc)
            if d_to else None
        )
        try:
            arts = list(client.iter_artifacts(
                workflow,
                artifact_name_contains=artifact_filter or None,
                created_from=cf,
                created_to=ct,
                time_from=h_from,
                time_to=h_to,
                run_number_min=run_min or None,
                run_number_max=run_max or None,
            ))
        except Exception as exc:
            st.error(f"Error listando artifacts: {exc}")
            arts = []

        records = []
        if arts:
            progress = st.progress(0)
            for i, art in enumerate(arts, 1):
                try:
                    records.extend(parse_artifact_zip(
                        client.download_artifact(art.artifact_id), art
                    ))
                except Exception as exc:
                    st.warning(f"{art.artifact_name}: {exc}")
                progress.progress(i / len(arts))

        st.session_state["records"] = records
        st.session_state["client"] = client
        if arts:
            st.success(f"{len(arts)} artifacts · {len(records)} registros")
        else:
            st.warning("No se encontraron artifacts con esos filtros.")

records = st.session_state.get("records", [])
if not records:
    st.info("Pulsa **1) Descargar artifacts**.")
    st.stop()

approved = build_approved_table(records)
discarded = build_discarded_table(records)
ranking = build_ranking(approved)
stability = build_stability_table(records)
mtf = build_mtf_table(records)
next_trade = build_next_trade_table(records)

page = st.sidebar.radio("Página", [
    "Resumen", "Aprobados", "Descartados", "Ranking",
    "Historial", "Estabilidad", "Multi Timeframe",
    "Próxima evaluación", "YAML y ejecución", "Manual",
])

if page == "Resumen":
    st.title("Resumen")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros", len(records))
    c2.metric("Aprobados", len(approved))
    c3.metric("Descartados", len(discarded))
    c4.metric("Runs únicos", len({r.run_id for r in records}))

elif page == "Aprobados":
    st.title("Activos aprobados")
    st.dataframe(approved, use_container_width=True)

elif page == "Descartados":
    st.title("Activos descartados")
    st.dataframe(discarded, use_container_width=True)

elif page == "Ranking":
    st.title("Ranking")
    st.dataframe(ranking, use_container_width=True)

elif page == "Historial":
    st.title("Historial")
    sym = st.selectbox("Activo", sorted({r.symbol for r in records}))
    tfs = sorted({r.timeframe for r in records if r.symbol == sym})
    tf = st.selectbox("Timeframe", tfs)
    st.dataframe(build_history(records, sym, tf), use_container_width=True)

elif page == "Estabilidad":
    st.title("Estabilidad")
    st.dataframe(stability, use_container_width=True)

elif page == "Multi Timeframe":
    st.title("Multi Timeframe")
    st.dataframe(mtf, use_container_width=True)
    st.caption("Confianza basada en evidencia observable: nº timeframes, PF/PBO, WFO.")

elif page == "Próxima evaluación":
    st.title("Próxima evaluación")
    st.dataframe(next_trade, use_container_width=True)

elif page == "YAML y ejecución":
    st.title("config.yml y ejecución")
    config = build_config(records)
    yaml_text = dump_yaml(config)
    st.code(yaml_text, language="yaml")
    st.download_button(
        "Descargar config.yml", yaml_text.encode(), "config.yml", "text/yaml"
    )

    if st.button("2) Guardar estado"):
        os.makedirs("scanner_assistant_v2_state", exist_ok=True)
        path = (
            f"scanner_assistant_v2_state/state_"
            f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(path, "w") as fh:
            json.dump({"yaml": yaml_text, "n_records": len(records)}, fh)
        st.success(f"Estado guardado en {path}")

    st.divider()
    st.subheader("3) Commit config.yml al repo")
    branch = st.text_input("Rama", value="main")
    commit_msg = st.text_input(
        "Mensaje", value="Update scanner_config.yaml from Streamlit 2"
    )
    if st.button("Commit config.yml"):
        if not token:
            st.error("Falta token.")
        else:
            client = st.session_state.get("client") or GitHubClient(token, owner, repo)
            try:
                client.update_repo_file(
                    "scanner_config.yaml", yaml_text, commit_msg, branch=branch
                )
                st.success("config.yml actualizado en el repo.")
            except Exception as exc:
                st.error(f"Error: {exc}")

    st.divider()
    st.subheader("4) Lanzar workflow_dispatch")
    run_workflow = st.selectbox("Workflow", ["scanner_run.yml", "scanner_lab.yml"])
    ref = st.text_input("Ref", value="main")
    if st.button("Lanzar workflow"):
        if not token:
            st.error("Falta token.")
        else:
            client = st.session_state.get("client") or GitHubClient(token, owner, repo)
            try:
                client.dispatch_workflow(run_workflow, ref=ref)
                st.success(f"Workflow {run_workflow} lanzado en ref {ref}.")
            except Exception as exc:
                st.error(f"Error: {exc}")

elif page == "Manual":
    st.title("Manual")
    st.markdown(MANUAL)
