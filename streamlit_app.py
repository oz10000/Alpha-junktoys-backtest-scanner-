"""
Entry point para Streamlit Cloud.
Streamlit Cloud ejecuta este archivo como __main__ (sin contexto de paquete),
por lo que usamos imports absolutos y añadimos la raíz al sys.path.
"""
import sys
from pathlib import Path

# 1) Asegurar que la raíz del repo esté en sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 2) Imports absolutos (NO relativos)
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from scanner_assistant_v2.artifacts import parse_artifact_zip
from scanner_assistant_v2.consolidate import (
    build_approved_assets_table,
    build_discarded_table,
    build_history,
    build_mtf_table,
    build_ranking,
    build_stability_table,
)
from scanner_assistant_v2.github_client import GitHubClient
from scanner_assistant_v2.manual import MANUAL
from scanner_assistant_v2.state_manager import save_state
from scanner_assistant_v2.time_utils import build_next_trade_table
from scanner_assistant_v2.yaml_builder import build_config, dump_yaml

# 3) A partir de aquí, TODA la lógica de la app va a nivel de módulo
#    (Streamlit la re-ejecuta en cada interacción).

st.set_page_config(page_title="Scanner Assistant 2", layout="wide")
st.sidebar.header("GitHub")

token = st.sidebar.text_input("Personal Access Token (classic)", type="password")
owner = st.sidebar.text_input("Owner", value="oz10000")
repo = st.sidebar.text_input(
    "Repositorio", value="Alpha-junktoys-backtest-scanner-"
)
workflow = st.sidebar.selectbox(
    "Workflow de artifacts", ["scanner_lab.yml", "scanner_run.yml"]
)

st.sidebar.subheader("Filtros de fecha")
d_from = st.sidebar.date_input("Desde", value=None)
d_to = st.sidebar.date_input("Hasta", value=None)
h_from = st.sidebar.time_input("Hora inicial", value=None)
h_to = st.sidebar.time_input("Hora final", value=None)
run_min = st.sidebar.number_input("Runner mínimo", min_value=0, value=0)
run_max = st.sidebar.number_input("Runner máximo", min_value=0, value=0)
artifact_filter = st.sidebar.text_input(
    "Artifact contiene", value="scanner-lab"
)

if st.sidebar.button("1) Descargar artifacts"):
    if not token:
        st.sidebar.error("Ingresa token.")
    else:
        client = GitHubClient(token, owner, repo)
        cf = (
            datetime.combine(d_from, datetime.min.time()).replace(
                tzinfo=timezone.utc
            )
            if d_from
            else None
        )
        ct = (
            datetime.combine(d_to, datetime.max.time()).replace(
                tzinfo=timezone.utc
            )
            if d_to
            else None
        )
        arts = list(
            client.iter_artifacts(
                workflow,
                artifact_name_contains=artifact_filter or None,
                created_from=cf,
                created_to=ct,
                time_from=h_from,
                time_to=h_to,
                run_number_min=run_min or None,
                run_number_max=run_max or None,
            )
        )
        records = []
        progress = st.progress(0)
        for i, art in enumerate(arts, 1):
            try:
                records.extend(
                    parse_artifact_zip(
                        client.download_artifact(art.artifact_id), art
                    )
                )
            except Exception as exc:
                st.warning(f"{art.artifact_name}: {exc}")
            progress.progress(i / max(1, len(arts)))
        st.session_state["records"] = records
        st.session_state["client"] = client
        st.success(f"{len(arts)} artifacts · {len(records)} registros")

records = st.session_state.get("records", [])
if not records:
    st.info("Pulsa **1) Descargar artifacts**.")
    st.stop()

approved = build_approved_assets_table(records)
discarded = build_discarded_table(records)
ranking = build_ranking(approved)
stability = build_stability_table(records)
mtf = build_mtf_table(records)
next_trade = build_next_trade_table(records)

page = st.sidebar.radio(
    "Página",
    [
        "Resumen",
        "Aprobados",
        "Descartados",
        "Ranking",
        "Historial",
        "Estabilidad",
        "Multi Timeframe",
        "Próxima evaluación",
        "YAML y ejecución",
        "Manual",
    ],
)

if page == "Resumen":
    st.title("Resumen")
    c1, c2, c3 = st.columns(3)
    c1.metric("Registros", len(records))
    c2.metric("Aprobados", len(approved))
    c3.metric("Descartados", len(discarded))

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
    st.title("Historial por activo/timeframe")
    sym = st.selectbox("Activo", sorted({r.symbol for r in records}))
    tf = st.selectbox(
        "Timeframe",
        sorted({r.timeframe for r in records if r.symbol == sym}),
    )
    st.dataframe(build_history(records, sym, tf), use_container_width=True)

elif page == "Estabilidad":
    st.title("Estabilidad")
    st.dataframe(stability, use_container_width=True)

elif page == "Multi Timeframe":
    st.title("Confianza Multi-Timeframe")
    st.dataframe(mtf, use_container_width=True)
    st.caption(
        "Calculada con evidencia existente: nº de timeframes aprobados, "
        "PF_oos>=1.2, PBO<=0.5 y WFO."
    )

elif page == "Próxima evaluación":
    st.title("Próxima evaluación")
    st.dataframe(next_trade, use_container_width=True)

elif page == "YAML y ejecución":
    st.title("config.yml y ejecución")
    config = build_config(records)
    yaml_text = dump_yaml(config)
    st.code(yaml_text, language="yaml")

    st.download_button(
        "Descargar config.yml",
        yaml_text.encode(),
        "config.yml",
        "text/yaml",
    )

    if st.button("2) Guardar estado de la sesión"):
        path = save_state(
            records,
            yaml_text,
            metadata={
                "workflow": workflow,
                "owner": owner,
                "repo": repo,
            },
        )
        st.success(f"Estado guardado en `{path}`")

    st.divider()
    st.subheader("3) Publicar config.yml en el repositorio")
    branch = st.text_input("Rama", value="main")
    commit_msg = st.text_input(
        "Mensaje de commit",
        value="Update scanner_config.yaml from Streamlit 2",
    )
    if st.button("Commit config.yml al repo"):
        if not token:
            st.error("Falta token.")
        else:
            client = st.session_state.get("client") or GitHubClient(
                token, owner, repo
            )
            try:
                client.update_repo_file(
                    "scanner_config.yaml",
                    yaml_text,
                    commit_msg,
                    branch=branch,
                )
                st.success("config.yml actualizado en el repositorio.")
            except Exception as exc:
                st.error(f"Error: {exc}")

    st.divider()
    st.subheader("4) Lanzar workflow Scanner Run")
    run_workflow = st.selectbox(
        "Workflow a lanzar", ["scanner_run.yml", "scanner_lab.yml"]
    )
    ref = st.text_input("Ref (rama/tag)", value="main")
    if st.button("Lanzar workflow_dispatch"):
        if not token:
            st.error("Falta token.")
        else:
            client = st.session_state.get("client") or GitHubClient(
                token, owner, repo
            )
            try:
                client.dispatch_workflow(run_workflow, ref=ref)
                st.success(
                    f"Workflow {run_workflow} lanzado en ref `{ref}`."
                )
            except Exception as exc:
                st.error(f"Error: {exc}")

elif page == "Manual":
    st.title("Manual")
    st.markdown(MANUAL)
