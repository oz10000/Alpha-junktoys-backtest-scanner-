# Scanner Assistant 2 — Streamlit de investigación y ejecución

## Qué es

Nuevo Streamlit independiente que **descarga artifacts del workflow Scanner Lab**,
consolida la evidencia, genera `config.yml`, **guarda el estado**, **publica el YAML
en el repositorio** y **lanza el workflow Scanner Run** mediante `workflow_dispatch`.

No modifica `streamlit_scanner.py`, `scanner_engine.py`, `scanner_lab.py` ni los workflows.

## Requisitos

- Python 3.9+
- `streamlit`, `requests`, `pyyaml`, `pandas`, `numpy`
- PAT classic con scopes `repo` y `workflow`

## Instalación

```bash
pip install streamlit requests pyyaml pandas numpy