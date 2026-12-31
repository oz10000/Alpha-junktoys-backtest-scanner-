MANUAL = r"""
# Manual de Scanner Assistant 2

## Flujo completo

1. **Token**: PAT classic con scopes `repo` y `workflow`.
2. **Descargar artifacts**: elige workflow `scanner_lab.yml`, rango de fechas (ej. 30/12/2026), hora y runner.
3. **Analizar**: las páginas Aprobados, Descartados, Ranking, Historial, Estabilidad y Multi Timeframe se actualizan automáticamente.
4. **YAML y ejecución**:
   - **Guardar estado**: escribe `scanner_assistant_v2_state/state_*.json` con los registros y el YAML.
   - **Commit config.yml**: actualiza `scanner_config.yaml` en la rama indicada mediante la API Contents.
   - **Lanzar workflow_dispatch**: ejecuta `scanner_run.yml` o `scanner_lab.yml` en la ref indicada.

## Páginas

- **Resumen**: métricas globales.
- **Aprobados**: tabla por activo/timeframe con PF, Expectancy, PBO, DSR, Robustness y parámetros.
- **Descartados**: motivos de descarte.
- **Ranking**: orden por Expectancy OOS.
- **Historial**: evolución por activo/timeframe.
- **Estabilidad**: dispersión entre runs.
- **Multi Timeframe**: confianza basada en evidencia (nº timeframes, PF/PBO, WFO).
- **Próxima evaluación**: tiempo hasta cierre de vela y hasta el cron `*/15`.
- **YAML y ejecución**: generación, guardado, commit y lanzamiento.
- **Manual**: esta página.

## Limitación del YAML

`scanner_engine.py` lee `assets[symbol]["timeframe"]` como cadena única. Por eso el YAML elige **un timeframe por activo** (el de mayor Expectancy OOS). La evidencia multi-timeframe se reporta en su página, pero no se puede representar en el YAML sin modificar el motor.
"""
