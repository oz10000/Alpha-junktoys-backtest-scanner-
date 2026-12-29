# Wagner Junk Toys Backtesters

Documentación de la evolución de los motores de investigación del repositorio.

---

## 1. Auditoría de `WagnerJunkToys3.py`

**Versión inicial.** `WagnerJunkToys3.py` fue el primer backtester operativo del proyecto. Su propósito era validar una estrategia SHORT basada en un score compuesto de cinco componentes (momentum, trend, volume, weakness, structure).

**Capacidades.**

- Fetch multi-exchange con fallback (binance, bybit, kucoin, gateio, okx)[reference:10].
- Indicadores: RMA, ATR, RSI, MACD, Bollinger, Stoch RSI, Williams %R.
- Score `compute_dog_score` con ablación de componentes.
- Simulador `simulate_short_v3` con SL/TP, break-even y trailing.
- Grid search y métricas extendidas (PF, WR, Sharpe, Sortino, DD, Recovery, CAGR, etc.).
- Monte Carlo, bootstrap, Bayesian WR y análisis de sensibilidad.

**Limitaciones.**

- No separaba IS/OOS antes de optimizar; el mejor parámetro se elegía sobre todo el histórico.
- No tenía WFO real (solo un `wfo_stability` que evaluaba la misma configuración en folds).
- Los costos se aplicaban como una fracción fija, sin distinguir comisión, slippage, spread ni funding.
- Algunas métricas tenían comportamientos incorrectos en casos borde (PF cuando no había pérdidas, Calmar mal definido, Longs/Shorts no reales).

**Qué aportó al proyecto.**

- La base del score y del simulador que se reutiliza en v4.0 y en el scanner.
- La infraestructura de fetch y caché multi-exchange.
- El framework de métricas y robustez que luego se corrigió y extendió.

**Estado.** Histórico. Se mantiene en el repositorio como referencia de la primera generación.

---

## 2. Auditoría de `WagnerJunkToys4.py`

**Versión avanzada.** `WagnerJunkToys4.py` es la evolución directa de v3.3 y el motor de investigación activo del repositorio.

**Qué corrige y añade.**

| Área | Cambio en v4.0 |
|---|---|
| Validación | WFO real (`wfo_real`): re-optimiza en IS por fold y evalúa en OOS[reference:11] |
| Optimización | Split IS/OOS **antes** de optimizar en `analyze_symbol_v4`[reference:12] |
| Costos | Motor v2: comisión round-trip, slippage en entry y exit, spread, funding opcional[reference:13] |
| Métricas | PF=inf si no hay pérdidas; Calmar=CAGR/MaxDD; Longs/Shorts reales; CAGR capado[reference:14] |
| Data snooping | `run_grid_search` reporta mediana, p75 y p95 del grid para detectar si el mejor es outlier[reference:15] |
| Robustez | Monte Carlo, bootstrap, Bayesian WR, sensibilidad (ya existían; se preservan)[reference:16] |
| MTF | `mtf_combination_grid` con alineación anti-look-ahead[reference:17] |
| Reportes | TXT completos por etapa + ASCII en consola[reference:18] |
| Self-test | 26 pruebas que cubren config, indicadores, costos v2, simulador, métricas y WFO[reference:19] |

**Capacidades principales.**

- Fetch y normalización de datos multi-exchange.
- Indicadores y score con componentes.
- Simulador SHORT con SL/TP, BE, trailing (modos `none`, `immediate`, `activation`).
- Grid search con estadísticas de data snooping.
- WFO real, Monte Carlo, bootstrap, sensibilidad.
- MTF con combinaciones de timeframes.
- Clasificación de activos (A/B/C) por calidad y predictibilidad.
- Inteligencia temporal, de espera, premium y de competencia.

**Estado.** Activo. Es el motor de investigación principal y la base del laboratorio del scanner.

---

## 3. Tabla comparativa

| Archivo | Evolución | Función | Estado |
|---|---|---|---|
| `WagnerJunkToys3.py` | Inicial (v3.3) | Investigación básica | Histórico |
| `WagnerJunkToys4.py` | Avanzado (v4.0) | Laboratorio principal | Activo |

---

## 4. Por qué `WagnerJunkToys4.py` no es el scanner

`WagnerJunkToys4.py` responde a la pregunta:

> *"¿Una estrategia tiene ventaja estadística fuera de muestra?"*

Su salida es un conjunto de métricas y reportes de investigación. No genera una configuración de producción ni produce señales sobre el mercado actual.

El scanner (`scanner_engine.py`), por su parte, responde:

> *"¿Cuál oportunidad elegir ahora, según la configuración que el laboratorio validó?"*

Su salida es una lista de señales operables. Para llegar a ellas, el scanner necesita que el laboratorio (`scanner_lab.py`, que reutiliza v4.0) haya descubierto y validado previamente la configuración.

La separación es deliberada:

- **Backtester:** investigación, validación, descubrimiento.
- **Scanner:** ejecución sobre datos recientes, ranking y selección.

---

## 5. Relación con el scanner

```
WagnerJunkToys4.py
        │  (motor de investigación)
        ▼
scanner_lab.py
        │  (descubre configuración, valida, escribe YAML)
        ▼
scanner_config.yaml
        ▼
scanner_engine.py
        │  (lee config, produce señales)
        ▼
run_scanner.py / streamlit_scanner.py
```

`WagnerJunkToys4.py` no se modifica para el scanner. Se importa como librería. El laboratorio añade las capas que faltaban: Trade DNA, selección de activos, simulación de portfolio y generación de configuración[reference:20].

---

## 6. Recomendación de uso

| Objetivo | Herramienta |
|---|---|
| Investigar una estrategia y validarla | `WagnerJunkToys4.py` |
| Descubrir configuración de producción | `scanner_lab.py` |
| Generar señales actuales | `scanner_engine.py` |
| Visualizar resultados | `streamlit_scanner.py` |
| Ejecutar desde consola | `run_scanner.py` |
