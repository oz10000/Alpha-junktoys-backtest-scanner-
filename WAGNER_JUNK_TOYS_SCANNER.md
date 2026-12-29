# Wagner Junk Toys Scanner

## 1. Qué es Wagner Junk Toys Scanner

**Wagner Junk Toys Scanner** es la capa de producción del sistema de backtesting. Su objetivo es transformar los hallazgos del laboratorio de investigación (`WagnerJunkToys4.py` + `scanner_lab.py`) en señales operables sobre el mercado actual.

El scanner no reemplaza al backtester. Lo utiliza como motor de descubrimiento y luego ejecuta una configuración validada en tiempo real.

### 1.1 Diferencia entre backtester y scanner

| Aspecto | Backtester (`WagnerJunkToys4.py`) | Scanner (`scanner_engine.py`) |
|---|---|---|
| Propósito | Investigar y validar estrategias | Producir señales sobre datos recientes |
| Entrada | Datos históricos extensos | Datos recientes (lookback corto) |
| Salida | Métricas, trades, reportes de laboratorio | Lista de señales con TP/SL/contexto |
| Frecuencia | Semanal / mensual / manual | Cada 15 min / manual |
| Estado | Motor de investigación (activo) | Motor de producción |

El backtester responde: *"¿Esta configuración tuvo ventaja histórica fuera de muestra?"*.  
El scanner responde: *"¿Qué oportunidades existen ahora, según esa configuración?"*.

### 1.2 Evolución desde investigación hacia producción

```
WagnerJunkToys3.py (v3.3)
  └── Backtester inicial: multi-exchange, score de 5 componentes, grid search, métricas
        │
        ▼
WagnerJunkToys4.py (v4.0)
  └── Añade WFO real, split IS/OOS antes de optimizar, costos v2,
      data-snooping stats, correcciones de métricas (PF=inf, Calmar, Longs/Shorts)
        │
        ▼
Scanner de Producción
  ├── scanner_lab.py       → laboratorio de descubrimiento y validación
  ├── scanner_config.yaml  → configuración generada automáticamente
  ├── scanner_engine.py    → motor de señales en tiempo real
  ├── run_scanner.py       → CLI unificado
  └── streamlit_scanner.py → dashboard
```

Cada capa reutiliza el motor subyacente sin duplicar lógica de datos, indicadores o simulación.

---

## 2. Arquitectura

### 2.1 Mapa de archivos del scanner

```
.
├── WagnerJunkToys4.py           # Motor de backtesting (sin modificar)
├── scanner_lab.py               # Laboratorio de descubrimiento
├── scanner_config.yaml          # Configuración descubierta (versionada)
├── scanner_engine.py            # Motor de producción (lee config)
├── run_scanner.py               # CLI unificado
├── streamlit_scanner.py         # Dashboard
├── requirements.txt             # Dependencias núcleo
├── requirements-dashboard.txt   # requirements.txt + streamlit
└── .github/workflows/
    ├── scanner_lab.yml          # Ejecuta laboratorio y sube artefactos
    └── scanner_run.yml          # Ejecuta escáner y sube signals.json
```

### 2.2 Cadena de dependencias

```
WagnerJunkToys4.py
        │  fetch_recent · compute_dog_score · simulate_short_v3
        │  compute_metrics · wfo_real · monte_carlo · bootstrap
        │  resample_tf · costos v2
        ▼
scanner_lab.py
        │  Trade DNA · labs TP/SL/PL/Trailing/MTF
        │  simulación de portfolio top-K · PBO · DSR
        ▼
scanner_config.yaml  (+ research_report.json, CSVs)
        ▼
scanner_engine.py
        │  load_config · scan_market · rank_signals
        ▼
run_scanner.py (CLI)   ·   streamlit_scanner.py (UI)
```

`scanner_lab.py` escribe la configuración. `scanner_engine.py` la consume. No existe dependencia circular: el motor de producción nunca ejecuta backtesting.

### 2.3 Responsabilidades por archivo

| Archivo | Responsabilidad | Escribe config | Ejecuta simulación |
|---|---|---|---|
| `WagnerJunkToys4.py` | Backtest histórico | No | Sí |
| `scanner_lab.py` | Descubrir y validar configuración | Sí (YAML) | Sí |
| `scanner_engine.py` | Generar señales actuales | No | No |
| `run_scanner.py` | Orquestar comandos | No | No |
| `streamlit_scanner.py` | Presentar resultados | No | No |

---

## 3. Archivos del scanner

### 3.1 `scanner_lab.py` — Laboratorio de descubrimiento

**Propósito.** Automatizar la investigación sobre un universo de activos y timeframes, validar estadísticamente los resultados y emitir un YAML de producción.

**Qué implementa.**

- **Trade DNA:** cada trade simulado se registra con identidad, señal (score y componentes), indicadores (RSI, MACD, BB, ATR, ADX, Williams %R, EMA, VWAP), contexto MTF, régimen de volatilidad/tendencia, gestión (TP/SL/PL/trailing) y resultado (net, MFE, MAE, motivo de salida)[reference:3].
- **Optimización secuencial:** TP (R-multiple y % fijo), SL (ATR y % fijo), Profit Lock (trigger/offset, incluyendo modo aislado con TP lejano), Trailing (inmediato vs. activación) y MTF (sin filtro, solo score HTF, tendencia, ADX)[reference:4].
- **Selección de activos:** ranking por PF OOS, WR OOS, N OOS, PBO y DSR; aprobación con umbrales (`min_pf_oos`, `min_oos_trades`, `max_pbo`, `min_dsr`)[reference:5].
- **Simulación del escáner como producto:** selección top-K por día UTC, evitando solapamiento por activo; cálculo de PF global, PF por hora/día, trades/día, DD y equity curve[reference:6].
- **Validación:** WFO (reutilizando `wfo_real`), Monte Carlo, bootstrap, PBO por CSCV y Deflated Sharpe Ratio[reference:7].
- **Generación de configuración:** `scanner_config.yaml` con activos aprobados, parámetros por activo, modos manual/automático y métricas de validación[reference:8].

**Salidas.**

| Archivo | Contenido |
|---|---|
| `scanner_config.yaml` | Configuración de producción |
| `results/scanner_lab/research_report.json` | Ranking, portfolio top-K, equity, PF por hora/día |
| `results/scanner_lab/scanner_results.csv` | Variantes evaluadas en cada lab |
| `results/scanner_lab/trade_knowledge_database.csv` | Trade DNA completo |

### 3.2 `scanner_engine.py` — Motor de producción

**Propósito.** Leer `scanner_config.yaml`, analizar datos recientes y devolver señales ejecutables sin ejecutar backtesting.

**Flujo.**

1. `load_config()` carga el YAML.
2. Para cada activo `enabled`, `analyze_asset()`:
   - Descarga datos recientes vía `fetch_recent`.
   - Recalcula score, ATR e indicadores con las mismas funciones del lab.
   - Aplica threshold y filtro MTF según configuración.
   - Calcula TP, SL, profit lock y trailing.
   - Construye la señal con explicabilidad (`reason`, `indicators`, `mtf_context`).
3. `rank_signals()` ordena por confianza y aplica `top_k` / `max_positions`.
4. `scan_market()` orquesta el escaneo y devuelve `{mode, generated_at, n_signals, signals, errors}`.

**Modos.**

- **Manual:** devuelve todas las señales que cumplen los filtros, con explicación completa. El operador decide.
- **Automático:** aplica ranking y devuelve solo las mejores oportunidades.

### 3.3 `scanner_config.yaml` — Configuración de producción

**Propósito.** Es la frontera entre laboratorio y producción. El laboratorio lo escribe; el motor lo lee.

**Estructura.**

```yaml
meta:
  version: "1.0"
  generated_at: "..."
  source: "scanner_lab.py"
  days: 30
  exchange: "auto"
  quick: false

global:
  warmup_bars: 300
  max_positions: 5
  top_k_per_day: 5
  ranking_method: "score_ascending"
  risk_per_trade: 0.01
  min_pf_oos: 1.2
  modes:
    manual: {selection: "all_signals", top_k: null, explainability: true}
    automatic: {selection: "top_k_per_day", top_k: 5, max_positions: 5}

assets:
  XRP/USDT:
    enabled: true
    timeframe: "5m"
    htf: "1h"
    threshold: 20.0
    direction: "SHORT"
    tp: {type: "rr", value: 1.25}
    sl: {type: "atr", value: 2.0}
    profit_lock: {enabled: true, trigger_pct: 0.5, offset_pct: 0.2}
    trailing: {enabled: true, mode: "activation", activation_pct: 0.5, dist_atr: 1.2}
    mtf_filter: {enabled: false, mode: "none"}
    validation:
      n_trades: 412
      pf_oos: 1.34
      wr_oos: 41.2
      n_oos: 120
      pbo: 0.11
      dsr: 0.97
      approved: true
      reason: "OK"
```

**Campos clave por activo.**

| Campo | Significado |
|---|---|
| `enabled` | Activo aprobado por el laboratorio |
| `timeframe` / `htf` | Timeframe de entrada y timeframe mayor para MTF |
| `threshold` | Umbral de score (menor = más fuerte para SHORT) |
| `tp` / `sl` | Tipo (`rr`, `atr`, `pct`) y valor |
| `profit_lock` | Trigger/offset del lock real |
| `trailing` | Modo, activación y distancia ATR |
| `mtf_filter` | Modo del filtro MTF |
| `validation` | Métricas que justifican la aprobación |

### 3.4 `streamlit_scanner.py` — Dashboard

**Propósito.** Presentar señales y métricas de laboratorio de forma visual.

**Secciones.**

- **Panel general:** versión de config, fecha de generación, número de activos y aprobados.
- **Señales actuales:** tabla con activo, dirección, score, confianza, entrada, TP, SL, profit lock y trailing.
- **Explicación:** motivo de la señal, indicadores y contexto MTF.
- **Laboratorio:** ranking de activos, PF por hora, equity curve del portfolio top-5 y resumen de modos (top 1/3/5/10).

El escaneo se dispara desde la barra lateral y se almacena en sesión. El dashboard no ejecuta backtesting.

### 3.5 `run_scanner.py` — CLI unificado

**Propósito.** Punto de entrada único para laboratorio, escaneo y dashboard.

**Comandos.**

```bash
# Laboratorio
python run_scanner.py lab --symbols XRP/USDT,DOGE/USDT --days 30 --timeframes 1m,5m --quick

# Escáner manual
python run_scanner.py scan --mode manual

# Escáner automático
python run_scanner.py scan --mode automatic --top-k 5 --json signals.json

# Dashboard
python run_scanner.py dashboard
```

No contiene lógica de negocio: parsea argumentos y despacha a `scanner_lab`, `scanner_engine` o `streamlit`.

---

## 4. Manual de uso

### 4.1 Flujo completo

```
Datos históricos
        │
        ▼
Investigación (WagnerJunkToys4.py + scanner_lab.py)
        │
        ▼
Validación estadística (IS/OOS, WFO, MC, bootstrap, PBO, DSR)
        │
        ▼
scanner_config.yaml
        │
        ▼
Señales (scanner_engine.py)
        │
        ▼
Consola / JSON / Streamlit
```

### 4.2 Ejecutar laboratorio

```bash
python run_scanner.py lab \
    --symbols XRP/USDT,DOGE/USDT \
    --days 30 \
    --timeframes 1m,5m \
    --quick
```

Genera `scanner_config.yaml` y los artefactos en `results/scanner_lab/`.

### 4.3 Ejecutar escáner

```bash
# Manual
python run_scanner.py scan --mode manual

# Automático
python run_scanner.py scan --mode automatic --top-k 5
```

### 4.4 Abrir Streamlit

```bash
streamlit run streamlit_scanner.py
```

O bien:

```bash
python run_scanner.py dashboard
```

---

## 5. Filosofía del scanner

El scanner no busca "la señal perfecta". Busca **seleccionar las mejores oportunidades dentro de un universo de posibilidades**.

- **Ranking:** las señales se ordenan por confianza/score.
- **Top-K:** solo se ejecutan las K mejores por día (configurable: 1, 3, 5, 10).
- **Selección de activos:** solo participan activos que superaron validación fuera de muestra.
- **Validación estadística:** una configuración no se acepta solo por su PF histórico; debe sobrevivir a IS/OOS, WFO, Monte Carlo, bootstrap, PBO y DSR.

La pregunta central que responde el laboratorio es: *"¿Cuál es la configuración que históricamente selecciona las mejores oportunidades, y esa ventaja sobrevive fuera de muestra?"*. La respuesta queda en `scanner_config.yaml`, y `scanner_engine.py` la ejecuta en producción.

---

## 6. Criterios de aprobación de un activo

Un activo se marca `enabled: true` solo si cumple simultáneamente:

- `N_oos ≥ min_oos_trades` (por defecto 10).
- `PF_oos ≥ min_pf_oos` (por defecto 1.2).
- `PBO ≤ max_pbo` (por defecto 0.5).
- `DSR ≥ min_dsr` (por defecto 0).

Si falla alguno, el activo queda deshabilitado con el motivo explícito en `validation.reason`.

---

## 7. Workflows

| Workflow | Función | Cuándo ejecuta | Archivos que produce |
|---|---|---|---|
| `scanner_lab.yml` | Ejecuta laboratorio completo y sube artefactos | Manual o semanal (cron) | `results/scanner_lab/`, `scanner_config.yaml` |
| `scanner_run.yml` | Ejecuta escáner y guarda señales | Manual o cada 15 min (cron) | `signals.json` |

Ambos instalan dependencias desde `requirements.txt` y usan `actions/setup-python@v5` con caché de pip[reference:9].

---

## 8. Roadmap del scanner

- [ ] Ejecución automática conectada a exchange (solo señales, sin órdenes).
- [ ] Backtest walk-forward continuo en CI semanal.
- [ ] Alertas (Telegram/Slack) desde `scanner_run.yml`.
- [ ] Registro histórico de señales y trazabilidad de decisiones.
