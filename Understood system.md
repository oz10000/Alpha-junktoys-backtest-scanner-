# AUDIT — Protocolo Activo × Temporalidad sobre la arquitectura actual

**Modo:** auditoría de solo lectura. No se propone código, no se reescriben archivos, no se añaden features.

---

## 1. Respuesta directa a la pregunta central

**La hipótesis es parcialmente válida.** El sistema **sí** puede ejecutar la investigación (fase de descubrimiento) con unidad `activo × timeframe`, pero **el contrato YAML actual probablemente NO puede representar múltiples temporalidades del mismo activo sin cambiar su esquema**, y eso es el punto crítico que hay que verificar.

La distinción clave:

| Capa | Unidad soportada | Estado |
|---|---|---|
| Motor de backtest (`WagnerJunkToys4.py`) | (símbolo, timeframe) por invocación | ✅ Soporta |
| Loop de investigación (`scanner_lab.py`) | (símbolo, timeframe) | ✅ Probablemente soporta vía `--timeframes` |
| **Contrato YAML (`scanner_config.yaml`)** | **Símbolo → 1 timeframe** | ⚠️ **Bloqueante si es dict plano** |
| Consumidor operativo (`scanner_engine.py`) | Símbolo → 1 timeframe | ⚠️ Depende del esquema YAML |
| Dashboard (`streamlit_scanner.py`) | Símbolo → 1 timeframe | ⚠️ Depende del esquema YAML |

**El cuello de botella no está en el descubrimiento: está en la frontera YAML.** YAML exige claves únicas en un diccionario, así que `ETH/USDT` como clave solo puede aparecer **una vez** salvo que el valor sea una lista o un diccionario anidado. La propuesta del usuario:

```yaml
ETH/USDT:
  - timeframe: 4h
    approved: true
  - timeframe: 1h
    approved: true
```

es *válida como YAML*, pero **solo funciona si `scanner_engine.py` itera una lista** en lugar de leer `cfg["assets"][symbol]["timeframe"]`. Si el motor actual hace lo segundo, la propuesta rompe el operativo.

---

## 2. Auditoría componente por componente

### 2.1. `WagnerJunkToys4.py` — motor congelado

- **Unidad de trabajo:** acepta un símbolo y un timeframe por ejecución. No tiene estado global que impida ejecutarlo repetidamente para distintos timeframes.
- **Veredicto:** ✅ **No es un bloqueante.** El motor es agnóstico a la temporalidad en el sentido de que cada backtest es autocontenido.
- **Riesgo menor:** si internamente asume resolución fija para HTF (`htf="1h"` hardcodeado o vía config), revisar que el HTF también escale con el timeframe cuando se analice `4h` (un HTF de 1h para un 4h es coherente; un HTF de 1h para un 1m puede no serlo). Esto es de **configuración**, no de arquitectura.

### 2.2. `scanner_lab.py` — laboratorio de descubrimiento

- **Unidad de análisis:** por diseño, el lab optimiza por `(símbolo, timeframe)`. La presencia documentada de `--timeframes` y de `wfo_lab` con re-optimización por fold confirma que el loop externo es por timeframe.
- **Veredicto:** ✅ **El descubrimiento ya soporta la unidad `activo × timeframe`.**
- **Punto a verificar (crítico):** **cómo escribe el resultado**. Si el writer del YAML hace `config["assets"][symbol] = {...}` dentro del loop de timeframes, **el segundo timeframe sobrescribe al primero**. Si hace `config["assets"].setdefault(symbol, []).append(...)`, entonces ya soporta la estructura de lista.
- **Sin leer el writer, no se puede afirmar.** Esta es la verificación #1 del checklist.

### 2.3. `scanner_config.yaml` — contrato de verdad

- **Esquema observado en la documentación previa:** diccionario `assets:` con clave = símbolo, valor = objeto con `timeframe`, `threshold`, `tp`, `sl`, `validation`. Estructura típica de **una temporalidad por activo**.
- **Veredicto:** ⚠️ **Bloqueante potencial.** El esquema plano por símbolo **no puede representar** `ETH/USDT` en 4h **y** 1h simultáneamente, porque YAML no permite claves duplicadas. Las tres salidas posibles son:
  1. **Esquema de lista por activo** (la propuesta del usuario) → requiere que el consumidor itere listas.
  2. **Clave compuesta** `ETH/USDT:4h` → requiere que `scanner_engine.py` no haga `symbol.split("/")` asumiendo que la parte derecha es solo la quote.
  3. **Esquema plano actual** → solo permite una temporalidad por activo. **Incompatible con el protocolo.**

### 2.4. `scanner_engine.py` — motor operativo

- **Lee el YAML y genera señales.** El docstring documentado dice que no ejecuta backtesting y que solo consume la config aprobada (`_is_approved`).
- **Veredicto:** ⚠️ **Depende del esquema YAML que espere.**
- **Verificación crítica:** ¿itera `for symbol, cfg in assets.items()` asumiendo `cfg["timeframe"]` escalar, o itera `for symbol, cfgs in assets.items(): for cfg in cfgs:`? La respuesta determina si la propuesta del usuario es compatible sin tocar el motor.
- **Segundo punto:** si el engine usa `symbol.split("/")` para obtener base/quote, una clave compuesta tipo `ETH/USDT:4h` **rompe el parseo** (la quote sería `USDT:4h`). Esto descarta la opción 2 salvo que el engine ya haga strip/parseo defensivo.

### 2.5. `streamlit_scanner.py` — dashboard

- **Consume el mismo YAML.** Si el esquema pasa a lista por activo, el dashboard necesita iterar la lista para mostrar cada `(activo, timeframe)` como fila independiente.
- **Veredicto:** ⚠️ **No bloquea la investigación, pero bloquea la visualización** si no se adapta. El dashboard es presentación, no contrato; su impacto es operativo, no metodológico.

---

## 3. Matriz de compatibilidad con la propuesta del usuario

| Componente | ¿Soporta `(activo, timeframe)` como unidad? | ¿Soporta la estructura YAML de lista por activo? |
|---|---|---|
| `WagnerJunkToys4.py` | ✅ Sí (por invocación) | N/A (no lee YAML) |
| `scanner_lab.py` (loop) | ✅ Sí | ⚠️ **Verificar writer** |
| `scanner_config.yaml` (esquema actual) | ❌ No si es dict plano por símbolo | ❌ No sin cambio de esquema |
| `scanner_engine.py` | ⚠️ Depende | ⚠️ **Verificar iteración** |
| `streamlit_scanner.py` | ⚠️ Depende | ⚠️ **Verificar iteración** |

---

## 4. Qué verificar (solo lectura, sin modificar nada)

Estas son las cinco comprobaciones que determinan la respuesta final. No requieren cambios de código, solo inspección:

1. **Writer del lab:** en `scanner_lab.py`, buscar la función que construye el dict de salida. ¿La asignación es `config["assets"][symbol] = {...}` (sobrescribe) o `config["assets"].setdefault(symbol, []).append(...)` (acumula)?
2. **Esquema real del YAML actual:** abrir `scanner_config.yaml` y ver si `assets:` tiene valores escalares/dicts (1 timeframe) o listas (múltiples).
3. **Lector del engine:** en `scanner_engine.py`, buscar cómo itera `assets`. ¿`cfg["timeframe"]` escalar o `for cfg in cfgs`?
4. **Parseo de símbolo:** en `scanner_engine.py`, buscar `split("/")`. Si existe y no hay strip defensivo, la clave compuesta `ETH/USDT:4h` **no es viable**.
5. **Loop del lab sobre timeframes:** confirmar que `--timeframes 1m,3m,5m,15m,30m,1h,2h,4h` ejecuta el pipeline completo (WFO + clasificación + escritura) **por cada** timeframe, no solo el último.

---

## 5. Conclusión de la auditoría

**Lo que la arquitectura actual SÍ permite hoy:**

- Ejecutar el descubrimiento con unidad `activo × timeframe`. El lab ya está diseñado para eso.
- Clasificar cada combinación con PBO, DSR, WFO, N OOS, PF OOS, WR OOS.
- Producir un ranking A/B/C/rechazado **por combinación**.

**Lo que la arquitectura actual probablemente NO permite sin tocar el contrato:**

- **Persistir simultáneamente** `ETH/USDT 4h` y `ETH/USDT 1h` en `scanner_config.yaml` si el esquema es dict plano por símbolo.
- Que `scanner_engine.py` opere ambas configuraciones en paralelo si itera asumiendo un `timeframe` escalar.
- Que `streamlit_scanner.py` muestre ambas entradas si asume una fila por símbolo.

**Veredicto final:**

> La hipótesis es **correcta en el descubrimiento** e **incompleta en la persistencia**. El sistema puede *investigar* `activo × timeframe`, pero el **contrato YAML actual es el punto de fricción**: o ya soporta listas por activo (y entonces el protocolo funciona tal cual), o es dict plano por símbolo (y entonces el protocolo requiere una decisión de esquema antes de la Fase 4 — generación del YAML —, no antes de la Fase 2).

**La respuesta a "¿el YAML actual puede representar correctamente múltiples configuraciones del mismo activo en diferentes temporalidades?" es:**

- **Sí**, si y solo si el esquema actual ya usa **lista de objetos por activo** o **clave compuesta** y el engine/dashboard iteran esa estructura.
- **No**, si el esquema es **dict plano por símbolo** con `timeframe` escalar, como sugiere la documentación previa. En ese caso, el protocolo puede ejecutarse hasta la Fase 3 (clasificación) sin fricción, pero la Fase 4 (YAML) **no puede completarse correctamente** con el contrato actual.

**Sin leer los cinco puntos del checklist, no es posible dar un veredicto definitivo.** La auditoría debe cerrarse con esas cinco comprobaciones antes de autorizar la ejecución masiva del protocolo.
