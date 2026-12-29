# Scrappy The Dog

## 1. Qué es Scrappy The Dog

**Scrappy The Dog** es un proyecto experimental de investigación autónoma de patrones. No es un bot, no es un indicador y no es una caja negra. Su pregunta central es:

> *"¿Existe información nueva, reproducible y estadísticamente demostrable?"*

A diferencia de una estrategia tradicional, Scrappy no busca "una señal que funcione", sino **descubrir hipótesis** y someterlas a un protocolo de validación que pueda **matarlas** o **promoverlas con evidencia**[reference:21].

---

## 2. Archivos involucrados

El proyecto vive en dos carpetas del repositorio:

| Carpeta | Archivo | Contenido |
|---|---|---|
| `Scrappy the dog/` | `Scarppy the dog 1.txt` | Documento fundacional (especificación v1.0 post-auditoría)[reference:22] |
| `Scarappy the dog/` | `Scrappy the dog 1 Manual.txt` | Auditoría del resumen ejecutivo (calificación 7,1/10 como comunicación, 5,8/10 como especificación)[reference:23] |

---

## 3. Concepto matemático

### 3.1 El "Cero" como eje metodológico

Scrappy define un **Cero** operativo: el conjunto de baselines que toda hipótesis debe superar. No basta con superar un baseline; la condición real es superar al **mejor** baseline con intervalo de confianza, permutación, fragilidad contra los otros dos, FDR, replicación por dos implementaciones independientes y walk-forward[reference:24].

### 3.2 Hipótesis vs. implementación

Una de las correcciones fundamentales de la auditoría es separar **hipótesis** de **implementación**. Un modelo es una implementación; una hipótesis puede tener varias implementaciones. Una hipótesis se confirma cuando ≥ 2 implementaciones independientes se separan del Cero[reference:25].

### 3.3 Conocimiento negativo

Scrappy registra qué funcionó, qué falló y por qué falló. El conocimiento negativo es información valiosa: una hipótesis que muere deja un registro reutilizable para futuras generaciones.

---

## 4. Relación con descubrimiento de patrones

Scrappy invierte la lógica tradicional:

- **Estrategia tradicional:** busca una señal que funcione.
- **Scrappy:** pregunta → hipótesis → destruir → sobrevive lo que aporta.

El laboratorio no busca confirmar hipótesis; busca **matarlas** o **promoverlas con evidencia**. Cualquier ambigüedad que permita autoengaño debe eliminarse antes de escribir código[reference:26].

---

## 5. Diferencia con una estrategia tradicional

| Aspecto | Estrategia tradicional | Scrappy |
|---|---|---|
| Objetivo | Encontrar una señal rentable | Descubrir información nueva y reproducible |
| Método | Optimizar parámetros | Pregunta → hipótesis → destruir → sobrevivir |
| Validación | Backtest histórico | Cero + CI + permutación + FDR + replicación + walk-forward |
| Conocimiento negativo | Se descarta | Se registra como información |
| Promesa de rentabilidad | Implícita | Explícitamente negada |

---

## 6. Estado del proyecto

La documentación fundacional indica que la implementación es **parcial en alpha**. Algunos conceptos están definidos pero no completamente operativos:

- La cola de hipótesis es `FixedQueue`; no hay generación automática de hipótesis (eso es objetivo de fase Gamma)[reference:27].
- La reproducibilidad está definida por diseño; la implementación verificada está en beta[reference:28].
- El resumen ejecutivo sobregira algunas afirmaciones; la auditoría corrige el lenguaje para no prometer más de lo que el proyecto puede sostener[reference:29].

---

## 7. Relación con el resto del repositorio

Scrappy The Dog es una **línea de investigación paralela** al backtester y al scanner. Mientras `WagnerJunkToys4.py` y el scanner se centran en una estrategia SHORT concreta, Scrappy explora la posibilidad de un laboratorio de descubrimiento de patrones más general.

No comparte código con `WagnerJunkToys4.py` ni con `scanner_lab.py`. Su valor es metodológico: aporta el marco de "Cero", conocimiento negativo y separación hipótesis/implementación que puede inspirar futuras iteraciones del laboratorio principal.

---

## 8. Experimento y conclusiones

**Experimento realizado.** Auditoría crítica del documento anterior (alpha) y reconstrucción del documento fundacional desde cero. Se identificaron contradicciones (C1–C3), módulos redundantes (R1–R4) y conceptos mal definidos (D1–D2)[reference:30].

**Conclusiones.**

- El proyecto es útil como **documento de comunicación**, pero no como especificación operativa hasta que se implementen las correcciones[reference:31].
- La pregunta central (*"¿existe información nueva, reproducible y estadísticamente demostrable?"*) es válida y está bien definida[reference:32].
- La inversión de lógica (*pregunta → hipótesis → destruir → sobrevive lo que aporta*) es correcta.
- El conocimiento negativo como información es un principio valioso.
- La negativa explícita a prometer rentabilidad es correcta y debe mantenerse.
