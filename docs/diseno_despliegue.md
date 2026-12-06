# Diseño de despliegue — Modelo de riesgo de abandono (v1.0.0)

## 1. Usuarios previstos y decisión que apoya
- **Equipo de retención / CRM:** recibe cada mes la lista de clientes activos ordenada por riesgo y decide a quién contactar según su capacidad.
- **Analistas de negocio:** consultan casos individuales en la app (probabilidad y variables que más influyen).
- **No es un sistema de decisión automática:** la oferta de retención la decide una persona.

## 2. Arquitectura propuesta (proporcional al alcance académico)
1. Extracción mensual de clientes activos desde el CRM → CSV/tabla con las 19 variables.
2. Validación de entradas (`src/churn_modelos.validar_entrada`): tipos, rangos y categorías; las filas con errores se reportan y no se puntúan.
3. Puntuación por lotes con el artefacto versionado `models/modelo_churn_v1.0.0.joblib` (SHA-256 `759187070ef24060…`).
4. Entrega: CSV priorizado al CRM (app Streamlit o API FastAPI `POST /puntuar`).
5. Registro de cada ejecución: fecha, versión, número de clientes, distribución de probabilidades y PSI.

## 3. Frecuencias
| Proceso | Frecuencia |
|---|---|
| Puntuación de la cartera activa | Mensual (antes del ciclo de facturación) |
| Monitoreo de deriva (PSI/KS) | Mensual, en cada puntuación |
| Monitoreo de desempeño (recall, precision, PR-AUC con etiquetas reales) | Trimestral, cuando se conozca qué clientes abandonaron (desfase de 1–3 meses) |
| Reentrenamiento programado | Semestral, o antes si se activa un disparador |

## 4. Monitoreo y disparadores de reentrenamiento
- **Deriva de datos:** PSI por variable numérica y de la probabilidad predicha frente a la referencia guardada en el artefacto. PSI < 0.10 estable; 0.10–0.25 revisar; **> 0.25 → reentrenar**. Para categóricas, PSI sobre las frecuencias de cada categoría.
- **Desempeño:** **recall < 0.70** o **precision < 0.45** en dos trimestres consecutivos, o PR-AUC por debajo del límite inferior del IC 95 % de test (0.624) → reentrenar.
- **Calibración:** Brier o ECE trimestral; si la tasa de abandono observada se aleja más de 5 puntos de la predicha media → recalibrar.
- **Cambios de negocio:** nuevos planes, precios o canales de pago → revisar esquema y reentrenar.
- Cada reentrenamiento repite el protocolo del notebook (partición estratificada, CV de 5 folds, umbral fijado antes del test) y se publica como nueva versión con su huella.

## 5. Desempeño esperado (test, 1409 clientes)
- PR-AUC 0.666 (IC 95 %: 0.624–0.710); ROC-AUC 0.849 (IC 95 %: 0.828–0.869).
- Con el umbral 0.232: recall 0.829 (IC 95 %: 0.789–0.864), precision 0.499 (IC 95 %: 0.472–0.527).
- Contactando al 20 % de mayor riesgo se captura el 51% de los abandonos (lift 2.55).

## 6. Riesgos y mitigaciones
| Riesgo | Mitigación |
|---|---|
| Deriva de la población o de la oferta comercial | PSI mensual y disparadores de reentrenamiento |
| Desfase de etiquetas (se sabe quién abandonó meses después) | Monitorear deriva como alerta temprana; evaluar desempeño trimestral |
| Interpretar la importancia de variables como causas | Las explicaciones se presentan como asociaciones; las acciones se validan con pruebas A/B |
| Uso discriminatorio (p. ej., negar beneficios por edad) | Uso limitado a ofrecer retención; revisión periódica de métricas por subgrupo (sección 4.6) |
| Fallos de datos de entrada | Validación estricta y reporte de filas rechazadas |
| Exposición de datos personales | No se publican datos en el repositorio (.gitignore); la app no guarda los CSV cargados |
| Costos de campaña mayores que el beneficio | Ajustar el umbral o la capacidad con la simulación económica (sección 4.8) |
