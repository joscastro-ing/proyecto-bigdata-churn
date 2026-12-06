# Model card — Riesgo de abandono Telco (v1.0.0)

## Propósito
Estimar la probabilidad de que un cliente activo cancele sus servicios para **priorizar campañas de retención**. Clasificación binaria (1 = abandona).

## Modelo
- Algoritmo: **XGBoost**, sin calibración adicional (sus probabilidades OOF ya eran fiables: Brier 0.133, ECE 0.009); umbral operativo **0.232** (máximo F2 con precision ≥ 0.50, fijado con predicciones OOF antes del test).
- Hiperparámetros: `{"learning_rate": 0.0361133285557081, "max_depth": 3, "subsample": 0.81555127139891, "colsample_bytree": 0.9070945032621925, "min_child_weight": 10.847625838949646, "reg_lambda": 6.803026174825146, "reg_alpha": 0.004592489628940043}`
- Entrenado el 2026-12-06 · semilla 42 · huella de partición `881db7a2239cdaef…` · artefacto SHA-256 `759187070ef24060…`.

## Datos
- IBM *Telco Customer Churn* (muestra pública de una compañía ficticia): 7 043 clientes, 19 predictores, 26.5 % de abandono.
- Partición estratificada 80/20 (5 634 entrenamiento con CV de 5 folds; 1 409 test). Los 11 clientes con antigüedad 0 se conservan con `TotalCharges = 0`.
- Datos transversales (una foto en el tiempo): no hay historial ni fecha de abandono.

## Métricas (test, IC 95 % bootstrap)
| Métrica | Valor |
|---|---|
| PR-AUC | 0.666 (IC 95 %: 0.624–0.710) |
| ROC-AUC | 0.849 (IC 95 %: 0.828–0.869) |
| Recall | 0.829 (IC 95 %: 0.789–0.864) |
| Precision | 0.499 (IC 95 %: 0.472–0.527) |
| F1 | 0.623 (IC 95 %: 0.595–0.650) |
| F2 | 0.732 (IC 95 %: 0.700–0.760) |
| Brier | 0.134 (IC 95 %: 0.126–0.143) |

Referencia: logística por defecto PR-AUC 0.633; azar 0.265.

## Desempeño por subgrupos (test)
| Grupo | Recall | FPR | Tasa de alerta |
|---|---|---|---|
| gender = Female | 0.81 | 0.29 | 0.44 |
| gender = Male | 0.85 | 0.31 | 0.44 |
| SeniorCitizen = 0 | 0.79 | 0.27 | 0.39 |
| SeniorCitizen = 1 | 0.95 | 0.53 | 0.72 |
| Partner = No | 0.88 | 0.40 | 0.56 |
| Partner = Yes | 0.74 | 0.21 | 0.31 |
| Dependents = No | 0.87 | 0.38 | 0.53 |
| Dependents = Yes | 0.66 | 0.16 | 0.24 |

## Limitaciones
- Dataset de muestra de una empresa ficticia; el desempeño en datos reales debe verificarse antes de usarlo.
- Las explicaciones (SHAP, coeficientes) describen asociaciones del modelo, no causas del abandono.
- La probabilidad de abandono no equivale a la probabilidad de aceptar una oferta; el efecto de la campaña requiere pruebas controladas.
- El umbral y la simulación económica dependen de supuestos de costo y valor del cliente.

## Usos no recomendados
- Negar servicios, cambiar precios individualmente o tomar decisiones automáticas sin revisión humana.
- Usar el puntaje con poblaciones distintas (otro país, otro portafolio) sin revalidar.
- Tomar decisiones basadas en género o edad: estas variables tienen poca importancia en el modelo y deben vigilarse por equidad.
