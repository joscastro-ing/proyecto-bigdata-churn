"""Prototipo Streamlit — Priorización de clientes con riesgo de abandono (Telco)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from joblib import load

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from churn_modelos import CATEGORIAS, RANGOS, VARIABLES, explicar, puntuar, validar_entrada  # noqa: E402

st.set_page_config(page_title="Riesgo de abandono · Telco", layout="wide")


@st.cache_resource
def cargar_modelo():
    rutas = sorted((RAIZ / "models").glob("modelo_churn_v*.joblib"))
    if not rutas:
        st.error("No se encontró el modelo en models/. Ejecute primero el notebook."); st.stop()
    return load(rutas[-1])


art = cargar_modelo()
st.title("Priorización de clientes con riesgo de abandono")
st.caption(f"Modelo {art['nombre_modelo']} · versión {art['version']} · umbral {art['umbral']:.3f}. "
           "Herramienta de apoyo: la decisión final corresponde al equipo de retención.")

ETIQUETAS = {"gender": "Género", "SeniorCitizen": "Adulto mayor (0/1)", "Partner": "Tiene pareja",
             "Dependents": "Tiene dependientes", "tenure": "Antigüedad (meses)", "PhoneService": "Telefonía",
             "MultipleLines": "Varias líneas", "InternetService": "Servicio de internet",
             "OnlineSecurity": "Seguridad en línea", "OnlineBackup": "Respaldo en línea",
             "DeviceProtection": "Protección de equipos", "TechSupport": "Soporte técnico",
             "StreamingTV": "TV por streaming", "StreamingMovies": "Películas por streaming",
             "Contract": "Tipo de contrato", "PaperlessBilling": "Factura electrónica",
             "PaymentMethod": "Método de pago", "MonthlyCharges": "Cargo mensual ($)",
             "TotalCharges": "Cargos acumulados ($)"}

tab1, tab2, tab3 = st.tabs(["Cliente individual", "Puntuación por lotes (CSV)", "Acerca del modelo"])

with tab1:
    with st.form("cliente"):
        cols = st.columns(3)
        entrada = {}
        for i, var in enumerate(VARIABLES):
            with cols[i % 3]:
                if var in CATEGORIAS:
                    entrada[var] = st.selectbox(ETIQUETAS[var], CATEGORIAS[var], key=var)
                else:
                    lo, hi = RANGOS[var]
                    defecto = {"tenure": 12, "MonthlyCharges": 70.0, "TotalCharges": 840.0}[var]
                    paso = 1 if var == "tenure" else 1.0
                    entrada[var] = st.number_input(ETIQUETAS[var], min_value=type(defecto)(lo),
                                                   max_value=type(defecto)(hi), value=defecto, step=paso, key=var)
        enviado = st.form_submit_button("Calcular riesgo")
    if enviado:
        datos, errores, _ = validar_entrada(pd.DataFrame([entrada]))
        if errores:
            for e in errores: st.error(e)
        else:
            res = puntuar(art, datos).iloc[0]
            c1, c2 = st.columns(2)
            c1.metric("Probabilidad de abandono", f"{res.prob_abandono:.1%}")
            c2.metric("Clasificación", res.clasificacion)
            contrib = explicar(art, datos).iloc[0].sort_values()
            st.subheader("Variables que más influyen en esta estimación")
            st.caption("Contribuciones en log-odds del modelo explicativo. Positivas = aumentan el riesgo. "
                       "Son asociaciones aprendidas de los datos, no causas.")
            top = pd.concat([contrib.head(5), contrib.tail(5)]).drop_duplicates()
            st.bar_chart(top.rename(index=ETIQUETAS).rename("contribución"), horizontal=True)

with tab2:
    st.write("El CSV debe incluir las 19 variables del modelo (una fila por cliente). "
             "Puede incluir `customerID`, que se conserva en la salida.")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        bruto = pd.read_csv(archivo, dtype=str)
        datos, errores, valido = validar_entrada(bruto)
        if datos is None:
            st.error(errores[0])
        else:
            st.info(f"Filas válidas: {int(valido.sum())} de {len(bruto)}.")
            if errores:
                with st.expander(f"{len(errores)} problemas encontrados (filas excluidas)"):
                    st.write("\n".join(f"- {e}" for e in errores[:200]))
            if len(datos):
                res = puntuar(art, datos)
                n_riesgo = int((res.clasificacion == "Riesgo de abandono").sum())
                capacidad = st.slider("Capacidad de contacto (% de clientes con mayor riesgo)", 1, 100, 20)
                res["contactar"] = res.prioridad <= int(np.ceil(len(res) * capacidad / 100))
                c1, c2, c3 = st.columns(3)
                c1.metric("Clientes puntuados", len(res))
                c2.metric("Sobre el umbral", n_riesgo)
                c3.metric("A contactar según capacidad", int(res.contactar.sum()))
                st.dataframe(res.head(50), use_container_width=True)
                st.download_button("Descargar clientes priorizados (CSV)", res.to_csv(index=False).encode("utf-8"),
                                   "clientes_priorizados.csv", "text/csv")

with tab3:
    m = art["metricas_test"]
    st.write(f"**Modelo:** {art['nombre_modelo']} · calibración: {art['calibracion']} · "
             f"umbral: {art['umbral']:.3f} · entrenado el {art['fecha'][:10]}")
    st.table(pd.DataFrame({"Métrica (test)": list(m), "Valor": [f"{v:.3f}" for v in m.values()]}))
    st.warning("Uso previsto: priorizar campañas de retención. No usar para negar servicios, fijar precios "
               "individuales ni tomar decisiones automáticas sin revisión humana. Ver docs/model_card.md.")
