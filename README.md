# Riesgo de abandono de clientes — Telco (CRISP-DM)

Modelo de clasificación que estima la probabilidad de que un cliente abandone los servicios de telefonía e internet, para **priorizar campañas de retención**. Proyecto de Big Data de la Maestría en Ciencia de Datos y Automatización (Universidad de El Salvador).

- **App (Streamlit):** https://proyecto-bigdata-churn.streamlit.app
- **API (FastAPI):** https://proyecto-bigdata-churn-api.onrender.com — documentación interactiva en [`/docs`](https://proyecto-bigdata-churn-api.onrender.com/docs), estado en [`/salud`](https://proyecto-bigdata-churn-api.onrender.com/salud)
- **Repositorio:** https://github.com/joscastro-ing/proyecto-bigdata-churn

## Modelo

| Elemento | Valor |
|---|---|
| Algoritmo | XGBoost (sin calibración adicional) |
| Umbral operativo | 0.232 (máximo F2 con precision ≥ 0.50, fijado antes del test) |
| PR-AUC (test) | 0.666 (IC 95 %: 0.624–0.710) |
| ROC-AUC (test) | 0.849 |
| Recall / precision (test) | 0.829 / 0.499 |
| Datos | IBM *Telco Customer Churn* (7 043 clientes, datos de muestra de una compañía ficticia) |

Detalles, limitaciones y usos no recomendados: [`docs/model_card.md`](docs/model_card.md). Diseño de despliegue y monitoreo: [`docs/diseno_despliegue.md`](docs/diseno_despliegue.md).

## Estructura

```
app/app.py            Aplicación Streamlit (cliente individual, lotes CSV, ficha del modelo)
app/api.py            API FastAPI (GET /salud, POST /puntuar)
src/churn_modelos.py  Clase del modelo, validación de entradas, puntuación y explicaciones
models/               Artefacto modelo_churn_v1.0.0.joblib + metadatos .json (SHA-256)
data/ejemplo_lote.csv 25 clientes de ejemplo para probar la puntuación por lotes
docs/                 Model card, diseño de despliegue y diccionario de datos
render.yaml           Configuración de la API en Render (plan gratuito)
Dockerfile            Contenedor opcional para otras plataformas
```

## Ejecutar en local

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py           # app en http://localhost:8501
uvicorn app.api:app --reload       # API en http://localhost:8000/docs
```

Las versiones de `requirements.txt` son las del entrenamiento del modelo (Python 3.13, scikit-learn 1.6.1, XGBoost 3.4.1); otras versiones pueden impedir que el artefacto cargue. `requirements_entrenamiento.txt` contiene el entorno completo usado en el notebook.

## Usar la API

```bash
curl -X POST https://proyecto-bigdata-churn-api.onrender.com/puntuar \
  -H "Content-Type: application/json" \
  -d '[{"customerID":"7590-VHVEG","gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,"PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85}]'
```

Respuesta: probabilidad de abandono, clasificación según el umbral y prioridad dentro del lote. Las entradas con categorías o rangos inválidos se rechazan con código 422 y el detalle de cada error.

## Despliegue

- **Streamlit Community Cloud (en uso):** app desde este repositorio, rama `main`, archivo `app/app.py`, Python 3.13 (en *Advanced settings*). Se redespliega sola con cada `git push`.
- **Render (en uso):** *New → Web Service → Public Git Repository* con este repositorio; Render detecta el `Dockerfile`. Plan Free, health check `/salud`. Al no estar conectado por GitHub App, los cambios se publican con *Manual Deploy → Deploy latest commit*.
- **Render (alternativa):** *New → Blueprint* (usa `render.yaml`, runtime Python) o *Web Service* con build `pip install -r requirements.txt` y start `uvicorn app.api:app --host 0.0.0.0 --port $PORT`.

En los planes gratuitos la app se suspende tras 12 h sin visitas y la API tras 15 min sin tráfico; la primera solicitud después de una pausa tarda en responder.

## Uso responsable

El puntaje apoya la priorización de ofertas de retención con revisión humana. No debe usarse para negar servicios, fijar precios individuales ni tomar decisiones automáticas. El repositorio no contiene datos de clientes reales ni credenciales.
