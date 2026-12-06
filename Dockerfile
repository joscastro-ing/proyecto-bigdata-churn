# Contenedor opcional (Cloud Run, Koyeb u otra plataforma). Por defecto sirve la API.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8080
CMD uvicorn app.api:app --host 0.0.0.0 --port ${PORT}
# Para servir la app Streamlit:
# CMD streamlit run app/app.py --server.port ${PORT} --server.address 0.0.0.0
