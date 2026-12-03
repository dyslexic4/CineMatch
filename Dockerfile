FROM python:3.11-slim
WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY api.py engine.py artifacts.joblib ./
COPY frontend ./frontend
ENV PORT=7860
CMD uvicorn api:app --host 0.0.0.0 --port ${PORT}
