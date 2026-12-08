FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src/__init__.py src/__init__.py
COPY src/config.py src/config.py
COPY src/pipeline.py src/pipeline.py
COPY src/api.py src/api.py
COPY models/champion_model.joblib models/champion_model.joblib
COPY models/champion_metadata.json models/champion_metadata.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
