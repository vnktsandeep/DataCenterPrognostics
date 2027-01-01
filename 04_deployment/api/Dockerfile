FROM python:3.11-slim

WORKDIR /app

COPY 04_deployment/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY 04_deployment/api/ .

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
