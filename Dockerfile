FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch wheels keep the image much smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY app ./app

ENV ECOVISION_DB_PATH=/app/data/predictions.db
EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
