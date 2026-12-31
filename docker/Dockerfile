FROM python:3.12-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    MODEL_DIR=/app/models/distilbert-fpb \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.14.1+cpu"

# Install the remaining API dependencies
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Create a non-root application user
RUN useradd --create-home --uid 10001 app

# Copy the application and trained model
COPY --chown=app:app src/ ./src/
COPY --chown=app:app models/distilbert-fpb/ ./models/distilbert-fpb/

USER app

EXPOSE 8000

CMD ["sh", "-c", "uvicorn sentiment.api:app --host 0.0.0.0 --port ${PORT:-8000}"]