# Two-Stage Re-Ranker — serving image
# Build from repo root:  docker build -t reranker-service -f src/serving/Dockerfile .
# Run:                   docker run -p 8000:8000 reranker-service
FROM python:3.11-slim

WORKDIR /app

# System deps for faiss / torch wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (CPU torch keeps the image lean; swap for CUDA base image
# if you want GPU inference in the container).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code + trained artifacts. In practice you'd mount models/ and data/ as
# volumes rather than baking multi-hundred-MB checkpoints into the image;
# both approaches are documented in the serving README.
COPY src/ ./src/
COPY models/ ./models/
COPY data/beauty_reviews_cleaned.parquet ./data/beauty_reviews_cleaned.parquet
COPY data/train_interactions.parquet ./data/train_interactions.parquet

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
