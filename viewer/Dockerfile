# Private viewer image. Code, public manifest and the repo's render fonts only; the DB is mounted read-only.
# Build from the repo root:  docker compose -f viewer/compose.yaml up -d --build
FROM python:3.12-slim
# fonts-liberation: the Liberation Serif/Sans Bold stand-ins render/autofit.py uses (candidate overlay)
RUN apt-get update && apt-get install -y --no-install-recommends fonts-liberation \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "numpy==2.5.5" "pillow==13.0.0" \
 && useradd --uid 1000 --no-create-home --shell /usr/sbin/nologin viewer
WORKDIR /app
COPY viewer/ viewer/
COPY corpus/manifest.csv corpus/manifest.csv
COPY fonts/fonts/ fonts/fonts/
# Inside the container it must listen on all interfaces; compose publishes the port
# on one host IP only. The login check is off by default here (see compose.yaml).
ENV VIEWER_BIND=0.0.0.0 \
    VIEWER_PORT=8765 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER viewer
EXPOSE 8765
CMD ["python", "-m", "viewer", "--config", "/nonexistent.toml"]
