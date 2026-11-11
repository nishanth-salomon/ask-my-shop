FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src ./src
COPY demo_corpus ./demo_corpus
ENV PYTHONPATH=/app/src
# the local embedding model (~130 MB) downloads on first use into /app/data/models; mount a volume there to keep it
RUN useradd -m app && mkdir -p /app/data/models /app/logs && chown -R app /app/data /app/logs
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "askshop.api:app", "--host", "0.0.0.0", "--port", "8000"]
