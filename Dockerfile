FROM python:3.12-slim
WORKDIR /app

# The CPU build of torch; the default one can pull gigabytes of GPU libraries.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-cache-dir .

# The corpus, embeddings and logs are mounted at run time, never built into the image.
RUN useradd --create-home matcher && mkdir data cache && chown matcher data cache
USER matcher
ENV HF_HOME=/app/data/huggingface HF_HUB_DISABLE_TELEMETRY=1

EXPOSE 8000
# Listens on every address inside the container; publish it to 127.0.0.1 only.
CMD ["uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
