# Hugging Face Space (Docker SDK). Built by scripts/build_space.py; see docs/DEPLOY.md.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/home/user/tiktoken-cache \
    GRADIO_ANALYTICS_ENABLED=False
WORKDIR /home/user/app

COPY --chown=user pyproject.toml ./
COPY --chown=user src ./src
RUN pip install --no-cache-dir ".[ingest,index,demo]"

# The tokenizer vocabulary is downloaded on first use; fetch it at build time so a
# running Space never depends on reaching that host.
USER user
RUN mkdir -p "$TIKTOKEN_CACHE_DIR" && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY --chown=user app.py ./
COPY --chown=user artifacts ./artifacts
COPY --chown=user results ./results

EXPOSE 7860
CMD ["python", "app.py"]
