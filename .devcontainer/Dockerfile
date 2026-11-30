FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_EXCLUDE_NEWER_SPAN=P7D \
    CC=gcc \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    HF_XET_CACHE=/workspace/.cache/huggingface/xet \
    MPLCONFIGDIR=/workspace/.cache/matplotlib \
    JUPYTER_TOKEN=covid-parana

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 build-essential htop nvtop \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir uv==0.13.0

WORKDIR /opt/covid-parana
COPY pyproject.toml uv.lock README.md ./
RUN uv sync

WORKDIR /workspace
EXPOSE 8888
CMD ["sh", "-c", "jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --IdentityProvider.token=${JUPYTER_TOKEN} --ServerApp.root_dir=/workspace"]
