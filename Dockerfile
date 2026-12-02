FROM ghcr.io/astral-sh/uv:latest AS uv

FROM python:3.11-slim-bookworm AS rbljan
COPY --from=uv /uv /uvx /usr/local/bin/
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /root/traffic-reproduction
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
COPY RBLJAN/pyproject.toml RBLJAN/uv.lock ./RBLJAN/
RUN uv sync --project RBLJAN --frozen
COPY RBLJAN ./RBLJAN
COPY scripts ./scripts
COPY docs ./docs
ENV PATH="/opt/venv/bin:${PATH}"

FROM continuumio/miniconda3 AS mhnet
COPY --from=uv /uv /uvx /usr/local/bin/
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /root/traffic-reproduction
COPY docker/mhnet-environment.yml /opt/mhnet-environment.yml
RUN CONDA_OVERRIDE_CUDA=12.4 conda env create -p /opt/conda-mhnet -f /opt/mhnet-environment.yml
RUN uv venv --system-site-packages --python /opt/conda-mhnet/bin/python /opt/venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
COPY MH-Net/pyproject.toml MH-Net/uv.lock ./MH-Net/
RUN uv sync --project MH-Net --frozen
RUN uv pip install --no-deps --python /opt/venv/bin/python torchdata==0.7.1
COPY MH-Net ./MH-Net
COPY scripts ./scripts
COPY docs ./docs
ENV PATH="/opt/venv/bin:${PATH}" LD_LIBRARY_PATH="/opt/conda-mhnet/lib" MHNET_PYTHON="/opt/venv/bin/python"
