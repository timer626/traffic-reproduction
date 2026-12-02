FROM ghcr.io/astral-sh/uv:latest AS uv

FROM python:3.11-slim-bookworm AS rbljan
COPY --from=uv /uv /uvx /usr/local/bin/
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /root/traffic-reproduction
RUN uv venv /opt/venv
RUN uv pip install --python /opt/venv/bin/python torch==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
COPY requirements-rbljan.txt .
RUN uv pip install --python /opt/venv/bin/python -r requirements-rbljan.txt
COPY RBLJAN ./RBLJAN
COPY scripts ./scripts
COPY docs ./docs
ENV PATH="/opt/venv/bin:${PATH}"

FROM continuumio/miniconda3 AS mhnet
COPY --from=uv /uv /uvx /usr/local/bin/
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /root/traffic-reproduction
RUN CONDA_OVERRIDE_CUDA=12.4 conda create -y -p /opt/conda-mhnet --override-channels -c conda-forge python=3.11 "dgl=2.2.1=*cuda120*" "libtorch=2.3.1=cuda120*" "pytorch=2.3.1=cuda120*" cuda-libraries=12.4 cudnn=8.9.7.29 cuda-cudart=12.4.99 cuda-cudart_linux-64=12.4.99 libcublas libcufft=11.2.0.44 libcurand libcusolver libcusparse=12.3.0.142 libprotobuf=4.25.3 libgrpc=1.62.2 libuv=1.52.1 re2=2023.09.01 mkl=2023.2.0 torchdata=0.10.1 numpy=1.26.4 pip --no-deps
RUN uv venv --system-site-packages --python /opt/conda-mhnet/bin/python /opt/venv
COPY requirements-mhnet.txt .
RUN uv pip install --no-deps --python /opt/venv/bin/python torchdata==0.7.1 && uv pip install --python /opt/venv/bin/python -r requirements-mhnet.txt
RUN uv pip install --python /opt/venv/bin/python nvidia-cuda-runtime-cu12==12.1.105 nvidia-cublas-cu12==12.1.3.1 nvidia-cufft-cu12==11.0.2.54 nvidia-curand-cu12==10.3.2.106 nvidia-cusolver-cu12==11.4.5.107 nvidia-cusparse-cu12==12.1.0.106
COPY MH-Net ./MH-Net
COPY scripts ./scripts
COPY docs ./docs
ENV PATH="/opt/venv/bin:${PATH}" LD_LIBRARY_PATH="/opt/conda-mhnet/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cufft/lib:/opt/venv/lib/python3.11/site-packages/nvidia/curand/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cusolver/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cusparse/lib" MHNET_PYTHON="/opt/venv/bin/python"
