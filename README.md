# Reproducible RBLJAN and MH-Net Pipeline

The pipeline downloads the source data, performs preprocessing, creates fixed train/test sets, trains the models, and collects metrics. Everything runs in Docker containers; no local Python installation is required.

## Requirements

- Docker with Compose support;
- NVIDIA Container Runtime for GPU execution;
- Internet access to download dependencies and datasets.

## Tested Environment

The experiments were run on the following server:

- OS: Ubuntu 26.04 LTS;
- GPU: 1 x NVIDIA A4000 with 16 GB VRAM;
- CPU: 8 vCPU;
- RAM: 32 GB;
- Disk: 128 GB.

## Full Run

```bash
./run_pipeline.sh --build
```

Sequence:

1. Download the original USTC-TFC2016 and ISCX-VPN datasets.
2. Run the original RBLJAN preprocessing (`data_preprocessing.py`).
3. Run five RBLJAN variants on each dataset: CNN, RNN, MLP, no-GAN, and Flow.
4. Build fixed splits and 8-bit/4-bit graphs for MH-Net.
5. Run MH-Net on each dataset.
6. Collect Accuracy, macro-Precision, macro-Recall, and macro-F1.

The methods run sequentially to avoid exhausting VRAM and RAM.

For a one-epoch end-to-end check:

```bash
EPOCHS=1 ./run_pipeline.sh --build
```

This verifies execution; one-epoch metrics are not comparable with the full training results.

## Environment Check

```bash
docker compose run --rm rbljan python scripts/smoke_test.py --method rbljan
docker compose run --rm mhnet python scripts/smoke_test.py --method mhnet
```

Both commands should output `*_GPU_SMOKE_OK`.

## Results

Results are saved in the `traffic_results` named volume:

- `metrics.csv` — all metrics and log paths;
- `metrics_no_log_path.csv` — a copy without log paths;
- trained models — the `traffic_models` volume;
- logs — the `traffic_logs` volume;
- split manifests — the `traffic_splits` volume.

To find the volume locations on the host, run:

```bash
docker volume inspect traffic_results
```

## Reuse and Cleanup

Images are rebuilt only when `--build` is passed. Data, splits, models, and logs are preserved in named volumes, so rerunning the pipeline does not require downloading the data again.

To delete all volumes, use `docker compose down -v` only if the results are no longer needed: this will delete the data and models.

## Environments

- Python 3.11 and uv for Python dependencies;
- PyTorch 2.3.1;
- DGL 2.2.1 with CUDA 12 via conda-forge;
- the original `.so` files are not modified.

## Data Splitting

- ISCX-VPN: 10% of flows, followed by a 90/10 train/test split;
- USTC-TFC: 1% of flows, followed by a 90/10 train/test split;
- splitting is performed on whole bidirectional flows, with no `flow_id` overlap;
- `random_state=41` for splitting, seed 2022 for the 200,000-packet-per-class limit, and seed 42 for training;
- representativeness limitations and the use of the test set as validation are described in `docs/data_splits.md`.

## Structure

- `Dockerfile` — separate `rbljan` and `mhnet` targets;
- `docker-compose.yml` — download/train/evaluate/metrics services and named volumes;
- `scripts/download_data.py` — idempotent data download;
- `scripts/prepare_rbljan_data.py` — original RBLJAN preprocessing;
- `scripts/run_rbljan.py`, `scripts/run_mhnet.py` — method runners;
- `scripts/collect_metrics.py` — final CSV files;
- `scripts/smoke_test.py` — CUDA and compatibility checks.