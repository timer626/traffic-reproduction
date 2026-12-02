# Воспроизводимый pipeline RBLJAN и MH-Net

Pipeline скачивает исходные данные, выполняет предобработку, создаёт зафиксированные train/test-наборы, обучает модели и собирает метрики. Все действия выполняются в Docker-контейнерах, локальная установка Python не требуется.

## Требования

- Docker с поддержкой Compose;
- NVIDIA Container Runtime для запуска на GPU;
- доступ в интернет для скачивания зависимостей и датасетов.

## Полный запуск

```bash
./run_pipeline.sh --build
```

Последовательность:

1. Скачивание исходных USTC-TFC2016 и ISCX-VPN.
2. Исходная предобработка RBLJAN (`data_preprocessing.py`).
3. Пять вариантов RBLJAN на каждом наборе: CNN, RNN, MLP, no-GAN и Flow.
4. Построение fixed split и 8-bit/4-bit графов для MH-Net.
5. MH-Net на каждом наборе.
6. Сбор Accuracy, macro-Precision, macro-Recall и macro-F1.

Методы выполняются последовательно, чтобы не исчерпать VRAM и RAM.

## Проверка окружения

```bash
docker compose run --rm rbljan python scripts/smoke_test.py --method rbljan
docker compose run --rm mhnet python scripts/smoke_test.py --method mhnet
```

Обе команды должны вывести `*_GPU_SMOKE_OK`.

## Результаты

Результаты сохраняются в named volume `traffic_results`:

- `metrics.csv` — все метрики и пути к журналам;
- `metrics_no_log_path.csv` — копия без путей к журналам;
- обученные модели — volume `traffic_models`;
- журналы — volume `traffic_logs`;
- манифесты split — volume `traffic_splits`.

Местоположение volumes на хосте можно узнать так:

```bash
docker volume inspect traffic_results
```

## Повторное использование и очистка

Образы пересобираются только при передаче `--build`. Данные, split, модели и журналы сохраняются в named volumes, поэтому повторный запуск не требует загрузки данных заново.

Для полного удаления volumes используйте `docker compose down -v` только если результаты больше не нужны: это удалит данные и модели.

## Окружения

- Python 3.11 и uv для Python-зависимостей;
- PyTorch 2.3.1;
- DGL 2.2.1 с CUDA 12 через conda-forge;
- исходные файлы `.so` не модифицируются.

## Разбиение данных

- ISCX-VPN: 10% потоков, затем 90/10 train/test;
- USTC-TFC: 1% потоков, затем 90/10 train/test;
- split по целым двунаправленным потокам, без пересечений `flow_id`;
- `random_state=41` для split, seed 2022 для ограничения 200 000 пакетов на класс, seed 42 для обучения;
- ограничения репрезентативности и использования test как validation описаны в `docs/data_splits.md`.

## Структура

- `Dockerfile` — отдельные targets `rbljan` и `mhnet`;
- `docker-compose.yml` — download/train/evaluate/metrics и named volumes;
- `scripts/download_data.py` — идемпотентная загрузка данных;
- `scripts/prepare_rbljan_data.py` — исходная предобработка RBLJAN;
- `scripts/run_rbljan.py`, `scripts/run_mhnet.py` — запуск методов;
- `scripts/collect_metrics.py` — итоговые CSV;
- `scripts/smoke_test.py` — проверка CUDA и совместимости.
