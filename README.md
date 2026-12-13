# Road Damage Detector

[![CI/CD](https://github.com/Sarra-dev/road_damage_detection_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Sarra-dev/road_damage_detection_project/actions/workflows/ci.yml)

An automatic road damage detector based on deep learning, delivered through a reproducible MLOps workflow.
A YOLO object detection model locates and classifies **cracks and potholes** in road images.

| Class | Description |
| :--- | :--- |
| `longitudinal_crack` | crack running along the road |
| `transverse_crack` | crack running across the road |
| `alligator_crack` | web-like network of cracks |
| `pothole` | hole in the road surface |

**Team:** Sarra-dev · ines-belkahla · weslatiwissem

---

## Project status

 **≈ 55%**

- ✅ **Data:** RDD2022 (Czech + India) downloaded, validated and versioned with DVC
- ✅ **Baseline:** YOLOv8s trained on a Kaggle T4 GPU: **mAP50 0.364 · mAP50-95 0.161** on the test split
- ✅ **Best model so far:** YOLO26s (exp6), same setup as the baseline: **mAP50 0.384 · mAP50-95 0.172** on the test split, better than the seed noise on both splits
- ✅ **Tracking:** MLflow logs params, training curves, per-class metrics and weights
- ✅ **Evaluation:** results per split, country and class, plus run comparison logged in MLflow (baseline vs experiments, with the run-to-run seed noise measured)
- ✅ **Experiments:** exp3, exp4 (960 px) and exp5 (YOLO11s) rejected against the baseline; **exp6 (YOLO26s) accepted** (first run to beat it)
- ✅ **Docker:** tooling image + `docker-compose.yml` (MLflow server and run comparison)
- ✅ **CI/CD:** GitHub Actions (lint, unit tests, Docker build, image published to GHCR on `main`)
- ✅ **Model registry:** the selected weights are registered in MLflow (`road-damage-detector`, alias `champion`), only if the comparison accepted the run
- ✅ **API:** FastAPI backend (`POST /predict`) that serves the `champion` model, also as a service in `docker-compose.yml`
- ✅ **Monitoring:** Prometheus + Grafana, system metrics, data-drift and prediction-quality monitoring
- ✅ **Orchestration:** Prefect pipeline (data checks, validation, tests, API health) and a scheduled drift check that triggers retraining (Continuous Training)
- ⏳ **Next:** deployment to a server, automatic retraining on a GPU worker

---

## Project structure

```
road_damage_detection_project/
├── .github/workflows/ci.yml  # CI/CD: lint + tests + Docker build/push
├── configs/
│   └── rdd.yaml              # dataset definition (paths + 4 class names)
├── data/
│   ├── raw/rdd2022.dvc       # DVC pointer to the raw dataset
│   └── processed/            # boxes.csv (output of the validate stage)
├── docs/images/              # figures used in this README
├── models/                   # best.pt (output of the train stage)
├── scripts/
│   └── run_comparison.sh     # log baseline + new run to MLflow, then compare them
├── src/
│   ├── download_data.py      # download Czech + India from Hugging Face (with retries)
│   ├── validate_data.py      # label checks and dataset statistics
│   ├── check_images.py       # image resolution per country
│   ├── data_utils.py         # rare-class oversampling
│   ├── train.py              # YOLOv8 training + MLflow logging
│   ├── evaluate.py           # evaluation per split / country / class
│   ├── compare_evals.py      # side-by-side comparison of eval tables (terminal)
│   ├── log_kaggle_run.py     # log a finished Kaggle run into MLflow
│   ├── compare_logic.py      # comparison + decision rules (pure pandas, unit-tested)
│   ├── model_registry.py     # register the accepted model in MLflow / fetch the champion
│   ├── detector.py           # YOLO wrapper + model loading (MODEL_PATH or registry)
│   ├── api.py                # FastAPI backend
│   ├── metrics.py            # in-memory monitoring metrics served on /metrics
│   └── compare_runs_mlflow.py# log a baseline-vs-new comparison run to MLflow
├── tests/                    # pytest: data helpers, decision rules, model registry, API
├── Dockerfile                # tooling image (CPU)
├── docker-compose.yml        # MLflow server + comparison job
├── dvc.yaml / dvc.lock       # DVC pipeline (validate → train → evaluate)
├── params.yaml               # quick-test config (CPU)
├── params.kaggle.yaml        # full baseline config (GPU)
├── params.exp1.yaml          # experiment: rare-class oversampling
├── params.exp2.yaml          # experiment: YOLOv8m
├── params.exp3.yaml          # experiment: longer training, cosine LR
├── params.exp5_yolo11s.yaml  # experiment: YOLO11s (baseline setup, only the model changes)
├── params.exp6_yolo26s.yaml  # experiment: YOLO26s (baseline setup, only the model changes)
├── params.baseline_seed1.yaml# baseline with another seed: measures the run-to-run noise
├── metrics.json              # metrics of the last training run
├── requirements.txt          # full dependencies (training, evaluation)
├── requirements-api.txt      # extra dependencies of the API
└── requirements-ci.txt       # light dependencies (lint, tests, comparison, API tests)
```

Experiment 4 (960 px) is defined as a preset in the Kaggle notebook (`EXPERIMENT = "exp4_imgsz960"`); the notebook also has the presets of exp5, exp6 and `baseline_seed1`. The parameters of every run are saved in its results zip as `params.run.yaml`.

---

## Dataset

**RDD2022** (Road Damage Dataset 2022), Czech Republic and India subsets, downloaded from the Hugging Face mirror [`dronefreak/RDD2022`](https://huggingface.co/datasets/dronefreak/RDD2022) (license CC BY-SA 4.0).

| Split | Images | Share |
| :--- | ---: | ---: |
| Train | 7,330 | 70% |
| Validation | 1,603 | 15% |
| Test | 1,602 | 15% |
| **Total** | **10,535** | |

- Annotations are YOLO-format bounding boxes (one `.txt` label file per image).
- The country is read from the file name prefix (`Czech_…`, `India_…`).
- Transverse cracks are the rarest class (84 boxes in validation), and the Czech data has no potholes in validation or test.

> Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection*, Geoscience Data Journal, 2023.

---

## Installation

```bash
git clone https://github.com/Sarra-dev/road_damage_detection_project.git
cd road_damage_detection_project

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
```

### Get the data

```bash
dvc pull                          # dvc
# or
python src/download_data.py       # Hugging Face
```

### Check the data

```bash
python src/validate_data.py       # images per split/country, boxes per class -> data/processed/boxes.csv
python src/check_images.py        # image resolution per country
```

---

## How to run

### 1. Quick test (CPU, a few minutes)

Runs the whole pipeline on 5% of the data (YOLOv8n, 1 epoch) to check that everything works. The score is not meaningful.

```bash
dvc repro
```

### 2. Train the baseline (GPU, e.g. Kaggle T4, ≈ 1.3 h)

YOLOv8s, 50 epochs, 640 px, batch 16, seed 42.

```bash
python src/train.py params.kaggle.yaml
```

The best weights are saved to `models/best.pt` and the final metrics to `metrics.json`.

### 3. Run an experiment

Each experiment is defined by its own params file (or, on Kaggle, by a preset of the notebook):

```bash
python src/train.py params.exp1.yaml
```

### 4. Test the baseline

```bash
# Evaluate models/best.pt per split, country and class -> eval_metrics.json, eval_table.csv
python src/evaluate.py params.kaggle.yaml

# Predict on one road image
yolo detect predict model=models/best.pt source=path/to/road_image.jpg imgsz=640

# Compare two runs in the terminal (the first one is the reference)
python src/compare_evals.py baseline=path/to/baseline/eval_table.csv exp4=path/to/exp4/eval_table.csv --split test
```

### 5. View the runs in MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000. In MLflow 3, use the **Model training** tab (not *GenAI*) to see the runs table.

---

## Compare a new run with the baseline in MLflow

Training runs on Kaggle, so each run comes back as a `results_<EXPERIMENT>.zip` that contains its own `mlflow.db`. The scripts below put the baseline and the new run into **one** MLflow experiment (`road-damage-detection`) and compare them.

```bash
# unzip the results into kaggle_runs/<experiment>/ (baseline and new run)
python src/log_kaggle_run.py kaggle_runs/baseline --name baseline_yolov8s --tag selected=v1
python src/log_kaggle_run.py kaggle_runs/exp4_imgsz960 --name exp4_imgsz960

# log the comparison (or run all steps at once: sh scripts/run_comparison.sh)
python src/compare_runs_mlflow.py kaggle_runs/baseline kaggle_runs/exp4_imgsz960 \
    --baseline-name baseline_yolov8s --new-name exp4_imgsz960

# recommended: add a rerun of the baseline with another seed to measure the noise
sh scripts/run_comparison.sh kaggle_runs/baseline kaggle_runs/exp5_yolo11s exp5_yolo11s kaggle_runs/baseline_seed1
```

`compare_runs_mlflow.py` creates one run named `compare_<new>_vs_<baseline>` with:

- metrics `baseline/…`, `new/…` and `delta/…` per split (`valid`, `test`), country and class
- the decision (`decision/<split>/keep_new`) and a tag `decision` on the new run (`rejected_vs_baseline` or `keep_new`)
- with `--noise-dir`: the seed noise per class (`noise/…`), a second verdict (tag `decision_noise_aware`: `reject`, `keep_new` or `inconclusive`) and `comparison_noise_<split>.md`
- artifacts in `comparison/`: `comparison_<split>.csv`, `comparison_<split>.md`, bar charts and training curves

**Decision rules** (test split):

1. *Original rule:* a new run is kept only if overall mAP50-95 rises, transverse mAP50 rises, and no class loses more than 0.03 mAP50.
2. *Noise-aware rule:* the same model trained with another seed (`baseline_seed1`) moves overall mAP50 by about 0.004 but single classes by up to 0.03, so the original rule can reject a plain rerun of the baseline (it does: transverse -0.031). The noise-aware rule therefore
   - **rejects** if overall mAP50-95 drops by more than max(seed noise, 0.01), or if a class with at least 100 test boxes loses more mAP50 than max(0.03, its seed noise);
   - **keeps** if overall mAP50-95 rises by more than that threshold and no class regresses;
   - otherwise reports **inconclusive** (keep the baseline unless the new run has another advantage, such as speed).

To look at it in the MLflow UI: open the experiment, tick the two runs and click **Compare** (parameters, metrics, parallel-coordinates plot), then open the comparison run, **Artifacts → comparison**.

<!-- TODO: add the screenshots, then remove this comment
![MLflow runs table](docs/images/mlflow_runs_table.png)
![MLflow parallel coordinates](docs/images/mlflow_compare_parallel.png)
-->

---

## Results (test split)

| Run | Setup | mAP50 | mAP50-95 | Decision |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline** | YOLOv8s · 50 epochs · 640 px · seed 42 | 0.364 | 0.161 | reference |
| Baseline, seed 1 | same setup, `seed=1` | 0.368 | 0.161 | noise reference |
| Experiment 3 | YOLOv8m · 80 epochs + early stopping · cosine LR · transverse ×3 | 0.335 | 0.147 | rejected |
| Experiment 4 | YOLOv8s · 50 epochs · **960 px** · batch 8 | 0.340 | 0.143 | rejected |
| Experiment 5 | **YOLO11s** · 50 epochs · 640 px (only the model changes) | 0.338 | 0.152 | rejected |
| **Experiment 6** | **YOLO26s** · 50 epochs · 640 px (only the model changes) | **0.384** | **0.172** | **kept (best)** |

**mAP50 per class:** baseline: longitudinal 0.33 · transverse 0.16 · alligator 0.59 · pothole 0.37; exp6: longitudinal 0.34 · transverse 0.18 · alligator 0.64 · pothole 0.38

### Baseline vs experiment 4 (960 px)

| Class | mAP50 baseline | mAP50 exp4 | Δ | mAP50-95 baseline | mAP50-95 exp4 | Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 0.364 | 0.340 | -0.024 | 0.161 | 0.143 | -0.019 |
| longitudinal_crack | 0.333 | 0.316 | -0.017 | 0.132 | 0.119 | -0.013 |
| transverse_crack | 0.161 | 0.154 | -0.007 | 0.060 | 0.042 | -0.019 |
| alligator_crack | 0.590 | 0.577 | -0.013 | 0.271 | 0.261 | -0.010 |
| pothole | 0.374 | 0.314 | -0.060 | 0.181 | 0.148 | -0.033 |

All three parts of the decision rule fail (overall mAP50-95 down, transverse mAP50 down, pothole loses 0.060 > 0.03), so **the baseline is kept**. The validation split gives the same picture. Per country, Czech improves slightly (mAP50 +0.024) while India drops (-0.030); India holds most of the test boxes (723 of 953), so it drives the overall score. These country-level differences were not compared with the seed noise.

![Baseline vs exp4 on the test split](docs/images/compare_test_bars.png)

![Validation curves of the two runs](docs/images/compare_training_curves.png)

Both runs were still improving at epoch 50.

### Seed noise and experiment 5 (YOLO11s)

`baseline_seed1` is the baseline retrained with another seed. Its difference to the baseline is the noise that any other run has to beat (test split, absolute differences):

| Metric | Seed noise | exp4 vs baseline | exp5 vs baseline |
| :--- | :---: | :---: | :---: |
| overall mAP50 | 0.004 | -0.024 | -0.026 |
| overall mAP50-95 | 0.000 | -0.019 | -0.010 |
| pothole mAP50 | 0.013 | -0.060 | -0.046 |
| transverse mAP50 | 0.031 | -0.007 | -0.038 |
| alligator mAP50 | 0.027 | -0.013 | +0.006 |

- The **overall losses are real**: exp4 and exp5 lose 5 to 8 times more mAP50 than the seed noise, on the test and on the validation split. exp5's overall mAP50-95 gap (-0.010 on test, -0.011 on validation) is small but consistent.
- **Pothole is the one class-level loss that survives the noise** (both runs, both splits). Potholes only exist in the Indian data.
- **Transverse and alligator differences are inside the noise** (transverse has 58 test boxes, 7 of them in India), so no conclusion is drawn on them.
- Noise-aware verdicts: exp4 **reject** (overall mAP50-95 below -0.01), exp5 **reject** (pothole). exp5's overall gap is just under the 0.01 threshold, so its rejection rests on pothole.
- The noise is estimated from two baseline runs only; a third seed would make it more reliable.

![exp5 vs baseline, with seed noise](docs/images/compare_test_bars_exp5.png)

### Experiment 6 (YOLO26s): the first model that beats the baseline

Same setup as the baseline (50 epochs, 640 px, batch 16, seed 42); only the model changes. Test split unless stated:

| Metric | Baseline | exp6 | Change | Seed noise |
| :--- | :---: | :---: | :---: | :---: |
| overall mAP50 | 0.364 | 0.384 | +0.020 | 0.004 |
| overall mAP50-95 | 0.161 | 0.172 | +0.011 | 0.000 |
| overall mAP50 (validation) | 0.378 | 0.409 | +0.031 | 0.003 |
| overall mAP50-95 (validation) | 0.171 | 0.189 | +0.017 | 0.003 |
| longitudinal mAP50 | 0.333 | 0.341 | +0.008 | 0.007 |
| transverse mAP50 | 0.161 | 0.181 | +0.020 | 0.031 |
| alligator mAP50 | 0.590 | 0.637 | +0.047 | 0.027 |
| pothole mAP50 | 0.374 | 0.378 | +0.005 | 0.013 |

- **Both decision rules accept it:** the original rule (all three checks pass) and the noise-aware rule (`keep_new`: overall mAP50-95 +0.011 is above the 0.01 threshold and no class regresses).
- **The gain is consistent:** it is 5 to 10 times the seed noise on overall mAP50 and has the same sign and a similar size on the validation split. Alligator cracks gain the most (+0.047, above their noise). Transverse and pothole are not worse, unlike in exp4 and exp5.
- **Where it comes from:** India (723 of the 953 test boxes) gains +0.021 mAP50, Czech is flat (-0.004). These country-level differences were not compared with the seed noise.
- **Limits:** the overall mAP50-95 gain on the test split is only just above the threshold; exp6 was trained once (one seed) while the noise comes from two baseline runs; training took 1.74 h against 1.32 h for the baseline on the same GPU (+32%); inference speed was not measured. Retraining exp6 with `seed=1` would confirm the gain.
- Like the baseline, exp6 is still improving at epoch 50 (its best epoch is the last one), so longer training may help both.

![exp6 vs baseline, with seed noise](docs/images/compare_test_bars_exp6.png)

---

## Docker

The image (`Dockerfile`) contains the code, a CPU build of PyTorch and Ultralytics, and MLflow. `docker-compose.yml` defines two services:

| Service | What it does |
| :--- | :--- |
| `mlflow` | MLflow tracking server on http://localhost:5000, data kept in the `mlflow-data` volume |
| `compare` | logs the baseline and the new run, then logs the comparison (`scripts/run_comparison.sh`) |

```bash
docker compose build
docker compose up -d mlflow                       # MLflow UI on http://localhost:5000
docker compose --profile tools run --rm compare   # needs kaggle_runs/baseline and kaggle_runs/exp4_imgsz960
docker compose down                               # stop (add -v to also delete the MLflow data)
```

- The `compare` service reads the Kaggle results from `./kaggle_runs` (mounted read-only) and ends with the verdict, e.g. `Verdict: keep the baseline (baseline_yolov8s)`.
- If port 5000 is already used on your machine (for example by a local `mlflow ui`), change only the **host** side of the mapping to `"5001:5000"` in `docker-compose.yml`.
- To compare another run, override the command: `docker compose --profile tools run --rm compare sh scripts/run_comparison.sh kaggle_runs/baseline kaggle_runs/exp5_yolo11s exp5_yolo11s kaggle_runs/baseline_seed1`.
- The API and frontend services will be added to `docker-compose.yml` when they exist.

---

## Model registry

The weights that are served are not passed around as files. They are registered in the MLflow Model Registry as **`road-damage-detector`**, and the alias **`champion`** marks the version to serve (currently exp6, YOLO26s). `src/model_registry.py`:

```bash
# register (needs the comparison to have accepted the run: tag decision_noise_aware = keep_new)
python src/model_registry.py register --run exp6_yolo26s --folder kaggle_runs/exp6_yolo26s

# download the champion weights (prints the path of best.pt)
python src/model_registry.py fetch
```

- A run that the comparison did not accept is refused (`--force` overrides). Registering the same run twice keeps one version.
- Each version carries tags with its test scores (`test_mAP50`, `test_mAP50-95`) and the run name.
- To serve another model later, register it and the alias moves to the new version: the API code does not change.
- With a local `mlflow.db`, the weights are stored in the `mlruns/` folder next to it, so do not delete that folder. A shared server (Docker or DagsHub) does not have this problem.

---

## API

FastAPI backend: upload a road image and get the detected damages as JSON.

```bash
# local (from the project root), with a local weights file ...
MODEL_PATH=kaggle_runs/exp6_yolo26s/best.pt PYTHONPATH=src uvicorn api:app --port 8000
# ... or with the model registered in MLflow (set MLFLOW_TRACKING_URI if it is not the local mlflow.db)
PYTHONPATH=src uvicorn api:app --port 8000
```

Then open http://localhost:8000/docs for the interactive page.

| Endpoint | What it does |
| :--- | :--- |
| `GET /health` | always answers; says whether the model is loaded, which version, and the error if it could not be loaded |
| `GET /ready` | 200 when the model is loaded, 503 otherwise |
| `GET /metrics` | monitoring in the Prometheus text format: `/predict` calls by outcome, detections per class, inference-time histogram, model loaded or not |
| `POST /predict` | multipart image `file`, optional query `conf` (0 to 1, default 0.25); returns the detections (`class_name`, `confidence`, pixel `box`), counts per class, the image size, the inference time and the model version |

```bash
curl -F "file=@road.jpg" "http://localhost:8000/predict?conf=0.3"
```

- Invalid files get 400, files above 10 MB (`MAX_UPLOAD_MB`) get 413, and requests while the model is not loaded get 503. The API stays up when the model cannot be loaded and reports why on `/health`.
- Inference runs on CPU at 640 px, one image at a time.
- `/metrics` needs no extra library (`src/metrics.py`). The counters live in memory and restart from 0 with the API. Quick look: `curl http://localhost:8000/metrics`. To scrape it with Prometheus, add a job with `metrics_path: /metrics` and target `api:8000`.
- The tests use a fake detector, so they run without PyTorch (`pytest tests/test_api.py`).

**With Docker:**

```bash
docker compose build
docker compose up -d mlflow
# log the runs and register the model in the Docker MLflow
docker compose --profile tools run --rm compare sh -c "sh scripts/run_comparison.sh kaggle_runs/baseline kaggle_runs/exp6_yolo26s exp6_yolo26s kaggle_runs/baseline_seed1 && python src/model_registry.py register --run exp6_yolo26s --folder kaggle_runs/exp6_yolo26s"
docker compose up -d api          # restart it with `docker compose restart api` if the model was registered after it started
curl http://localhost:8000/health
```

---

## Monitoring (Prometheus + Grafana, data drift)

The API exposes three kinds of metrics on `/metrics` (Prometheus format); `GET /drift` gives the drift state as JSON.

| Level | Metrics |
| :--- | :--- |
| Service | model loaded, uptime, `/predict` calls by outcome (ok, invalid image, too large, model unavailable) |
| System / performance | inference-time histogram (p50, p95), CPU and RAM of the API process and of the container |
| Model | detections per class, mean detection confidence, share of images with no detection, data drift on brightness, contrast and sharpness of the incoming images |

**Data drift rule.** `src/drift_reference.py` computes the 5th and 95th percentiles of each image feature on 600 training images (`configs/drift_reference.json`). About 10% of normal images fall outside that range. Over the last 100 images (`DRIFT_WINDOW`), if more than 30% (`DRIFT_THRESHOLD`) are outside, the feature is flagged as drifting (after at least 20 images). A drop of the mean confidence or a rise of images with no detection signals concept drift / a weaker model, since no labels exist in production.

```bash
python src/drift_reference.py                         # once, needs the data (dvc pull)
MODEL_PATH=/app/models/best.pt docker compose --profile api up -d --build   # weights in ./models/best.pt
python scripts/send_images.py --n 60                  # normal traffic: no drift
python scripts/send_images.py --n 60 --darken 0.25    # "night" images: brightness drift
```

- Grafana: http://localhost:3000 (dashboard *Road damage API: monitoring*, provisioned automatically)
- Prometheus: http://localhost:9090, alert rules in `monitoring/alerts.yml` (API down, model not loaded, data drift, slow inference, low confidence)
- Without `MODEL_PATH`, the API takes the `champion` model from the MLflow registry.

---

## Orchestration (Prefect)

`src/pipeline.py` defines two Prefect flows. Their runs, task states, retries and logs are visible in the Prefect UI (http://127.0.0.1:4200).

| Flow | Tasks | When |
| :--- | :--- | :--- |
| `road-damage-pipeline` | check data → validate data → drift reference → unit tests (quality gate) → API health → training (only with `--train`, on a GPU machine) | on demand |
| `monitoring-check` | reads the API's `/drift`; if the incoming images drift, it reports that a retraining is needed, or starts it (`retrain_on_drift`) | every 10 minutes (deployment `monitoring-every-10-min`) |

```bash
pip install -r requirements-orchestration.txt
prefect server start                                   # terminal 1: Prefect UI
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
python src/pipeline.py                                 # terminal 2: one run of the pipeline
python src/pipeline.py --simulate-failure              # a task fails twice, then succeeds (retries)
python src/pipeline.py monitor                         # one drift check
python src/pipeline.py serve                           # scheduled drift check every 10 minutes (keep it running)
```

**Error handling:**

- **Retries** with a delay on the tasks that can fail for temporary reasons: API health (3 × 5 s), drift reference (2 × 5 s), data validation (1 × 5 s), reading `/drift` (3 × 5 s).
- **Critical tasks** (data check, validation, unit tests) stop the flow when they fail: nothing runs on bad data or broken code.
- **Non-critical tasks** (API health, drift reference) run with `return_state=True`: their failure is logged and the flow goes on. For example, with the API stopped, `api-health` fails after 3 retries and the flow still ends *Completed* with a warning.
- An **`on_failure` hook** writes a clear message for every failed task.
- **Timeouts** on the long tasks (validation, tests, training), so a blocked task cannot block the whole pipeline.
- **Checks before risky steps:** training is refused if the validation split is missing.

**Continuous Training:** the API measures drift on every image; Prometheus raises the `DataDrift` alert in real time; every 10 minutes `monitoring-check` reads the drift and decides whether a retraining is needed. Training runs on a GPU (Kaggle), so locally the flow reports "retraining needed". An immediate trigger from the Prometheus alert (Alertmanager → webhook) would be the next step.

---

## CI/CD

GitHub Actions workflow `.github/workflows/ci.yml`, on every push to `main` and every pull request:

| Job | What it does |
| :--- | :--- |
| `lint-and-test` | installs `requirements-ci.txt`, runs `ruff check src tests` and `pytest` |
| `docker` | builds the Docker image; on a push to `main` it also publishes it to GitHub Container Registry (`ghcr.io/<owner>/road-damage-tools`, tags `latest` and the commit SHA) |

Run the same checks locally before pushing:

```bash
pip install -r requirements-ci.txt
ruff check src tests
pytest -q
```

The tests cover the rare-class oversampling (`data_utils.py`) and both decision rules used to compare runs (`compare_logic.py`).

<!-- TODO: add a screenshot of a green run in the Actions tab, then remove this comment
![GitHub Actions run](docs/images/ci_green.png)
-->

---

## Tech stack

- **Model:** YOLO (Ultralytics), transfer learning from pre-trained weights: YOLOv8s baseline, YOLO26s selected (exp6)
- **Data versioning:** DVC
- **Experiment tracking and run comparison:** MLflow
- **Training:** Kaggle T4 GPU
- **Containers:** Docker, Docker Compose
- **CI/CD:** GitHub Actions, GitHub Container Registry, ruff, pytest
- **API:** FastAPI, Uvicorn, Pillow
- **Monitoring:** Prometheus, Grafana, data-drift checks on the incoming images
- **Orchestration:** Prefect
- **Planned:** deployment to a server, automatic retraining on a GPU worker
