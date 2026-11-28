# Road Damage Detector

[![CI/CD](https://github.com/Sarra-dev/road_damage_detection_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Sarra-dev/road_damage_detection_project/actions/workflows/ci.yml)

An automatic road damage detector based on deep learning, delivered through a reproducible MLOps workflow.
A YOLOv8 object detection model locates and classifies **cracks and potholes** in road images.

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
- ✅ **Tracking:** MLflow logs params, training curves, per-class metrics and weights
- ✅ **Evaluation:** results per split, country and class, plus run comparison logged in MLflow (baseline vs experiments)
- ✅ **Docker:** tooling image + `docker-compose.yml` (MLflow server and run comparison)
- ✅ **CI/CD:** GitHub Actions (lint, unit tests, Docker build, image published to GHCR on `main`)
- ⏳ **Next:** FastAPI backend, React frontend, API container in `docker-compose.yml`, data-drift monitoring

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
│   ├── compare_logic.py      # comparison + decision rule (pure pandas, unit-tested)
│   └── compare_runs_mlflow.py# log a baseline-vs-new comparison run to MLflow
├── tests/                    # pytest: data helpers and decision rule
├── Dockerfile                # tooling image (CPU)
├── docker-compose.yml        # MLflow server + comparison job
├── dvc.yaml / dvc.lock       # DVC pipeline (validate → train → evaluate)
├── params.yaml               # quick-test config (CPU)
├── params.kaggle.yaml        # full baseline config (GPU)
├── params.exp1.yaml          # experiment: rare-class oversampling
├── params.exp2.yaml          # experiment: YOLOv8m
├── params.exp3.yaml          # experiment: longer training, cosine LR
├── metrics.json              # metrics of the last training run
├── requirements.txt          # full dependencies (training, evaluation)
└── requirements-ci.txt       # light dependencies (lint, tests, comparison)
```

Experiment 4 (960 px) is defined as a preset in the Kaggle notebook (`EXPERIMENT = "exp4_imgsz960"`); its parameters are saved in its results zip as `params.run.yaml`.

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

# log the comparison (or run both steps at once: sh scripts/run_comparison.sh)
python src/compare_runs_mlflow.py kaggle_runs/baseline kaggle_runs/exp4_imgsz960 \
    --baseline-name baseline_yolov8s --new-name exp4_imgsz960
```

`compare_runs_mlflow.py` creates one run named `compare_<new>_vs_<baseline>` with:

- metrics `baseline/…`, `new/…` and `delta/…` per split (`valid`, `test`), country and class
- the decision (`decision/<split>/keep_new`) and a tag `decision` on the new run (`rejected_vs_baseline` or `keep_new`)
- artifacts in `comparison/`: `comparison_<split>.csv`, `comparison_<split>.md`, bar charts and training curves

**Decision rule** (fixed in advance): a new run is kept only if overall mAP50-95 rises, transverse mAP50 rises, and no class loses more than 0.03 mAP50, all on the test split.

To look at it in the MLflow UI: open the experiment, tick the two runs and click **Compare** (parameters, metrics, parallel-coordinates plot), then open the comparison run, **Artifacts → comparison**.

<!-- TODO: add the screenshots, then remove this comment
![MLflow runs table](docs/images/mlflow_runs_table.png)
![MLflow parallel coordinates](docs/images/mlflow_compare_parallel.png)
-->

---

## Results (test split)

| Run | Setup | mAP50 | mAP50-95 | Decision |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline** (kept) | YOLOv8s · 50 epochs · 640 px | **0.364** | **0.161** | kept |
| Experiment 3 | YOLOv8m · 80 epochs + early stopping · cosine LR · transverse ×3 | 0.335 | 0.147 | rejected |
| Experiment 4 | YOLOv8s · 50 epochs · **960 px** · batch 8 | 0.340 | 0.143 | rejected |

**mAP50 per class (baseline):** longitudinal 0.33 · transverse 0.16 · alligator 0.59 · pothole 0.37

### Baseline vs experiment 4 (960 px)

| Class | mAP50 baseline | mAP50 exp4 | Δ | mAP50-95 baseline | mAP50-95 exp4 | Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 0.364 | 0.340 | -0.024 | 0.161 | 0.143 | -0.019 |
| longitudinal_crack | 0.333 | 0.316 | -0.017 | 0.132 | 0.119 | -0.013 |
| transverse_crack | 0.161 | 0.154 | -0.007 | 0.060 | 0.042 | -0.019 |
| alligator_crack | 0.590 | 0.577 | -0.013 | 0.271 | 0.261 | -0.010 |
| pothole | 0.374 | 0.314 | -0.060 | 0.181 | 0.148 | -0.033 |

All three parts of the decision rule fail (overall mAP50-95 down, transverse mAP50 down, pothole loses 0.060 > 0.03), so **the baseline is kept**. The validation split gives the same picture. Per country, Czech improves slightly (mAP50 +0.024) while India drops (-0.030); India holds most of the test boxes (723 of 953), so it drives the overall score.

![Baseline vs exp4 on the test split](docs/images/compare_test_bars.png)

![Validation curves of the two runs](docs/images/compare_training_curves.png)

Both runs were still improving at epoch 50, and the higher resolution did not help the thin-crack classes (transverse cracks lost mAP50-95), so the next levers are not image size alone.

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
- The API and frontend services will be added to `docker-compose.yml` when they exist.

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

The tests cover the rare-class oversampling (`data_utils.py`) and the decision rule used to compare runs (`compare_logic.py`).

<!-- TODO: add a screenshot of a green run in the Actions tab, then remove this comment
![GitHub Actions run](docs/images/ci_green.png)
-->

---

## Tech stack

- **Model:** YOLOv8 (Ultralytics), transfer learning from pre-trained weights
- **Data versioning:** DVC
- **Experiment tracking and run comparison:** MLflow
- **Training:** Kaggle T4 GPU
- **Containers:** Docker, Docker Compose
- **CI/CD:** GitHub Actions, GitHub Container Registry, ruff, pytest
- **Planned:** FastAPI, React, data-drift monitoring
