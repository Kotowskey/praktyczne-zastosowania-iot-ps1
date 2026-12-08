# ModelTraining

YOLO fine-tune harness for **drone** and **vest / no-vest** detection.

Classes:

| id | name |
|----|------|
| 0 | `drone` |
| 1 | `vest` |
| 2 | `no_vest` |

## Setup

```bash
cd ModelTraining
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e '.[yolo,dev]'
```

## Data

Raw annotations live in `dv_dataset/`:

```text
dv_dataset/
  annotations.csv      # absolute xywh boxes + class + video id
  DRONE/*.jpg
  VEST/*.jpg
  NO VEST/*.jpg
```

Convert to Ultralytics layout (video-stratified train/val, symlinked images):

```bash
python -m dv_train.build_dv_yolo
# → data/yolo/drone_vest/{images,labels}/{train,val}/ + drone_vest.yaml
```

## Train

```bash
python -m dv_train.yolo_finetune --config configs/yolo_drone_vest.yaml --dry-run
python -m dv_train.yolo_finetune --config configs/yolo_drone_vest.yaml
```

Checkpoints land under `artifacts/yolo/drone_vest_ft/`. ONNX export runs after training when `export_onnx: true` in the config.

## Versioning

Each exported weight gets a `.json` sidecar with `detector_model_id`, `detector_model_version`, git commit, and input size. Bump `detector_model_version` in [`configs/yolo_drone_vest.yaml`](configs/yolo_drone_vest.yaml) when you ship a new detector.
