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
pip install -e '.[yolo,onnx,dev]'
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

On iGPU / ROCm setups where AMP or `torchvision::nms` CUDA fails, keep these in [`configs/yolo_drone_vest.yaml`](configs/yolo_drone_vest.yaml):

```yaml
amp: false
nms_cpu: true
```

## Infer (ONNX)

CPU ONNX Runtime path (no Hailo). Uses the same letterbox / Ultralytics decode / NMS stack as the Raspberry edge YOLO localizer, but returns **all** detections.

```bash
# After training (or point --onnx at any exported detector)
yolo-infer --onnx artifacts/yolo/drone_vest_ft/weights/best.onnx dv_dataset/DRONE/
# or via config defaults:
yolo-infer --config configs/infer_onnx.yaml path/to/frame.jpg
```

Writes `{stem}_pred.json` and annotated `{stem}_pred.jpg` under `artifacts/infer/` (override with `--out`). Useful flags: `--conf`, `--iou`, `--imgsz`, `--no-draw`.

## Versioning

Each exported weight gets a `.json` sidecar with `detector_model_id`, `detector_model_version`, git commit, and input size. Bump `detector_model_version` in [`configs/yolo_drone_vest.yaml`](configs/yolo_drone_vest.yaml) when you ship a new detector.
