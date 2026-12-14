# ModelTraining

YOLO fine-tune harness for **drone** and **vest / no-vest** detection.

Classes:

| id | name |
|----|------|
| 0 | `drone` |
| 1 | `vest` |
| 2 | `no_vest` |

## Setup

With [Hatch](https://hatch.pypa.io) (recommended). The `default` environment is
created on first `hatch run`: Python 3.12 with the `yolo`, `onnx` and `dev`
extras, installed with uv. On Windows, torch/torchvision come from the PyTorch
CUDA index (`[tool.uv.sources]` in `pyproject.toml`), because PyPI's Windows
wheels are CPU-only.

```bash
pip install hatch
hatch run gpu      # creates the env, prints torch version + CUDA device
hatch run test
```

| Script | Runs |
|--------|------|
| `hatch run build-data` | `python -m dv_train.build_dv_yolo` |
| `hatch run train` | `python -m dv_train.yolo_finetune --config configs/yolo_drone_vest.yaml` |
| `hatch run infer` | `python -m dv_train.infer_onnx` |
| `hatch run camera` | `python src/camera.py` (camera index 0; `--device`, `--width`, `--height` pass through) |
| `hatch run camera-mac` | `python src/camera.py --macbook --width 1280 --height 720` (built-in FaceTime camera on Asahi Linux) |
| `hatch run test` | `pytest` |

Extra arguments pass through, e.g. `hatch run train --dry-run`.

Without Hatch (e.g. to reuse a system ROCm torch):

```bash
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
hatch run build-data
# → data/yolo/drone_vest/{images,labels}/{train,val}/ + drone_vest.yaml
```

Videos are split whole, so no clip has frames in both train and val. Each video
is stratified by the class folder its frames live in (a DRONE clip that also
shows a person still counts once, as DRONE), and `x` / `x.mp4` in the `video`
column are treated as the same clip. Symlinks on Windows need Developer Mode;
otherwise pass `--copy-images`.

## Train

```bash
hatch run train --dry-run
hatch run train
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
hatch run infer --onnx artifacts/yolo/drone_vest_ft/weights/best.onnx dv_dataset/DRONE/
# or via config defaults:
hatch run infer --config configs/infer_onnx.yaml path/to/frame.jpg
```

Writes `{stem}_pred.json` and annotated `{stem}_pred.jpg` under `artifacts/infer/` (override with `--out`). Useful flags: `--conf`, `--iou`, `--imgsz`, `--no-draw`.

## Versioning

Each exported weight gets a `.json` sidecar with `detector_model_id`, `detector_model_version`, git commit, and input size. Bump `detector_model_version` in [`configs/yolo_drone_vest.yaml`](configs/yolo_drone_vest.yaml) when you ship a new detector.
