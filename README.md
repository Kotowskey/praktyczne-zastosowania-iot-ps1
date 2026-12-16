# ModelTraining

YOLO fine-tune harness for **drone**, **person** and **hi-vis vest** detection.

Classes:

| id | name | box |
|----|------|-----|
| 0 | `drone` | the drone |
| 1 | `vest` | just the hi-vis vest (sits inside a `person` box) |
| 2 | `person` | the whole visible person, vest or not |

Whether a person wears a vest is decided after detection
([`dv_train/roles.py`](src/dv_train/roles.py)): a `person` with a `vest` box
mostly (60%+ of the vest's area) inside their box is a **worker**, otherwise an
**intruder**. Each vest counts for one person only (the best-fitting, front
one), and a vest with no person around it is ignored. The camera view shows
`worker` / `intruder` / `drone`; `hatch run camera-mac --raw` shows the model's
own `person` / `vest` boxes instead.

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
| `hatch run vest-boxes` | `python -m dv_train.vest_boxes` |
| `hatch run build-data` | `python -m dv_train.build_dv_yolo` |
| `hatch run train` | `python -m dv_train.yolo_finetune --config configs/yolo_drone_vest.yaml` |
| `hatch run infer` | `python -m dv_train.infer_onnx` |
| `hatch run camera` | `python src/camera.py` (camera index 0; `--device`, `--width`, `--height` pass through) |
| `hatch run camera-mac` | `python src/camera.py --macbook --width 1280 --height 720` (built-in FaceTime camera on Asahi Linux) |
| `hatch run alerts` | `python src/alert_viewer.py` (window showing the MQTT drone / intruder alerts) |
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
  vest_boxes.csv       # vest-only boxes, made by `hatch run vest-boxes`
  DRONE/*.jpg
  VEST/*.jpg
  NO VEST/*.jpg
```

In `annotations.csv`, `VEST` and `NO VEST` boxes are full-body boxes around a
person; both become `person`. The vest box comes from `vest_boxes.csv`, which
`hatch run vest-boxes` makes by finding the fluorescent-yellow area inside each
`VEST` box. Review it before building:

1. Open the sheets in `artifacts/vest_review/`. Boxes that fail a plausibility
   check come first, with a red border.
2. In `dv_dataset/vest_boxes.csv`, fix a wrong box's `x,y,w,h` and set its
   `source` to `manual`. A flagged box that is actually right: set `source` to
   `manual`. A frame you don't want: delete its row.
3. Re-running `hatch run vest-boxes` keeps `manual` rows as they are.

Flagged `auto` rows are not used, and a `VEST` frame without a usable vest box
is left out of the dataset, so an unlabelled vest is never taught as
background.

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

If training dies with `DataLoader worker ... exited unexpectedly` (often
`[WinError 1455] The paging file is too small` on Windows), the loader
processes ran out of memory: lower `workers` (default in the config: 2), then
`batch`, or enlarge the Windows page file.

## Infer (ONNX)

CPU ONNX Runtime path (no Hailo). Uses the same letterbox / Ultralytics decode / NMS stack as the Raspberry edge YOLO localizer, but returns **all** detections.

```bash
# After training (or point --onnx at any exported detector)
hatch run infer --onnx artifacts/yolo/drone_vest_ft/weights/best.onnx dv_dataset/DRONE/
# or via config defaults:
hatch run infer --config configs/infer_onnx.yaml path/to/frame.jpg
```

Writes `{stem}_pred.json` and annotated `{stem}_pred.jpg` under `artifacts/infer/` (override with `--out`). Useful flags: `--conf`, `--iou`, `--imgsz`, `--no-draw`.

## MQTT alerts

`hatch run camera-mac --mqtt` (or `camera --mqtt`) publishes drones and intruders
to the broker in `configs/mqtt.yaml` (HiveMQ Cloud, TLS on port 8883, topic
`dronytransition/alerts`). The password is not in the repo: put
`MQTT_PASSWORD=...` in a `.env` file in the repo root (gitignored) or set the
`MQTT_PASSWORD` environment variable.

While a drone or intruder is in view, a JSON message is sent at most once per
`min_interval` seconds; when the view clears, one message with zero counts
marks the end of the alert:

```json
{"time": "2026-12-16T12:00:00.123+00:00", "drones": 1, "intruders": 1,
 "detections": [{"class": "drone", "score": 0.91, "box": [300, 40, 340, 70]},
                {"class": "intruder", "score": 0.88, "box": [10, 20, 110, 220]}],
 "frame": {"width": 1280, "height": 720},
 "image": "<base64 JPEG>"}
```

Boxes are pixel `x0, y0, x1, y1` in the camera frame. Workers are not listed in
`detections`. `image` is the camera frame (scaled to `image_width`, 640 px by
default, ~50 KB) with all boxes drawn on; `send_image: false` leaves it out.

`hatch run alerts` opens a small viewer window that subscribes to the topic as
the read-only `sub_username` (password `MQTT_SUB_PASSWORD`, environment or
`.env`). It shows a red ALERT / green CLEAR banner, the latest frame with its boxes
and a log of recent messages.

## Versioning

Each exported weight gets a `.json` sidecar with `detector_model_id`, `detector_model_version`, git commit, and input size. Bump `detector_model_version` in [`configs/yolo_drone_vest.yaml`](configs/yolo_drone_vest.yaml) when you ship a new detector.
