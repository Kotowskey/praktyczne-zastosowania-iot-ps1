"""ONNX YOLO inference for drone / vest / person (ported from Raspberry localize).

Class names come from the model's own metadata (Ultralytics export), so older
drone / vest / no_vest models still label correctly.
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from dv_train.config import load_config

# Fallback when neither the caller nor the ONNX metadata names the classes.
CLASS_NAMES = {0: "drone", 1: "vest", 2: "person"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Detection:
    xyxy: list[int]
    score: float
    class_id: int
    class_name: str


def letterbox(rgb: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved; pad to square with value 114."""
    import cv2

    h, w = rgb.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, scale, left, top


def xywh_to_xyxy(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    scale: float,
    pad_x: int,
    pad_y: int,
) -> list[float]:
    """Undo letterbox: model-space xywh → original-image xyxy."""
    x = (cx - pad_x) / scale
    y = (cy - pad_y) / scale
    w = bw / scale
    h = bh / scale
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def clamp_box(xyxy: list[float] | list[int], w: int, h: int) -> list[int]:
    x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return [x0, y0, x1, y1]


def nms(boxes: list[list[float]], scores: list[float], iou_thr: float) -> list[int]:
    import cv2

    if not boxes:
        return []
    idxs = cv2.dnn.NMSBoxes(
        [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes],
        scores,
        score_threshold=0.0,
        nms_threshold=iou_thr,
    )
    if idxs is None or len(idxs) == 0:
        return []
    return [int(i) for i in np.array(idxs).reshape(-1)]


def decode_yolo_onnx(
    output: np.ndarray,
    *,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
    conf_thr: float,
    keep_class_ids: list[int] | None = None,
    class_names: dict[int, str] | None = None,
) -> list[Detection]:
    """Accept Ultralytics-style (1, C, N) or (1, N, C) with C = 4+nc (no obj)."""
    names = class_names or CLASS_NAMES
    keep = list(keep_class_ids or [])
    out = output
    if out.ndim == 3:
        out = out[0]
    # Shape (C, N) → (N, C)
    if out.shape[0] < out.shape[1] and out.shape[0] <= 100:
        out = out.T

    boxes: list[list[float]] = []
    scores: list[float] = []
    classes: list[int] = []
    for row in out:
        if row.shape[0] < 5:
            continue
        cx, cy, bw, bh = row[:4]
        cls_scores = row[4:]
        cls_id = int(np.argmax(cls_scores))
        conf = float(cls_scores[cls_id])
        if conf < conf_thr:
            continue
        if keep and cls_id not in keep:
            continue
        boxes.append(xywh_to_xyxy(cx, cy, bw, bh, scale, pad_x, pad_y))
        scores.append(conf)
        classes.append(cls_id)

    # Caller may still run NMS; return pre-NMS as Detection list after clamp.
    dets: list[Detection] = []
    for box, score, cls_id in zip(boxes, scores, classes, strict=True):
        dets.append(
            Detection(
                xyxy=clamp_box(box, orig_w, orig_h),
                score=score,
                class_id=cls_id,
                class_name=names.get(cls_id, str(cls_id)),
            )
        )
    return dets


def decode_and_nms(
    output: np.ndarray,
    *,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
    conf_thr: float,
    iou_thr: float,
    keep_class_ids: list[int] | None = None,
    class_names: dict[int, str] | None = None,
) -> list[Detection]:
    names = class_names or CLASS_NAMES
    keep = list(keep_class_ids or [])
    out = output
    if out.ndim == 3:
        out = out[0]
    if out.shape[0] < out.shape[1] and out.shape[0] <= 100:
        out = out.T

    boxes: list[list[float]] = []
    scores: list[float] = []
    classes: list[int] = []
    for row in out:
        if row.shape[0] < 5:
            continue
        cx, cy, bw, bh = row[:4]
        cls_scores = row[4:]
        cls_id = int(np.argmax(cls_scores))
        conf = float(cls_scores[cls_id])
        if conf < conf_thr:
            continue
        if keep and cls_id not in keep:
            continue
        boxes.append(xywh_to_xyxy(cx, cy, bw, bh, scale, pad_x, pad_y))
        scores.append(conf)
        classes.append(cls_id)

    keep_idx = nms(boxes, scores, iou_thr)
    dets: list[Detection] = []
    for i in keep_idx:
        dets.append(
            Detection(
                xyxy=clamp_box(boxes[i], orig_w, orig_h),
                score=float(scores[i]),
                class_id=int(classes[i]),
                class_name=names.get(int(classes[i]), str(classes[i])),
            )
        )
    return dets


def load_sidecar_meta(onnx_path: Path) -> dict[str, Any]:
    meta_path = onnx_path.with_suffix(".json")
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


class YoloOnnxDetector:
    """Cached ONNX Runtime YOLO session (CPU)."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        keep_class_ids: list[int] | None = None,
        class_names: dict[int, str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        meta = load_sidecar_meta(self.onnx_path)
        self.input_size = int(meta.get("input_size", input_size))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.keep_class_ids = list(keep_class_ids or [])
        self.detector_model_id = meta.get("detector_model_id")
        self.detector_model_version = meta.get("detector_model_version")

        self._session = ort.InferenceSession(
            str(self.onnx_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self.class_names = (
            class_names
            or onnx_class_names(self._session.get_modelmeta().custom_metadata_map)
            or CLASS_NAMES
        )

    def predict(self, rgb: np.ndarray) -> list[Detection]:
        h, w = rgb.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox(rgb, self.input_size)
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        outs = self._session.run(None, {self._input_name: blob})
        return decode_and_nms(
            outs[0],
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            orig_w=w,
            orig_h=h,
            conf_thr=self.conf_threshold,
            iou_thr=self.iou_threshold,
            keep_class_ids=self.keep_class_ids,
            class_names=self.class_names,
        )


def onnx_class_names(metadata: dict[str, str]) -> dict[int, str] | None:
    """Parse the `names` entry Ultralytics writes into exported ONNX metadata."""
    raw = metadata.get("names")
    if not raw:
        return None
    try:
        names = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(names, dict):
        return None
    return {int(k): str(v) for k, v in names.items()}


def load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img)


def draw_detections(rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
    import cv2

    # OpenCV draws in BGR.
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    colors = {
        "drone": (0, 165, 255),
        "vest": (0, 200, 0),
        "person": (220, 120, 0),
        "worker": (0, 200, 0),  # person wearing a vest (dv_train.roles)
        "intruder": (0, 0, 255),  # person without one
        "no_vest": (0, 0, 220),  # older drone / vest / no_vest models
    }
    for det in detections:
        x0, y0, x1, y1 = det.xyxy
        color = colors.get(det.class_name, (255, 255, 255))
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        label = f"{det.class_name} {det.score:.2f}"
        cv2.putText(
            canvas,
            label,
            (x0, max(0, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def collect_images(paths: list[Path]) -> list[Path]:
    images: list[Path] = []
    for p in paths:
        if p.is_dir():
            images.extend(
                sorted(
                    q
                    for q in p.rglob("*")
                    if q.is_file() and q.suffix.lower() in IMAGE_SUFFIXES
                )
            )
        elif p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            images.append(p)
        else:
            raise SystemExit(f"not an image or directory: {p}")
    if not images:
        raise SystemExit("no images found")
    return images


def _parse_class_names(raw: dict[Any, Any] | None) -> dict[int, str] | None:
    """Config override for class names; None lets the model's metadata decide."""
    if not raw:
        return None
    return {int(k): str(v) for k, v in raw.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run ONNX YOLO inference for drone / vest / person"
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Image file(s) and/or directories",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=None,
        help="Path to detector ONNX (overrides config)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/infer_onnx.yaml"),
        help="Inference config YAML",
    )
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/infer"),
        help="Output directory for JSON / annotated images",
    )
    parser.add_argument(
        "--no-draw",
        action="store_true",
        help="Skip writing annotated preview images",
    )
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config.is_file():
        cfg = load_config(args.config)

    onnx_path = args.onnx or (
        Path(cfg["onnx_path"]) if cfg.get("onnx_path") else None
    )
    if onnx_path is None:
        raise SystemExit("provide --onnx or set onnx_path in config")

    conf = float(
        args.conf if args.conf is not None else cfg.get("conf_threshold", 0.35)
    )
    iou = float(
        args.iou if args.iou is not None else cfg.get("iou_threshold", 0.45)
    )
    imgsz = int(args.imgsz if args.imgsz is not None else cfg.get("input_size", 640))
    class_names = _parse_class_names(cfg.get("names") or cfg.get("class_names"))
    keep_class_ids = list(cfg.get("keep_class_ids") or [])

    try:
        detector = YoloOnnxDetector(
            onnx_path,
            input_size=imgsz,
            conf_threshold=conf,
            iou_threshold=iou,
            keep_class_ids=keep_class_ids,
            class_names=class_names,
        )
    except ImportError as e:
        raise SystemExit(
            "onnxruntime not installed. pip install -e '.[onnx]' then retry."
        ) from e

    images = collect_images(args.paths)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    for image_path in images:
        rgb = load_rgb(image_path)
        dets = detector.predict(rgb)
        payload = {
            "image": str(image_path),
            "onnx": str(detector.onnx_path),
            "detector_model_id": detector.detector_model_id,
            "detector_model_version": detector.detector_model_version,
            "input_size": detector.input_size,
            "conf_threshold": detector.conf_threshold,
            "iou_threshold": detector.iou_threshold,
            "detections": [asdict(d) for d in dets],
        }
        json_path = out_dir / f"{image_path.stem}_pred.json"
        json_path.write_text(json.dumps(payload, indent=2) + "\n")

        print(f"{image_path}: {len(dets)} detection(s)")
        for d in dets:
            print(f"  {d.class_name} {d.score:.3f} {d.xyxy}")

        if not args.no_draw:
            import cv2

            drawn = draw_detections(rgb, dets)
            draw_path = out_dir / f"{image_path.stem}_pred.jpg"
            cv2.imwrite(str(draw_path), drawn)


if __name__ == "__main__":
    main()
