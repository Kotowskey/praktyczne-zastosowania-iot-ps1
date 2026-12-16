"""Unit tests for ONNX YOLO preprocess / decode helpers (no real model)."""

from __future__ import annotations

import numpy as np

from dv_train.infer_onnx import (
    CLASS_NAMES,
    decode_and_nms,
    decode_yolo_onnx,
    letterbox,
    onnx_class_names,
    xywh_to_xyxy,
)


def test_class_names():
    assert CLASS_NAMES == {0: "drone", 1: "vest", 2: "person"}


def test_onnx_class_names_from_metadata():
    meta = {"names": "{0: 'drone', 1: 'vest', 2: 'no_vest'}", "task": "detect"}
    assert onnx_class_names(meta) == {0: "drone", 1: "vest", 2: "no_vest"}
    assert onnx_class_names({}) is None
    assert onnx_class_names({"names": "not a dict ["}) is None


def test_letterbox_scale_and_pad():
    # 1920x1080 → scale = 640/1920, nw=640, nh=360, pad_y=(640-360)/2=140, pad_x=0
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas, scale, pad_x, pad_y = letterbox(rgb, 640)
    assert canvas.shape == (640, 640, 3)
    assert abs(scale - (640 / 1920)) < 1e-6
    assert pad_x == 0
    assert pad_y == 140
    # Padded regions stay 114
    assert int(canvas[0, 0, 0]) == 114
    assert int(canvas[320, 320, 0]) == 0


def test_xywh_to_xyxy_undo_letterbox():
    # Model-space center of content region for 1920x1080 letterboxed to 640:
    # content starts at pad_y=140; full width used. Center of original → (320, 320) in model.
    scale = 640 / 1920
    pad_x, pad_y = 0, 140
    cx, cy, bw, bh = 320.0, 320.0, 640.0, 360.0
    x0, y0, x1, y1 = xywh_to_xyxy(cx, cy, bw, bh, scale, pad_x, pad_y)
    assert abs(x0 - 0.0) < 1e-3
    assert abs(y0 - 0.0) < 1e-3
    assert abs(x1 - 1920.0) < 1e-3
    assert abs(y1 - 1080.0) < 1e-3


def _ultralytics_out(rows: list[list[float]], n_pad: int = 16) -> np.ndarray:
    """Build Ultralytics-style (1, C, N) with C=7 and N > C."""
    c = 7
    n = max(n_pad, len(rows))
    out = np.zeros((1, c, n), dtype=np.float32)
    for i, row in enumerate(rows):
        out[0, :, i] = row
    return out


def test_decode_filters_by_conf_and_class():
    # Candidate 0: drone conf 0.9; 1: vest 0.2 (drop); 2: person 0.8
    out = _ultralytics_out(
        [
            [100, 100, 40, 40, 0.9, 0.1, 0.05],
            [200, 200, 40, 40, 0.05, 0.2, 0.05],
            [300, 300, 40, 40, 0.05, 0.1, 0.8],
        ]
    )
    dets = decode_yolo_onnx(
        out,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        orig_w=640,
        orig_h=640,
        conf_thr=0.35,
    )
    assert len(dets) == 2
    assert {d.class_name for d in dets} == {"drone", "person"}
    drone = next(d for d in dets if d.class_name == "drone")
    assert abs(drone.score - 0.9) < 1e-5
    assert drone.xyxy == [80, 80, 120, 120]


def test_decode_keep_class_ids():
    out = _ultralytics_out(
        [
            [100, 100, 40, 40, 0.9, 0.1, 0.05],  # drone
            [300, 300, 40, 40, 0.05, 0.1, 0.8],  # person
        ]
    )
    dets = decode_yolo_onnx(
        out,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        orig_w=640,
        orig_h=640,
        conf_thr=0.35,
        keep_class_ids=[0],
    )
    assert len(dets) == 1
    assert dets[0].class_id == 0


def test_decode_and_nms_suppresses_overlap():
    # Two overlapping high-conf drone boxes; NMS should keep one
    out = _ultralytics_out(
        [
            [100, 100, 50, 50, 0.95, 0.05, 0.01],
            [105, 105, 50, 50, 0.90, 0.05, 0.01],
        ]
    )
    dets = decode_and_nms(
        out,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        orig_w=640,
        orig_h=640,
        conf_thr=0.35,
        iou_thr=0.45,
    )
    assert len(dets) == 1
    assert dets[0].class_name == "drone"
    assert abs(dets[0].score - 0.95) < 1e-5
