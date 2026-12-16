"""Unit tests for dv_dataset → YOLO conversion helpers."""

from __future__ import annotations

import pytest

from dv_train.build_dv_yolo import (
    CLASS_TO_ID,
    ID_TO_NAME,
    VEST_ID,
    add_vest_boxes,
    normalize_video_id,
    split_videos_by_class,
    xywh_abs_to_yolo,
)


def test_class_mapping():
    # Both kinds of person box become `person`; vests come from vest_boxes.csv.
    assert CLASS_TO_ID == {"DRONE": 0, "VEST": 2, "NO VEST": 2}
    assert ID_TO_NAME == {0: "drone", 1: "vest", 2: "person"}
    assert ID_TO_NAME[VEST_ID] == "vest"


def _row(file, cls, x=0.0, y=0.0, w=10.0, h=20.0):
    return {
        "file": file, "cls": cls, "class_id": CLASS_TO_ID[cls], "video": "v",
        "img_w": 100.0, "img_h": 100.0, "x": x, "y": y, "w": w, "h": h,
    }


def test_add_vest_boxes_adds_vest_and_drops_unboxed_frames():
    rows = [
        _row("VEST/a.jpg", "VEST"),
        _row("VEST/b.jpg", "VEST"),  # no vest box -> whole frame dropped
        _row("NO VEST/c.jpg", "NO VEST"),
        _row("DRONE/d.jpg", "DRONE"),
    ]
    out, dropped = add_vest_boxes(rows, {"VEST/a.jpg": (2.0, 4.0, 6.0, 8.0)})
    assert dropped == ["VEST/b.jpg"]
    assert {r["file"] for r in out} == {"VEST/a.jpg", "NO VEST/c.jpg", "DRONE/d.jpg"}
    a = sorted((r["class_id"], r["x"], r["y"], r["w"], r["h"]) for r in out if r["file"] == "VEST/a.jpg")
    assert a == [(VEST_ID, 2.0, 4.0, 6.0, 8.0), (CLASS_TO_ID["VEST"], 0.0, 0.0, 10.0, 20.0)]


def test_add_vest_boxes_rejects_two_vested_people_in_one_frame():
    rows = [_row("VEST/a.jpg", "VEST"), _row("VEST/a.jpg", "VEST", x=50)]
    with pytest.raises(ValueError):
        add_vest_boxes(rows, {"VEST/a.jpg": (2.0, 4.0, 6.0, 8.0)})


def test_xywh_abs_to_yolo_center():
    cx, cy, w, h = xywh_abs_to_yolo(0, 0, 1920, 1080, 1920, 1080)
    assert abs(cx - 0.5) < 1e-6
    assert abs(cy - 0.5) < 1e-6
    assert abs(w - 1.0) < 1e-6
    assert abs(h - 1.0) < 1e-6


def test_xywh_abs_to_yolo_partial():
    cx, cy, w, h = xywh_abs_to_yolo(480, 270, 960, 540, 1920, 1080)
    assert abs(cx - 0.5) < 1e-6
    assert abs(cy - 0.5) < 1e-6
    assert abs(w - 0.5) < 1e-6
    assert abs(h - 0.5) < 1e-6


def test_split_videos_no_leakage_and_stratified():
    rows = []
    for cls, prefix in (("DRONE", "d"), ("VEST", "v"), ("NO VEST", "n")):
        for i in range(5):
            rows.append(
                {
                    "file": f"{cls}/{prefix}{i}.jpg",
                    "cls": cls,
                    "video": f"{prefix}{i}.mp4",
                    "class_id": CLASS_TO_ID[cls],
                }
            )
    assignment = split_videos_by_class(rows, val_ratio=0.2, seed=0)
    assert set(assignment.values()) <= {"train", "val"}
    assert len(assignment) == 15
    assert "val" in assignment.values()
    assert "train" in assignment.values()
    for cls, prefix in (("DRONE", "d"), ("VEST", "v"), ("NO VEST", "n")):
        vids = [f"{prefix}{i}.mp4" for i in range(5)]
        splits = [assignment[v] for v in vids]
        assert splits.count("val") == 1
        assert splits.count("train") == 4


def test_split_single_video_stays_train():
    rows = [
        {"file": "DRONE/a.jpg", "cls": "DRONE", "video": "only.mp4", "class_id": 0}
    ]
    assignment = split_videos_by_class(rows, val_ratio=0.2, seed=0)
    assert assignment == {"only.mp4": "train"}


def test_normalize_video_id():
    assert normalize_video_id("20261112_114340.mp4") == "20261112_114340"
    assert normalize_video_id("20261112_114340") == "20261112_114340"
    assert normalize_video_id("PXL_1.TS.mp4") == "PXL_1.TS"
    assert normalize_video_id("clip.MOV") == "clip"


def test_split_shared_video_counts_once_under_its_folder():
    # Every DRONE clip also shows a person (NO VEST boxes in DRONE/ frames).
    rows = []
    for i in range(5):
        for cls in ("DRONE", "NO VEST"):
            rows.append({"file": f"DRONE/d{i}.jpg", "cls": cls, "video": f"d{i}"})
        rows.append({"file": f"NO VEST/n{i}.jpg", "cls": "NO VEST", "video": f"n{i}"})
    for seed in range(20):
        assignment = split_videos_by_class(rows, val_ratio=0.2, seed=seed)
        for prefix in ("d", "n"):
            splits = [assignment[f"{prefix}{i}"] for i in range(5)]
            assert splits.count("val") == 1, (seed, prefix, splits)
