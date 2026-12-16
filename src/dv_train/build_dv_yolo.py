"""Convert dv_dataset CSV annotations into Ultralytics YOLO layout.

Classes: drone, vest, person. annotations.csv labels people with full-body
VEST / NO VEST boxes; both become `person`. The vest itself (a box around just
the hi-vis vest, inside the person box) comes from vest_boxes.csv, made by
`python -m dv_train.vest_boxes`. A VEST frame without a usable vest box is
dropped, so an unlabelled vest is never taught as background.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from dv_train.vest_boxes import usable_vest_boxes

# annotations.csv class -> YOLO class id. VEST and NO VEST boxes are both
# full-body boxes around a person; the vest box is added from vest_boxes.csv.
CLASS_TO_ID = {
    "DRONE": 0,
    "VEST": 2,
    "NO VEST": 2,
}
VEST_ID = 1
ID_TO_NAME = {
    0: "drone",
    1: "vest",
    2: "person",
}


def xywh_abs_to_yolo(
    x: float, y: float, w: float, h: float, img_w: float, img_h: float
) -> tuple[float, float, float, float]:
    """Convert absolute top-left xywh to normalized YOLO cxcywh."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"invalid image size: {img_w}x{img_h}")
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    return (
        _clamp01(cx),
        _clamp01(cy),
        _clamp01(nw),
        _clamp01(nh),
    )


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


_VIDEO_EXT = re.compile(r"\.(mp4|mov|avi|mkv)$", re.IGNORECASE)


def normalize_video_id(video: str) -> str:
    """Strip the container extension: the CSV names one clip both `x` and `x.mp4`."""
    return _VIDEO_EXT.sub("", video)


def load_annotations(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = row["cls"]
            if cls not in CLASS_TO_ID:
                raise ValueError(f"unknown class {cls!r} in {row['file']}")
            rows.append(
                {
                    "file": row["file"],
                    "cls": cls,
                    "class_id": CLASS_TO_ID[cls],
                    "video": normalize_video_id(row["video"]),
                    "img_w": float(row["img_w"]),
                    "img_h": float(row["img_h"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "w": float(row["w"]),
                    "h": float(row["h"]),
                }
            )
    return rows


def add_vest_boxes(
    rows: list[dict], vest_boxes: dict[str, tuple[float, float, float, float]]
) -> tuple[list[dict], list[str]]:
    """Add a vest box to every frame with a VEST person.

    Returns (rows with vest boxes added, files dropped for lacking a usable
    vest box). Assumes at most one vested person per frame, as in dv_dataset.
    """
    vest_frames: dict[str, int] = defaultdict(int)
    for row in rows:
        if row["cls"] == "VEST":
            vest_frames[row["file"]] += 1
    crowded = sorted(f for f, n in vest_frames.items() if n > 1)
    if crowded:
        raise ValueError(
            f"vest_boxes.csv holds one vest per frame, but these frames have "
            f"several VEST boxes: {crowded[:5]}"
        )
    dropped = sorted(f for f in vest_frames if f not in vest_boxes)
    dropped_set = set(dropped)

    out = [row for row in rows if row["file"] not in dropped_set]
    for row in rows:
        if row["cls"] == "VEST" and row["file"] not in dropped_set:
            x, y, w, h = vest_boxes[row["file"]]
            out.append({**row, "class_id": VEST_ID, "x": x, "y": y, "w": w, "h": h})
    return out, dropped


def split_videos_by_class(
    rows: list[dict], *, val_ratio: float = 0.2, seed: int = 42
) -> dict[str, str]:
    """Assign each video to train/val. Stratify within class; no frame leakage.

    A video is stratified by the class folder its frames live in, not by box
    class: a DRONE clip that also shows a person carries NO VEST boxes, and
    counting it under both classes let one class's draw overwrite the other's.
    """
    folders_by_video: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        folders_by_video[row["video"]][row["file"].split("/", 1)[0]] += 1

    videos_by_class: dict[str, set[str]] = defaultdict(set)
    for video, folders in folders_by_video.items():
        top = max(sorted(folders), key=folders.__getitem__)
        videos_by_class[top].add(video)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for cls, videos in sorted(videos_by_class.items()):
        vids = sorted(videos)
        rng.shuffle(vids)
        if len(vids) == 1:
            # Need at least one train video; single-video class stays in train.
            assignment[vids[0]] = "train"
            continue
        n_val = max(1, round(len(vids) * val_ratio))
        n_val = min(n_val, len(vids) - 1)
        for v in vids[:n_val]:
            assignment[v] = "val"
        for v in vids[n_val:]:
            assignment[v] = "train"
    return assignment


def _safe_stem(rel_file: str) -> str:
    """Unique label/image stem from class/folder path (spaces → underscores)."""
    return rel_file.replace("/", "__").replace(" ", "_").rsplit(".", 1)[0]


def write_yolo_layout(
    rows: list[dict],
    *,
    src_root: Path,
    out_root: Path,
    assignment: dict[str, str],
    link_images: bool = True,
) -> dict[str, int]:
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True)
        (out_root / "labels" / split).mkdir(parents=True)

    counts = {"train": 0, "val": 0}
    # One label file per image; group boxes if any image had multiple.
    by_image: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        split = assignment[row["video"]]
        by_image[(split, row["file"])].append(row)

    for (split, rel_file), boxes in by_image.items():
        src = src_root / rel_file
        if not src.is_file():
            raise FileNotFoundError(f"missing image: {src}")
        stem = _safe_stem(rel_file)
        dst_img = out_root / "images" / split / f"{stem}.jpg"
        if link_images:
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            dst_img.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dst_img)

        label_lines: list[str] = []
        for box in boxes:
            cx, cy, nw, nh = xywh_abs_to_yolo(
                box["x"], box["y"], box["w"], box["h"], box["img_w"], box["img_h"]
            )
            label_lines.append(
                f"{box['class_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
            )
        (out_root / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(label_lines) + "\n"
        )
        counts[split] += 1
    return counts


def write_data_yaml(out_root: Path) -> Path:
    data = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": ID_TO_NAME,
    }
    path = out_root / "drone_vest.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def build(
    *,
    src_root: Path,
    out_root: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
    link_images: bool = True,
    vest_csv: Path | None = None,
) -> dict:
    csv_path = src_root / "annotations.csv"
    rows = load_annotations(csv_path)
    vest_csv = vest_csv or src_root / "vest_boxes.csv"
    if not vest_csv.is_file():
        raise FileNotFoundError(
            f"missing {vest_csv}: run `hatch run vest-boxes` and review it first"
        )
    rows, dropped = add_vest_boxes(rows, usable_vest_boxes(vest_csv))
    assignment = split_videos_by_class(rows, val_ratio=val_ratio, seed=seed)
    counts = write_yolo_layout(
        rows,
        src_root=src_root,
        out_root=out_root,
        assignment=assignment,
        link_images=link_images,
    )
    data_yaml = write_data_yaml(out_root)
    per_class = Counter(ID_TO_NAME[row["class_id"]] for row in rows)
    summary = {
        "n_boxes": len(rows),
        "boxes_per_class": dict(sorted(per_class.items())),
        "dropped_vest_frames": len(dropped),
        "n_images": {"train": counts["train"], "val": counts["val"]},
        "n_videos": {
            "train": sum(1 for s in assignment.values() if s == "train"),
            "val": sum(1 for s in assignment.values() if s == "val"),
        },
        "classes": ID_TO_NAME,
        "data_yaml": str(data_yaml),
        "out_root": str(out_root),
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build Ultralytics YOLO layout from dv_dataset annotations"
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("dv_dataset"),
        help="Source dataset root with annotations.csv and class folders",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/yolo/drone_vest"),
        help="Output Ultralytics dataset root",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images instead of symlinking",
    )
    parser.add_argument(
        "--vest-boxes",
        type=Path,
        default=None,
        help="Vest box CSV from dv_train.vest_boxes (default: <src>/vest_boxes.csv)",
    )
    args = parser.parse_args(argv)

    summary = build(
        src_root=args.src,
        out_root=args.out,
        val_ratio=args.val_ratio,
        seed=args.seed,
        link_images=not args.copy_images,
        vest_csv=args.vest_boxes,
    )
    print(summary)


if __name__ == "__main__":
    main()
