"""Fine-tune YOLO for drone / vest / no_vest detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dv_train.config import load_config
from dv_train.versioning import git_commit, write_metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO for drone, vest, and no_vest detection"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/yolo_drone_vest.yaml")
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config / data yaml without training",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    repo_root = args.config.resolve().parent.parent

    data_yaml = repo_root / cfg.get("data_yaml", "data/yolo/drone_vest/drone_vest.yaml")
    print("Classes: drone (0), vest (1), no_vest (2)")
    print(f"detector_model_id={cfg.get('detector_model_id')}")
    print(f"detector_model_version={cfg.get('detector_model_version')}")
    print(f"data_yaml={data_yaml}")

    if args.dry_run:
        if not data_yaml.is_file():
            print(
                f"dry-run: data yaml missing — run build-dv-yolo first: {data_yaml}"
            )
        else:
            print(f"dry-run: found {data_yaml}")
        return

    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit(
            "ultralytics not installed. pip install -e '.[yolo]' then retry."
        ) from e

    if not data_yaml.is_file():
        raise SystemExit(
            f"Missing {data_yaml}. Run: python -m dv_train.build_dv_yolo"
        )

    model = YOLO(cfg.get("base_weights", "yolo11n.pt"))
    results = model.train(
        data=str(data_yaml),
        epochs=int(cfg.get("epochs", 50)),
        imgsz=int(cfg.get("imgsz", 640)),
        batch=int(cfg.get("batch", 16)),
        device=cfg.get("device"),
        project=str(repo_root / cfg.get("project", "artifacts/yolo")),
        name=str(cfg.get("name", "drone_vest_ft")),
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    meta_extra = {"kind": "yolo_checkpoint", "git_commit": git_commit()}
    write_metadata(
        best.with_suffix(".json"),
        model_id=str(cfg.get("detector_model_id", "yolo11n_drone_vest")),
        model_version=str(cfg.get("detector_model_version", "1.0.0")),
        input_size=int(cfg.get("imgsz", 640)),
        detector=True,
        extra=meta_extra,
    )

    if cfg.get("export_onnx", True):
        export_path = model.export(format="onnx")
        export_path = Path(export_path)
        write_metadata(
            export_path.with_suffix(".json"),
            model_id=str(cfg.get("detector_model_id", "yolo11n_drone_vest")),
            model_version=str(cfg.get("detector_model_version", "1.0.0")),
            input_size=int(cfg.get("imgsz", 640)),
            detector=True,
            extra={"kind": "yolo_onnx", "git_commit": git_commit()},
        )
        print(f"exported detector ONNX → {export_path}")

    summary = {"best": str(best), "save_dir": str(save_dir)}
    (save_dir / "finetune_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
