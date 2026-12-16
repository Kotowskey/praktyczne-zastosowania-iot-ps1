import argparse
import threading
from pathlib import Path

import cv2

from dv_train.infer_onnx import (
    YoloOnnxDetector,
    draw_detections
)
from dv_train.roles import assign_roles, has_roles

MODEL_PATH = "artifacts/yolo/drone_vest_ft/weights/best.onnx"

# V4L2 driver name of the MacBook FaceTime camera under Asahi Linux.
MACBOOK_CAMERA_DRIVER = "apple-isp"


def find_macbook_camera() -> str:
    """Return the /dev/videoN path of the MacBook FaceTime camera."""
    for node in sorted(Path("/sys/class/video4linux").glob("video*")):
        name_file = node / "name"
        if name_file.exists() and name_file.read_text().strip() == MACBOOK_CAMERA_DRIVER:
            return f"/dev/{node.name}"
    raise SystemExit(
        f"MacBook camera ({MACBOOK_CAMERA_DRIVER}) not found under /sys/class/video4linux."
    )


def open_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    if args.macbook:
        device = find_macbook_camera()
        print(f"Using MacBook camera at {device}")
        camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    else:
        device = int(args.device) if args.device.isdigit() else args.device
        camera = cv2.VideoCapture(device)
    if args.width:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return camera


class LatestFrameReader:
    """Reads frames continuously on a background thread, keeping only the newest.

    Some drivers (e.g. Asahi's apple-isp) stall the stream if the consumer
    dequeues frames slower than the camera produces them, which happens when
    inference takes longer than a frame interval.
    """

    def __init__(self, camera: cv2.VideoCapture):
        self._camera = camera
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stopped = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped:
            ok, frame = self._camera.read()
            with self._cond:
                if not ok:
                    self._stopped = True
                else:
                    self._frame = frame
                    self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq: int) -> tuple[int, "cv2.typing.MatLike | None"]:
        """Wait for a frame newer than last_seq; return (seq, frame) or (seq, None) once stopped."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > last_seq or self._stopped)
            if self._seq > last_seq:
                return self._seq, self._frame
            return self._seq, None

    def stop(self) -> None:
        self._stopped = True
        self._thread.join(timeout=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live drone/vest detection from a camera.")
    parser.add_argument(
        "--device", default="0",
        help="Camera index or device path (default: 0).",
    )
    parser.add_argument(
        "--macbook", action="store_true",
        help="Use the built-in MacBook FaceTime camera (Asahi Linux, apple-isp).",
    )
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument(
        "--raw", action="store_true",
        help="Show the model's own person/vest boxes instead of worker/intruder.",
    )
    parser.add_argument(
        "--mqtt", action="store_true",
        help="Publish drone / intruder detections to the broker in configs/mqtt.yaml.",
    )
    parser.add_argument("--mqtt-config", default="configs/mqtt.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        detector = YoloOnnxDetector(
            MODEL_PATH
        )
    except ImportError as e:
        raise SystemExit(
            "onnxruntime not installed. pip install -e '.[onnx]' then retry."
        ) from e

    # Worker / intruder needs a model with separate person and vest classes;
    # older drone / vest / no_vest models are shown as they are.
    use_roles = has_roles(detector.class_names) and not args.raw

    publisher = None
    if args.mqtt:
        if args.raw:
            raise SystemExit("--mqtt sends intruders, so it can't be combined with --raw.")
        from dv_train.mqtt_alerts import MqttAlertPublisher
        publisher = MqttAlertPublisher(args.mqtt_config)

    camera = open_camera(args)

    if not camera.isOpened():
        print("Cannot open camera.")
        return

    print("Detection activated. Press Q to end it.")

    reader = LatestFrameReader(camera)
    seq = 0

    try:
        while True:
            seq, frame = reader.read(seq)

            if frame is None:
                print("Couldn't retrieve a frame.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            detections = detector.predict(rgb)
            if use_roles:
                detections = assign_roles(detections)

            for detection in detections:
                print(
                    f"{detection.class_name}: "
                    f"{detection.score:.3f} "
                    f"{detection.xyxy}"
                )

            result = draw_detections(rgb, detections)
            if publisher is not None:
                publisher.handle(detections, (frame.shape[1], frame.shape[0]), rgb)

            cv2.imshow("YOLO - Drone & Vest Detection", result)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        reader.stop()
        camera.release()
        if publisher is not None:
            publisher.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()