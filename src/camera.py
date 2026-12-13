import cv2

from dv_train.infer_onnx import (
    YoloOnnxDetector,
    draw_detections
)

MODEL_PATH = "artifacts/yolo/drone_vest_ft/weights/best.onnx"

def main():
    try:
        detector = YoloOnnxDetector(
            MODEL_PATH
        )
    except ImportError as e:
        raise SystemExit(
            "onnxruntime not installed. pip install -e '.[onnx]' then retry."
        ) from e

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cannot open USB camera.")
        return

    print("Detection activated. Press Q to end it.")

    try:
        while True:
            ret, frame = camera.read()

            if not ret:
                print("Couldn't retrieve a frame.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            detections = detector.predict(rgb)

            for detection in detections:
                print(
                    f"{detection.class_name}: "
                    f"{detection.score:.3f} "
                    f"{detection.xyxy}"
                )

            result = draw_detections(rgb, detections)

            cv2.imshow("YOLO - Drone & Vest Detection", result)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()