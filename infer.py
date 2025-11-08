# infer.py
from ultralytics import YOLO
import cv2
import time
import argparse
import sys

def draw_boxes(frame, boxes, names):
    for box in boxes:
        # box.xyxy, box.conf, box.cls
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = f"{names[cls]} {conf:.2f}"
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

def main(args):
    # Load pretrained small model (will auto-download first time)
    model = YOLO(args.model)

    # Open webcam or video
    source = 0 if args.source == "webcam" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("ERROR: cannot open video source:", source)
        sys.exit(1)

    fps_smooth = 0.0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start = time.time()
        # Run detection (conf and iou thresholds adjustable)
        results = model.predict(source=frame, conf=args.conf, iou=args.iou, verbose=False)
        elapsed = time.time() - start
        fps = 1.0 / elapsed if elapsed > 0 else 0
        fps_smooth = fps_smooth * 0.9 + fps * 0.1

        # results is a list; results[0].boxes contains detections
        res = results[0]
        if hasattr(res, "boxes") and res.boxes is not None:
            draw_boxes(frame, res.boxes, model.names)

        cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.imshow("YOLOv8 Inference", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="model (yolov8n.pt, yolov8s.pt, or path to your best.pt)")
    parser.add_argument("--source", type=str, default="webcam", help="'webcam' or path to video file")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    args = parser.parse_args()
    main(args)
