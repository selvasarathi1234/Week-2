# train.py
from ultralytics import YOLO
import argparse
import os

"""
Usage:
- Prepare dataset in YOLO format (images + labels) and a data.yaml (see README below)
- Run: python train.py --data data.yaml --epochs 50 --img 640 --batch 8
"""

def main(args):
    model = YOLO(args.model)  # loads pretrained weights automatically if yolov8s.pt
    # Train
    model.train(data=args.data, epochs=args.epochs, imgsz=args.img, batch=args.batch, project=args.project, name=args.name)

if __name__ == "_main_":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolov8s.pt")
    parser.add_argument("--data", type=str, default="data.yaml", help="path to data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--img", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", type=str, default="runs")
    parser.add_argument("--name", type=str, default="exp")
    args = parser.parse_args()
    main(args)