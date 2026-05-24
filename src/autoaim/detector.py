from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ModelConfig
from .types import Detection


class YoloDetector:
    def __init__(self, cfg: ModelConfig) -> None:
        from ultralytics import YOLO

        model_path = Path(cfg.path)
        if not model_path.exists():
            raise FileNotFoundError(f"model not found: {model_path}")

        self.cfg = cfg
        self.model = YOLO(str(model_path))

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            device=self.cfg.device,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections: list[Detection] = []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy() if boxes.cls is not None else np.zeros(len(xyxy))
        for box, confidence, class_id in zip(xyxy, confs, classes, strict=False):
            x1, y1, x2, y2 = box.tolist()
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(confidence),
                    class_id=int(class_id),
                )
            )
        return detections
