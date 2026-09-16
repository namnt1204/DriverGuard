from __future__ import annotations

import logging
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)
COCO_CELL_PHONE_CLASS_ID = 67


class PhoneDetector:
    """Lazy OpenCV-DNN cell-phone detector using YOLOv4-tiny COCO weights."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        model_dir = Path(__file__).resolve().parents[1] / "models"
        self.config_path = model_dir / "yolov4-tiny.cfg"
        self.weights_path = model_dir / "yolov4-tiny.weights"
        self._net: Any | None = None
        self._output_names: tuple[str, ...] = ()
        self._initialization_attempted = False

    @property
    def available(self) -> bool:
        return self.config_path.is_file() and self.weights_path.is_file()

    @staticmethod
    def _ascii_model_paths(config_path: Path, weights_path: Path) -> tuple[Path, Path]:
        if str(config_path).isascii() and str(weights_path).isascii():
            return config_path, weights_path
        cache = Path(tempfile.gettempdir()) / "driverguard-phone-model"
        cache.mkdir(parents=True, exist_ok=True)
        safe_config = cache / config_path.name
        safe_weights = cache / weights_path.name
        if not safe_config.is_file() or safe_config.stat().st_size != config_path.stat().st_size:
            shutil.copyfile(config_path, safe_config)
        if not safe_weights.is_file() or safe_weights.stat().st_size != weights_path.stat().st_size:
            shutil.copyfile(weights_path, safe_weights)
        return safe_config, safe_weights

    def _ensure_model(self) -> bool:
        if self._net is not None:
            return True
        if self._initialization_attempted:
            return False
        self._initialization_attempted = True
        if not self.available:
            LOGGER.warning("Phone model assets are missing; LIVE CV phone detection is disabled")
            return False
        try:
            config, weights = self._ascii_model_paths(self.config_path, self.weights_path)
            self._net = cv2.dnn.readNetFromDarknet(str(config), str(weights))
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._output_names = tuple(self._net.getUnconnectedOutLayersNames())
            return True
        except (cv2.error, OSError):
            LOGGER.exception("Unable to initialize the phone detector")
            self._net = None
            return False

    @staticmethod
    def _phone_confidence(outputs: Any) -> float:
        best = 0.0
        for output in outputs:
            for detection in output:
                if len(detection) <= 5 + COCO_CELL_PHONE_CLASS_ID:
                    continue
                objectness = float(detection[4])
                class_scores = detection[5:]
                class_id = int(np.argmax(class_scores))
                if class_id != COCO_CELL_PHONE_CLASS_ID:
                    continue
                best = max(best, objectness * float(class_scores[class_id]))
        return best

    def process(self, frame: np.ndarray) -> tuple[bool, float]:
        if not self._ensure_model():
            return False, 0.0
        input_size = int(self.config.get("input_size", 416))
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1 / 255.0,
            size=(input_size, input_size),
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob)
        confidence = self._phone_confidence(self._net.forward(self._output_names))
        threshold = float(self.config.get("confidence_threshold", 0.25))
        return confidence >= threshold, confidence


class MockPhoneDetector(PhoneDetector):
    def __init__(self) -> None:
        self.detected = False

    def process(self, frame: np.ndarray) -> tuple[bool, float]:
        return self.detected, 0.95 if self.detected else 0.0
