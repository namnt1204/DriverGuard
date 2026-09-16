from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np

from edge.schemas.vision import QualityResult


class QualityAgent:
    """The first of only two agents allowed to inspect a raw frame."""

    def __init__(self, config: dict[str, float]) -> None:
        self.config = config
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        # Some OpenCV Windows builds cannot open model paths containing Unicode.
        # Only this public model asset is copied; camera frames are never written.
        safe_path = Path(tempfile.gettempdir()) / "driverguard_haar_frontalface.xml"
        if not safe_path.exists():
            shutil.copyfile(cascade_path, safe_path)
        self.detector = cv2.CascadeClassifier(str(safe_path))
        eye_cascade_path = Path(cv2.data.haarcascades) / "haarcascade_eye_tree_eyeglasses.xml"
        safe_eye_path = Path(tempfile.gettempdir()) / "driverguard_haar_eyes.xml"
        if not safe_eye_path.exists():
            shutil.copyfile(eye_cascade_path, safe_eye_path)
        self.eye_detector = cv2.CascadeClassifier(str(safe_eye_path))

    async def start(self) -> None: pass
    async def stop(self) -> None: pass

    def process(self, frame: np.ndarray) -> QualityResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray) / 255.0)
        laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        faces: Any = self.detector.detectMultiScale(
            gray,
            float(self.config["face_scale_factor"]),
            int(self.config["face_min_neighbors"]),
            minSize=(int(self.config["face_min_size_px"]),) * 2,
        ) if not self.detector.empty() else []
        visible = len(faces) > 0
        eyes: Any = self.eye_detector.detectMultiScale(
            gray,
            float(self.config.get("eye_scale_factor", 1.10)),
            int(self.config.get("eye_min_neighbors", 4)),
            minSize=(int(self.config.get("eye_min_size_px", 20)),) * 2,
        ) if not self.eye_detector.empty() else []
        blur = min(laplacian / float(self.config["blur_variance_reference"]), 1.0)
        score = (
            min(brightness / float(self.config["brightness_reference"]), 1.0)
            * float(self.config["brightness_weight"])
            + blur * float(self.config["blur_weight"])
            + float(visible) * float(self.config["face_weight"])
        )
        usable = brightness >= float(self.config.get("minimum_brightness", 0.08)) and blur >= float(
            self.config.get("minimum_blur_score", 0.03)
        )
        if visible:
            eye_visibility, mouth_visibility = 1.0, 1.0
        elif usable and len(eyes) >= 2:
            # Upper face present but the full-face detector failed: the common
            # demo case is a lower-face mask.
            eye_visibility, mouth_visibility = 1.0, 0.0
        elif usable:
            # FaceMesh gets the final say on whether a face exists. If it does,
            # missing eye evidence is treated as upper-face occlusion while the
            # visible lower-face signal remains usable.
            eye_visibility, mouth_visibility = 0.0, 1.0
        else:
            eye_visibility, mouth_visibility = 0.0, 0.0
        quality = (
            "GOOD"
            if visible and score >= float(self.config["good_score"])
            else "PARTIAL"
            if usable and (eye_visibility > 0 or mouth_visibility > 0)
            else "LOST"
        )
        return QualityResult(face_visible=visible, brightness_score=brightness, blur_score=blur,
                             eye_visibility=eye_visibility, mouth_visibility=mouth_visibility,
                             quality=quality)
