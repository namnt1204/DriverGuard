from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np

from edge.schemas.vision import QualityResult, VisionResult


def _distance(a: Any, b: Any) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class VisionAgent:
    """Extract metadata and keep at most one annotated preview JPEG in RAM."""

    LEFT_EYE = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE = (362, 385, 387, 263, 373, 380)
    POSE_INDICES = (1, 152, 33, 263, 61, 291)
    POSE_MODEL = np.array(
        (
            (0.0, 0.0, 0.0),
            (0.0, 330.0, 65.0),
            (-225.0, -170.0, 135.0),
            (225.0, -170.0, 135.0),
            (-150.0, 150.0, 125.0),
            (150.0, 150.0, 125.0),
        ),
        dtype=np.float64,
    )

    def __init__(self, config: dict[str, float]) -> None:
        self.config = config
        self._mesh: Any | None = None
        self._mp: Any | None = None
        self._mesh_initialized = False
        self._latest_preview_jpeg: bytes | None = None
        self._pose_ema: tuple[float, float, float] | None = None

    async def start(self) -> None: pass
    async def stop(self) -> None:
        if self._mesh is not None:
            self._mesh.close()
        self._mesh = None
        self._mp = None
        self._mesh_initialized = False
        self._latest_preview_jpeg = None
        self._pose_ema = None

    def preview_jpeg(self) -> bytes | None:
        """Return the latest transient annotated preview; never a raw frame."""
        return self._latest_preview_jpeg

    def clear_preview(self) -> None:
        self._latest_preview_jpeg = None

    def _head_pose(
        self, points: Any, frame_width: int, frame_height: int
    ) -> tuple[float | None, float | None, float | None]:
        """Estimate pitch/yaw/roll using a six-point perspective head model."""
        image_points = np.array(
            [
                (points[index].x * frame_width, points[index].y * frame_height)
                for index in self.POSE_INDICES
            ],
            dtype=np.float64,
        )
        focal_length = float(frame_width)
        camera_matrix = np.array(
            (
                (focal_length, 0.0, frame_width / 2.0),
                (0.0, focal_length, frame_height / 2.0),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        try:
            success, rotation_vector, _ = cv2.solvePnP(
                self.POSE_MODEL,
                image_points,
                camera_matrix,
                np.zeros((4, 1), dtype=np.float64),
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            success = False
        if not success:
            self._pose_ema = None
            return None, None, None
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles = cv2.RQDecomp3x3(rotation_matrix)[0]
        raw = (float(angles[0]), float(angles[1]), float(angles[2]))
        alpha = float(self.config.get("pose_smoothing_alpha", 0.25))
        if self._pose_ema is None:
            self._pose_ema = raw
        else:
            self._pose_ema = tuple(
                previous + alpha * (current - previous)
                for previous, current in zip(self._pose_ema, raw)
            )
        return self._pose_ema

    def _update_preview(
        self,
        frame: np.ndarray,
        landmarks: Any | None = None,
        eye_visible: bool = True,
        mouth_visible: bool = True,
    ) -> None:
        annotated = frame.copy()
        if landmarks is not None and self._mp is not None:
            try:
                drawing = self._mp.solutions.drawing_utils
                styles = self._mp.solutions.drawing_styles
                mesh = self._mp.solutions.face_mesh
                if mouth_visible and eye_visible:
                    drawing.draw_landmarks(
                        image=annotated,
                        landmark_list=landmarks,
                        connections=mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=styles.get_default_face_mesh_tesselation_style(),
                    )
                contours = mesh.FACEMESH_CONTOURS
                if not eye_visible:
                    eye_connections = (
                        mesh.FACEMESH_LEFT_EYE
                        | mesh.FACEMESH_RIGHT_EYE
                        | mesh.FACEMESH_LEFT_EYEBROW
                        | mesh.FACEMESH_RIGHT_EYEBROW
                        | mesh.FACEMESH_IRISES
                    )
                    contours = contours.difference(eye_connections)
                if not mouth_visible:
                    contours = contours.difference(mesh.FACEMESH_LIPS)
                drawing.draw_landmarks(
                    image=annotated,
                    landmark_list=landmarks,
                    connections=contours,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=styles.get_default_face_mesh_contours_style(),
                )
                if eye_visible:
                    drawing.draw_landmarks(
                        image=annotated,
                        landmark_list=landmarks,
                        connections=mesh.FACEMESH_IRISES,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=styles.get_default_face_mesh_iris_connections_style(),
                    )
            except (AttributeError, TypeError, ValueError):
                # Preview decoration must never interrupt safety metadata.
                pass
        ok, encoded = cv2.imencode(
            ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
        )
        self._latest_preview_jpeg = encoded.tobytes() if ok else None

    @staticmethod
    def _prepare_mediapipe_resources(mp: Any) -> None:
        """Give MediaPipe native code an ASCII-only asset path on Windows."""
        if os.name != "nt":
            return
        from mediapipe.python import solution_base

        package_dir = Path(mp.__file__).resolve().parent
        if str(package_dir).isascii():
            return
        cache_parent = Path(
            os.environ.get("DRIVERGUARD_MEDIAPIPE_CACHE", tempfile.gettempdir())
        ).resolve()
        if not str(cache_parent).isascii():
            raise RuntimeError(
                "MediaPipe needs an ASCII-only DRIVERGUARD_MEDIAPIPE_CACHE path on Windows"
            )
        cache_root = cache_parent / f"driverguard-mediapipe-{mp.__version__}"
        cached_modules = cache_root / "mediapipe" / "modules"
        expected_graph = cached_modules / "face_landmark" / "face_landmark_front_cpu.binarypb"
        if not expected_graph.is_file():
            cached_modules.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(package_dir / "modules", cached_modules, dirs_exist_ok=True)

        # SolutionBase derives the native resource root from this attribute.
        solution_base.__file__ = str(
            cache_root / "mediapipe" / "python" / "solution_base.py"
        )

    def _ensure_mesh(self) -> None:
        if self._mesh_initialized:
            return
        self._mesh_initialized = True
        try:
            import mediapipe as mp
            self._prepare_mediapipe_resources(mp)
            self._mp = mp
            self._mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                                          min_detection_confidence=float(self.config["face_detection_confidence"]))
        except (ImportError, AttributeError):
            self._mesh = None

    @staticmethod
    def _ear(points: Any, indices: tuple[int, ...]) -> float:
        p = [points[i] for i in indices]
        return (_distance(p[1], p[5]) + _distance(p[2], p[4])) / max(2 * _distance(p[0], p[3]), 1e-6)

    def process(self, frame: np.ndarray, quality: QualityResult) -> VisionResult:
        # Do not gate all facial signals on the legacy full-face Haar detector.
        # A mask can hide the lower face while FaceMesh still has reliable eye
        # landmarks. Signal-level visibility below keeps the mouth UNKNOWN
        # instead of inventing a MAR/yawn value through an occlusion.
        self._ensure_mesh()
        if self._mesh is None:
            self._update_preview(frame)
            return VisionResult(face_detected=quality.face_visible, face_confidence=0.4 if quality.face_visible else 0)
        result = self._mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            self._pose_ema = None
            self._update_preview(frame)
            return VisionResult(face_detected=False, face_confidence=0)
        face_landmarks = result.multi_face_landmarks[0]
        self._update_preview(
            frame,
            face_landmarks,
            eye_visible=quality.eye_visibility >= 0.5,
            mouth_visible=quality.mouth_visibility >= 0.5,
        )
        points = face_landmarks.landmark
        ear: float | None = None
        eye_state = "UNKNOWN"
        if quality.eye_visibility >= 0.5:
            ear = (self._ear(points, self.LEFT_EYE) + self._ear(points, self.RIGHT_EYE)) / 2
            eye_state = "CLOSED" if ear < self.config["ear_closed_threshold"] else "OPEN"
        frame_height, frame_width = frame.shape[:2]
        pitch, yaw, roll = self._head_pose(points, frame_width, frame_height)
        mar: float | None = None
        mouth_state = "UNKNOWN"
        if quality.mouth_visibility >= 0.5:
            mar = (_distance(points[13], points[14]) * 2) / max(
                _distance(points[78], points[308]), 1e-6
            )
            mouth_state = "YAWN" if mar > self.config["mar_yawn_threshold"] else "NORMAL"
        confidence = 0.9 if quality.face_visible else 0.7
        return VisionResult(face_detected=True, face_confidence=confidence, ear=ear, eye_state=eye_state,
                            mar=mar, mouth_state=mouth_state, yaw=yaw, pitch=pitch, roll=roll)
