from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np

from edge.schemas.vision import QualityResult, VisionResult


def _distance(a: Any, b: Any) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


@dataclass(frozen=True, slots=True)
class _EyeEvidence:
    """Image-only evidence from one eye crop; no biometric data is retained."""

    state: str
    confidence: float
    usable: bool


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
        self._eye_states: deque[str] = deque(
            maxlen=max(1, int(config.get("eye_state_window_frames", 1)))
        )
        self._stable_eye_state = "UNKNOWN"

    async def start(self) -> None: pass
    async def stop(self) -> None:
        if self._mesh is not None:
            self._mesh.close()
        self._mesh = None
        self._mp = None
        self._mesh_initialized = False
        self._latest_preview_jpeg = None
        self._pose_ema = None
        self._eye_states.clear()
        self._stable_eye_state = "UNKNOWN"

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

    def _eye_crop(
        self,
        frame: np.ndarray,
        points: Any,
        indices: tuple[int, ...],
    ) -> np.ndarray | None:
        """Crop a fixed-aspect eye ROI so false landmark height cannot imply OPEN."""
        height, width = frame.shape[:2]
        xs = np.array([points[index].x * width for index in indices], dtype=float)
        ys = np.array([points[index].y * height for index in indices], dtype=float)
        eye_width = max(float(xs.max() - xs.min()), 1.0)
        center_x, center_y = float(xs.mean()), float(ys.mean())
        half_width = eye_width * 0.62
        half_height = eye_width * 0.28
        x1, x2 = max(0, int(center_x - half_width)), min(width, int(center_x + half_width) + 1)
        y1, y2 = max(0, int(center_y - half_height)), min(height, int(center_y + half_height) + 1)
        if x2 - x1 < 8 or y2 - y1 < 5:
            return None
        return frame[y1:y2, x1:x2]

    def _appearance_evidence(self, crop: np.ndarray | None) -> _EyeEvidence:
        """Classify a crop using glare/contrast gating and iris-shape evidence.

        This deliberately prefers UNKNOWN over a false OPEN. It is a lightweight
        OpenCV classifier and can run in the existing CPU worker without another
        runtime or external model file.
        """
        if crop is None or crop.size == 0:
            return _EyeEvidence("UNKNOWN", 0.0, False)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA)
        glare_threshold = int(self.config.get("eye_glare_pixel_threshold", 235))
        glare_ratio = float(np.mean(gray >= glare_threshold))
        contrast = float(np.std(gray) / 255.0)
        if (
            glare_ratio > float(self.config.get("eye_max_glare_ratio", 0.12))
            or contrast < float(self.config.get("eye_min_contrast", 0.055))
        ):
            return _EyeEvidence("UNKNOWN", 0.0, False)

        normalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        # Ignore frame/eyebrow edges and find the central dark structure. An
        # open eye normally has a vertically extended iris/pupil; a closed eye
        # is dominated by a thin horizontal lid line.
        focus = normalized[5:27, 8:56]
        cutoff = float(np.mean(focus) - 0.45 * np.std(focus))
        dark = (focus < cutoff).astype(np.uint8)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(dark, 8)
        candidates: list[tuple[int, int]] = []
        for label in range(1, count):
            x, y, component_width, component_height, area = stats[label]
            center_x, center_y = centroids[label]
            if area >= 5 and 10 <= center_x <= 38 and 3 <= center_y <= 19:
                candidates.append((int(area), int(component_height)))
        if not candidates:
            return _EyeEvidence("UNKNOWN", 0.0, True)
        _, component_height = max(candidates)
        vertical_ratio = component_height / float(focus.shape[0])
        if vertical_ratio >= 0.32:
            confidence = min(1.0, 0.5 + (vertical_ratio - 0.32) * 2.5)
            return _EyeEvidence("OPEN", confidence, True)
        if vertical_ratio <= 0.20:
            confidence = min(1.0, 0.5 + (0.20 - vertical_ratio) * 3.0)
            return _EyeEvidence("CLOSED", confidence, True)
        return _EyeEvidence("UNKNOWN", 0.35, True)

    def _ear_state(self, ear: float) -> str:
        closed = float(self.config["ear_closed_threshold"])
        opened = closed + float(self.config.get("ear_hysteresis_margin", 0.0))
        if ear < closed:
            return "CLOSED"
        if ear > opened:
            return "OPEN"
        # Hysteresis: retain a known state inside the ambiguous band.
        return self._stable_eye_state

    def _smooth_eye_state(self, candidate: str) -> str:
        if candidate == "UNKNOWN":
            # An occlusion breaks continuity; old OPEN votes must not leak
            # across a glare interval and create a false-safe state.
            self._eye_states.clear()
            self._stable_eye_state = "UNKNOWN"
            return "UNKNOWN"
        self._eye_states.append(candidate)
        required = max(1, int(self.config.get("eye_state_min_votes", 1)))
        for state in ("CLOSED", "OPEN"):
            if sum(value == state for value in self._eye_states) >= required:
                self._stable_eye_state = state
                return state
        return "UNKNOWN"

    def _classify_eyes(
        self, frame: np.ndarray, points: Any
    ) -> tuple[float, str, float]:
        ears = [self._ear(points, indices) for indices in (self.LEFT_EYE, self.RIGHT_EYE)]
        mean_ear = float(sum(ears) / len(ears))
        ear_states = [self._ear_state(value) for value in ears]
        if not bool(self.config.get("eye_hybrid_enabled", False)):
            known_ear_states = [state for state in ear_states if state != "UNKNOWN"]
            candidate = (
                known_ear_states[0]
                if known_ear_states and len(set(known_ear_states)) == 1
                else "UNKNOWN"
            )
            return mean_ear, self._smooth_eye_state(candidate), 0.5
        evidences = [
            self._appearance_evidence(self._eye_crop(frame, points, indices))
            for indices in (self.LEFT_EYE, self.RIGHT_EYE)
        ]
        minimum = float(self.config.get("eye_appearance_min_confidence", 0.0))
        strong_closed = min(
            float(self.config.get("ear_strong_closed_threshold", 0.15)),
            float(self.config["ear_closed_threshold"]),
        )

        per_eye: list[str] = []
        per_eye_trusted: list[bool] = []
        confidence_values: list[float] = []
        for ear, ear_state, evidence in zip(ears, ear_states, evidences):
            if ear <= strong_closed:
                # A deeply collapsed landmark aperture is stronger closure
                # evidence than this lightweight appearance heuristic. This
                # preserves CLOSED in dim light and through lens glare while
                # keeping disagreements near the normal threshold UNKNOWN.
                per_eye.append("CLOSED")
                per_eye_trusted.append(evidence.usable)
                confidence_values.append(max(0.75, evidence.confidence))
            elif not evidence.usable:
                per_eye.append("UNKNOWN")
                per_eye_trusted.append(False)
            elif evidence.state != "UNKNOWN" and evidence.confidence >= minimum:
                per_eye.append(evidence.state if evidence.state == ear_state else "UNKNOWN")
                per_eye_trusted.append(True)
                confidence_values.append(evidence.confidence)
            else:
                # The crop is visible but its appearance evidence is weak, so
                # retain the landmark state for this eye. This lets one visible
                # eye carry the result when the other eye is occluded.
                per_eye.append(ear_state)
                per_eye_trusted.append(True)
                confidence_values.append(0.5)

        trusted = [
            state
            for state, is_trusted in zip(per_eye, per_eye_trusted)
            if is_trusted and state != "UNKNOWN"
        ]
        known = [state for state in per_eye if state != "UNKNOWN"]
        if "CLOSED" in trusted:
            # Closure is conservative when two individually visible eyes
            # disagree (for example while one eye is being covered). This also
            # lets the remaining closed eye drive the state immediately.
            candidate = "CLOSED"
        elif "OPEN" in trusted:
            # A single visible open eye is sufficient when its partner is lost.
            candidate = "OPEN"
        elif not trusted and known and len(set(known)) == 1:
            # Both crops may be poor in dim light. Preserve an unambiguous,
            # strongly-closed EAR fallback added for low-light webcams.
            candidate = known[0]
        else:
            # No eye was usable, or two usable eyes directly disagreed.
            candidate = "UNKNOWN"
        confidence = float(np.mean(confidence_values)) if confidence_values else 0.0
        return mean_ear, self._smooth_eye_state(candidate), confidence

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
        # Haar frequently loses the full face or reports fewer than two eyes
        # when just one eye is covered. Once FaceMesh has found a face, let the
        # hybrid per-eye classifier decide which individual crop is usable.
        eye_signal_available = quality.eye_visibility >= 0.5 or (
            bool(self.config.get("eye_hybrid_enabled", False))
            and quality.quality != "LOST"
        )
        self._update_preview(
            frame,
            face_landmarks,
            eye_visible=eye_signal_available,
            mouth_visible=quality.mouth_visibility >= 0.5,
        )
        points = face_landmarks.landmark
        ear: float | None = None
        eye_state = "UNKNOWN"
        eye_confidence = 0.0
        if eye_signal_available:
            ear, eye_state, eye_confidence = self._classify_eyes(frame, points)
        else:
            self._smooth_eye_state("UNKNOWN")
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
                            eye_confidence=eye_confidence,
                            mar=mar, mouth_state=mouth_state, yaw=yaw, pitch=pitch, roll=roll)
