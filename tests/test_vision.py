from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from edge.agents.vision_agent import VisionAgent
from edge.schemas.vision import QualityResult


def _point(x: float = 0.0, y: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y)


def test_masked_lower_face_keeps_eye_signal_but_mouth_unknown() -> None:
    points = [_point() for _ in range(478)]
    open_eye = (
        _point(0.0, 0.0), _point(0.25, 0.2), _point(0.75, 0.2),
        _point(1.0, 0.0), _point(0.75, -0.2), _point(0.25, -0.2),
    )
    agent = VisionAgent({
        "ear_closed_threshold": 0.20,
        "mar_yawn_threshold": 0.60,
        "face_detection_confidence": 0.50,
    })
    for indices in (agent.LEFT_EYE, agent.RIGHT_EYE):
        for index, point in zip(indices, open_eye):
            points[index] = point
    points[1] = _point(0.5, 0.45)
    points[234] = _point(0.2, 0.5)
    points[454] = _point(0.8, 0.5)

    class FakeMesh:
        def process(self, _frame: np.ndarray) -> SimpleNamespace:
            face = SimpleNamespace(landmark=points)
            return SimpleNamespace(multi_face_landmarks=[face])

    agent._mesh = FakeMesh()
    agent._mesh_initialized = True
    masked_quality = QualityResult(
        face_visible=False,
        brightness_score=0.5,
        blur_score=0.8,
        eye_visibility=1.0,
        mouth_visibility=0.0,
        quality="LOST",
    )

    result = agent.process(np.zeros((32, 32, 3), dtype=np.uint8), masked_quality)

    assert result.face_detected is True
    assert result.eye_state == "OPEN"
    assert result.ear is not None
    assert result.mouth_state == "UNKNOWN"
    assert result.mar is None
    preview = agent.preview_jpeg()
    assert preview is not None
    assert preview.startswith(b"\xff\xd8")

    eye_occluded_quality = masked_quality.model_copy(
        update={"eye_visibility": 0.0, "mouth_visibility": 1.0}
    )
    occluded = agent.process(
        np.zeros((32, 32, 3), dtype=np.uint8), eye_occluded_quality
    )
    assert occluded.eye_state == "UNKNOWN"
    assert occluded.ear is None
    assert occluded.mouth_state == "NORMAL"
    assert occluded.mar is not None


def test_solve_pnp_recovers_synthetic_head_pitch() -> None:
    width, height = 640, 480
    camera = np.array(
        ((width, 0, width / 2), (0, width, height / 2), (0, 0, 1)),
        dtype=np.float64,
    )
    expected_pitch = 20.0
    image_points, _ = cv2.projectPoints(
        VisionAgent.POSE_MODEL,
        np.array([[np.deg2rad(expected_pitch)], [0.0], [0.0]]),
        np.array([[0.0], [0.0], [1000.0]]),
        camera,
        np.zeros((4, 1)),
    )
    points = [_point() for _ in range(478)]
    for index, coordinates in zip(
        VisionAgent.POSE_INDICES, image_points.reshape(-1, 2)
    ):
        points[index] = _point(
            float(coordinates[0] / width), float(coordinates[1] / height)
        )

    agent = VisionAgent({"pose_smoothing_alpha": 1.0})
    pitch, yaw, roll = agent._head_pose(points, width, height)  # noqa: SLF001

    assert pitch == pytest.approx(expected_pitch, abs=0.1)
    assert yaw == pytest.approx(0, abs=0.1)
    assert roll == pytest.approx(0, abs=0.1)


def test_frontal_face_pose_is_near_neutral_not_flipped_180_degrees() -> None:
    width, height = 640, 480
    frontal_pixels = (
        (320, 240),  # nose
        (320, 400),  # chin
        (240, 180),  # left eye corner
        (400, 180),  # right eye corner
        (270, 320),  # left mouth corner
        (370, 320),  # right mouth corner
    )
    points = [_point() for _ in range(478)]
    for index, (x, y) in zip(VisionAgent.POSE_INDICES, frontal_pixels):
        points[index] = _point(x / width, y / height)

    agent = VisionAgent({"pose_smoothing_alpha": 1.0})
    pitch, yaw, roll = agent._head_pose(points, width, height)  # noqa: SLF001

    assert pitch is not None and abs(pitch) < 15
    assert yaw is not None and abs(yaw) < 5
    assert roll is not None and abs(roll) < 5
