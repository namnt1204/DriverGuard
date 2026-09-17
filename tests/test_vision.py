from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from edge.agents.vision_agent import VisionAgent
from edge.schemas.vision import QualityResult


def _point(x: float = 0.0, y: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y)


def _hybrid_agent() -> VisionAgent:
    return VisionAgent({
        "ear_closed_threshold": 0.20,
        "ear_strong_closed_threshold": 0.15,
        "ear_hysteresis_margin": 0.03,
        "eye_hybrid_enabled": True,
        "eye_glare_pixel_threshold": 235,
        "eye_max_glare_ratio": 0.12,
        "eye_min_contrast": 0.055,
        "eye_appearance_min_confidence": 0.55,
        "eye_state_window_frames": 3,
        "eye_state_min_votes": 2,
    })


def _eye_points(closed: bool) -> list[SimpleNamespace]:
    points = [_point(0.5, 0.5) for _ in range(478)]
    vertical = 0.01 if closed else 0.05
    for indices, left, right in (
        (VisionAgent.LEFT_EYE, 0.20, 0.40),
        (VisionAgent.RIGHT_EYE, 0.60, 0.80),
    ):
        eye = (
            _point(left, 0.50),
            _point(left + 0.05, 0.50 - vertical),
            _point(right - 0.05, 0.50 - vertical),
            _point(right, 0.50),
            _point(right - 0.05, 0.50 + vertical),
            _point(left + 0.05, 0.50 + vertical),
        )
        for index, point in zip(indices, eye):
            points[index] = point
    return points


def _synthetic_eye(opened: bool) -> np.ndarray:
    crop = np.full((32, 64, 3), 145, dtype=np.uint8)
    if opened:
        cv2.ellipse(crop, (32, 16), (5, 9), 0, 0, 360, (25, 25, 25), -1)
    else:
        cv2.line(crop, (18, 16), (46, 16), (20, 20, 20), 2)
    return crop


def test_eye_appearance_rejects_glasses_glare() -> None:
    agent = _hybrid_agent()
    glare = np.full((32, 64, 3), 250, dtype=np.uint8)

    evidence = agent._appearance_evidence(glare)  # noqa: SLF001

    assert evidence.state == "UNKNOWN"
    assert evidence.usable is False


@pytest.mark.parametrize("opened", (True, False))
def test_strong_ear_closure_overrides_unreliable_crop(
    monkeypatch: pytest.MonkeyPatch,
    opened: bool,
) -> None:
    agent = _hybrid_agent()
    crop = (
        _synthetic_eye(opened=True)
        if opened
        else np.full((32, 64, 3), 250, dtype=np.uint8)
    )
    monkeypatch.setattr(agent, "_eye_crop", lambda *_args: crop)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    points = _eye_points(closed=True)

    ear, first, _ = agent._classify_eyes(frame, points)  # noqa: SLF001
    _, second, _ = agent._classify_eyes(frame, points)  # noqa: SLF001

    assert ear <= agent.config["ear_strong_closed_threshold"]
    assert first == "UNKNOWN"  # Two-frame debounce remains active.
    assert second == "CLOSED"


@pytest.mark.parametrize("occluded_eye", ("left", "right"))
@pytest.mark.parametrize("opened", (True, False))
def test_one_visible_eye_drives_state_when_other_eye_is_occluded(
    monkeypatch: pytest.MonkeyPatch,
    occluded_eye: str,
    opened: bool,
) -> None:
    agent = _hybrid_agent()
    glare = np.full((32, 64, 3), 250, dtype=np.uint8)
    visible = _synthetic_eye(opened=opened)

    def crop_for_eye(_frame: np.ndarray, _points: object, indices: tuple[int, ...]) -> np.ndarray:
        is_left = indices == agent.LEFT_EYE
        is_occluded = is_left if occluded_eye == "left" else not is_left
        return glare if is_occluded else visible

    monkeypatch.setattr(agent, "_eye_crop", crop_for_eye)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    points = _eye_points(closed=not opened)

    assert agent._classify_eyes(frame, points)[1] == "UNKNOWN"  # noqa: SLF001
    assert agent._classify_eyes(frame, points)[1] == (  # noqa: SLF001
        "OPEN" if opened else "CLOSED"
    )


def test_partial_quality_does_not_discard_remaining_closed_eye(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _hybrid_agent()
    agent.config.update({"mar_yawn_threshold": 0.60, "face_detection_confidence": 0.50})
    points = _eye_points(closed=True)

    class FakeMesh:
        def process(self, _frame: np.ndarray) -> SimpleNamespace:
            return SimpleNamespace(
                multi_face_landmarks=[SimpleNamespace(landmark=points)]
            )

    agent._mesh = FakeMesh()
    agent._mesh_initialized = True
    glare = np.full((32, 64, 3), 250, dtype=np.uint8)
    closed = _synthetic_eye(opened=False)
    monkeypatch.setattr(
        agent,
        "_eye_crop",
        lambda _frame, _points, indices: glare if indices == agent.LEFT_EYE else closed,
    )
    quality = QualityResult(
        face_visible=False,
        brightness_score=0.5,
        blur_score=0.8,
        eye_visibility=0.0,
        mouth_visibility=1.0,
        quality="PARTIAL",
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    assert agent.process(frame, quality).eye_state == "UNKNOWN"
    result = agent.process(frame, quality)

    assert result.ear is not None
    assert result.eye_state == "CLOSED"


def test_both_eyes_occluded_remain_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _hybrid_agent()
    glare = np.full((32, 64, 3), 250, dtype=np.uint8)
    monkeypatch.setattr(agent, "_eye_crop", lambda *_args: glare)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    points = _eye_points(closed=False)

    assert agent._classify_eyes(frame, points)[1] == "UNKNOWN"  # noqa: SLF001
    assert agent._classify_eyes(frame, points)[1] == "UNKNOWN"  # noqa: SLF001


def test_hybrid_never_reports_open_when_image_evidence_says_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _hybrid_agent()
    closed_crop = _synthetic_eye(opened=False)
    monkeypatch.setattr(agent, "_eye_crop", lambda *_args: closed_crop)

    ear, state, confidence = agent._classify_eyes(  # noqa: SLF001
        np.zeros((100, 100, 3), dtype=np.uint8), _eye_points(closed=False)
    )

    assert ear > (
        agent.config["ear_closed_threshold"] + agent.config["ear_hysteresis_margin"]
    )
    assert state == "UNKNOWN"
    assert confidence >= 0.55


@pytest.mark.parametrize(
    ("closed", "opened", "expected"),
    ((False, True, "OPEN"), (True, False, "CLOSED")),
)
def test_hybrid_requires_two_consistent_frames(
    monkeypatch: pytest.MonkeyPatch,
    closed: bool,
    opened: bool,
    expected: str,
) -> None:
    agent = _hybrid_agent()
    crop = _synthetic_eye(opened=opened)
    monkeypatch.setattr(agent, "_eye_crop", lambda *_args: crop)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    points = _eye_points(closed=closed)

    assert agent._classify_eyes(frame, points)[1] == "UNKNOWN"  # noqa: SLF001
    assert agent._classify_eyes(frame, points)[1] == expected  # noqa: SLF001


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
