from typing import Any

import numpy as np

from edge.agents.quality_agent import QualityAgent


class _FakeDetector:
    def __init__(self, detections: list[tuple[int, int, int, int]]) -> None:
        self.detections = detections

    def empty(self) -> bool:
        return False

    def detectMultiScale(self, *_args: Any, **_kwargs: Any) -> list[tuple[int, int, int, int]]:
        return self.detections


def _agent() -> QualityAgent:
    return QualityAgent({
        "brightness_reference": 0.35,
        "blur_variance_reference": 500.0,
        "brightness_weight": 0.45,
        "blur_weight": 0.35,
        "face_weight": 0.20,
        "good_score": 0.60,
        "face_scale_factor": 1.10,
        "face_min_neighbors": 5,
        "face_min_size_px": 60,
        "minimum_brightness": 0.08,
        "minimum_blur_score": 0.03,
    })


def test_region_visibility_distinguishes_mask_from_eye_occlusion() -> None:
    frame = np.random.default_rng(7).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    agent = _agent()
    agent.detector = _FakeDetector([])  # type: ignore[assignment]

    agent.eye_detector = _FakeDetector([(20, 20, 24, 24), (90, 20, 24, 24)])  # type: ignore[assignment]
    mask = agent.process(frame)
    assert mask.eye_visibility == 1.0
    assert mask.mouth_visibility == 0.0

    agent.eye_detector = _FakeDetector([])  # type: ignore[assignment]
    eye_cover = agent.process(frame)
    assert eye_cover.eye_visibility == 0.0
    assert eye_cover.mouth_visibility == 1.0
