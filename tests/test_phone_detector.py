import numpy as np
import pytest

from edge.agents.phone_detector import COCO_CELL_PHONE_CLASS_ID, PhoneDetector


def test_yolo_output_extracts_only_cell_phone_confidence() -> None:
    phone = np.zeros((85,), dtype=np.float32)
    phone[4] = 0.9
    phone[5 + COCO_CELL_PHONE_CLASS_ID] = 0.8
    other = np.zeros((85,), dtype=np.float32)
    other[4] = 1.0
    other[5] = 0.99  # person, not a phone

    confidence = PhoneDetector._phone_confidence([np.stack([other, phone])])

    assert confidence == pytest.approx(0.72)


def test_detector_model_assets_are_packaged() -> None:
    detector = PhoneDetector()
    assert detector.available is True
    assert detector.weights_path.stat().st_size > 20_000_000
