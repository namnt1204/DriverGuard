from datetime import datetime, timedelta, timezone

import pytest

from edge.agents.temporal_agent import TemporalAgent
from edge.schemas.vision import VisionMessage

CFG = {
    "perclos_window_seconds": 60,
    "max_eye_samples": 3600,
    "max_yawn_events": 300,
    "prolonged_eye_ms": 1500,
    "blink_max_ms": 500,
    "yawn_min_ms": 1200,
    "look_away_ms": 1800,
    "phone_presence_ms": 1000,
    "look_away_degrees": 25,
    "head_down_degrees": 20,
    "neck_tilt_degrees": 25,
    "head_slump_min_ms": 1500,
}
BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def vision(at_ms: int, eye: str = "OPEN", **kwargs: object) -> VisionMessage:
    timestamp = (BASE + timedelta(milliseconds=at_ms)).isoformat()
    return VisionMessage(
        timestamp=timestamp,
        face_detected=True,
        face_confidence=1,
        eye_state=eye,
        **kwargs,
    )


def test_blink_200ms_is_counted_and_not_prolonged() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, "OPEN"))
    agent.process(vision(1000, "CLOSED"))
    during_blink = agent.process(vision(1200, "CLOSED"))
    result = agent.process(vision(1200, "OPEN"))

    assert during_blink.eye_closed_duration_ms == 200
    assert during_blink.eye_closed_duration_ms < CFG["prolonged_eye_ms"]
    assert result.eye_closed_duration_ms == 0
    assert result.blink_count == 1


def test_eye_closure_2s_is_prolonged_not_blink() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, "OPEN"))
    agent.process(vision(1000, "CLOSED"))
    result = agent.process(vision(3000, "CLOSED"))

    assert result.eye_closed_duration_ms == 2000
    assert result.eye_closed_duration_ms >= CFG["prolonged_eye_ms"]
    assert result.perclos_60s == pytest.approx(2 / 3)

    opened = agent.process(vision(3000, "OPEN"))
    assert opened.blink_count == 0
    assert opened.eye_closed_duration_ms == 0


def test_unknown_sunglasses_is_excluded_and_invalidates_closure() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, "OPEN"))
    agent.process(vision(1000, "CLOSED"))
    sunglasses = agent.process(vision(2000, "UNKNOWN"))
    agent.process(vision(5000, "UNKNOWN"))
    result = agent.process(vision(6000, "OPEN"))

    # Known time is 1 second OPEN + 1 second CLOSED. The four seconds of
    # sunglasses/UNKNOWN do not enter the denominator.
    assert result.perclos_60s == pytest.approx(0.5)
    assert sunglasses.eye_closed_duration_ms == 0
    assert result.blink_count == 0


def test_temporary_false_phone_detection_does_not_persist() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, phone_detected=False))
    agent.process(vision(1000, phone_detected=True))
    transient = agent.process(vision(1100, phone_detected=True))
    result = agent.process(vision(1200, phone_detected=False))

    assert transient.phone_duration_ms == 100
    assert transient.phone_duration_ms < CFG["phone_presence_ms"]
    assert result.phone_duration_ms == 0


def test_perclos_is_time_weighted_not_frame_counted() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, "OPEN"))
    agent.process(vision(10_000, "CLOSED"))
    result = agent.process(vision(20_000, "CLOSED"))

    # There are two CLOSED messages and one OPEN message, but each state spans
    # exactly ten seconds, so frame-counted 2/3 would be incorrect.
    assert result.perclos_60s == pytest.approx(0.5)


def test_perclos_discards_time_older_than_60_seconds() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, "CLOSED"))
    agent.process(vision(20_000, "OPEN"))
    agent.process(vision(50_000, "CLOSED"))
    result = agent.process(vision(70_000, "CLOSED"))

    # Window [10s, 70s]: 10s CLOSED + 30s OPEN + 20s CLOSED.
    assert result.perclos_60s == pytest.approx(0.5)


def test_yawn_and_look_away_use_elapsed_time() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, mouth_state="YAWN", yaw=30))
    active = agent.process(vision(1200, mouth_state="YAWN", yaw=30))
    ended = agent.process(vision(2000, mouth_state="NORMAL", yaw=0))

    assert active.yawn_duration_ms == 1200
    assert active.look_away_duration_ms == 1200
    assert ended.yawn_duration_ms == 0
    assert ended.yawns_5m == 1
    assert ended.look_away_duration_ms == 0


def test_sustained_side_tilt_is_head_slump_but_brief_tilt_is_not_persistent() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(0, pitch=0, roll=0))
    agent.process(vision(1000, pitch=0, roll=30))
    brief = agent.process(vision(1400, pitch=0, roll=30))
    sustained = agent.process(vision(2600, pitch=0, roll=30))
    recovered = agent.process(vision(3000, pitch=0, roll=5))

    assert brief.neck_tilt_duration_ms == 400
    assert brief.head_slump_duration_ms < CFG["head_slump_min_ms"]
    assert sustained.neck_tilt_duration_ms == 1600
    assert sustained.head_slump_duration_ms == 1600
    assert recovered.neck_tilt_duration_ms == 0
    assert recovered.head_slump_duration_ms == 0


def test_out_of_order_timestamp_is_rejected() -> None:
    agent = TemporalAgent(CFG)
    agent.process(vision(1000))
    with pytest.raises(ValueError, match="monotonic"):
        agent.process(vision(999))


def test_raw_input_is_rejected() -> None:
    agent = TemporalAgent(CFG)
    with pytest.raises(TypeError, match="VisionMessage metadata only"):
        agent.process(object())  # type: ignore[arg-type]


def test_timestamp_ring_buffer_has_a_hard_memory_bound() -> None:
    config = CFG | {"max_eye_samples": 4}
    agent = TemporalAgent(config)
    for second in range(10):
        agent.process(vision(second * 1000, "OPEN"))
    assert len(agent._eye_samples) == 4  # noqa: SLF001 - memory safety invariant
