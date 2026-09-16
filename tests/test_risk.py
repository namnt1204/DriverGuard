import pytest

from edge.agents.risk_agent import RiskAgent
from edge.config_loader import load_yaml
from edge.schemas.temporal import TemporalMessage


def agent() -> RiskAgent:
    # Tests intentionally load production YAML so weights, normalization scales
    # and hysteresis thresholds cannot silently drift from runtime behavior.
    return RiskAgent(load_yaml("risk.yaml")["risk"])


def assess(
    risk: RiskAgent,
    temporal: TemporalMessage,
    speed: float = 0,
    drive_minutes: float = 0,
    fatigue_trend: float = 0,
    confidence: float = 1,
):
    return risk.process(
        temporal=temporal,
        speed_kmh=speed,
        continuous_drive_minutes=drive_minutes,
        fatigue_trend=fatigue_trend,
        confidence=confidence,
    )


def test_blink_at_80kmh_stays_low() -> None:
    # Blink count itself carries no risk; only a negligible time-weighted
    # PERCLOS residue is present after a normal 200 ms blink.
    result = assess(
        agent(),
        TemporalMessage(perclos_60s=0.2 / 60, blink_count=1),
        speed=80,
    )

    assert result.risk_level == "LOW"
    assert result.risk_score < 0.05
    assert result.primary_cause == "perclos"


def test_prolonged_closure_at_80kmh_becomes_high() -> None:
    result = assess(
        agent(),
        TemporalMessage(perclos_60s=0, eye_closed_duration_ms=2000),
        speed=80,
    )

    assert result.risk_level == "HIGH"
    assert result.fatigue_score == pytest.approx(0.60)
    assert result.distraction_score == 0
    assert result.primary_cause == "prolonged_eye"


def test_phone_parked_is_lower_risk_than_phone_at_80kmh() -> None:
    phone = TemporalMessage(perclos_60s=0, phone_duration_ms=2000)
    parked = assess(agent(), phone, speed=0)
    highway = assess(agent(), phone, speed=80)

    assert parked.risk_score < highway.risk_score
    assert parked.risk_level == "LOW"
    assert highway.risk_level == "HIGH"
    assert parked.distraction_score == highway.distraction_score
    assert highway.primary_cause == "phone"


def test_sunglasses_unknown_does_not_become_eye_closure_risk() -> None:
    # TemporalAgent maps an UNKNOWN-only interval to zero known PERCLOS and no
    # eye-closure duration. Lower quality confidence cannot create risk.
    unknown = TemporalMessage(perclos_60s=0, eye_closed_duration_ms=0)
    result = assess(agent(), unknown, speed=80, confidence=0.35)

    assert result.fatigue_score == 0
    assert result.risk_score == 0
    assert result.risk_level == "LOW"
    assert result.primary_cause == "none"


def test_hysteresis_prevents_threshold_oscillation() -> None:
    risk = agent()
    above_enter = TemporalMessage(
        perclos_60s=0.35, yawns_5m=3, head_nod_count=3
    )
    below_enter_but_above_exit = TemporalMessage(
        perclos_60s=0.35, yawns_5m=3
    )

    assert assess(risk, above_enter, speed=50, fatigue_trend=0.7).risk_level == "MEDIUM"
    for _ in range(4):
        assert assess(
            risk, below_enter_but_above_exit, speed=50, fatigue_trend=0.7
        ).risk_level == "MEDIUM"
        assert assess(
            risk, above_enter, speed=50, fatigue_trend=0.7
        ).risk_level == "MEDIUM"

    assert assess(risk, TemporalMessage(perclos_60s=0), speed=50).risk_level == "LOW"


def test_low_confidence_only_reduces_contribution() -> None:
    closure = TemporalMessage(perclos_60s=0, eye_closed_duration_ms=2000)
    confident = assess(agent(), closure, speed=80, confidence=1)
    uncertain = assess(agent(), closure, speed=80, confidence=0.2)

    assert uncertain.fatigue_score == pytest.approx(confident.fatigue_score * 0.2)
    assert uncertain.risk_score < confident.risk_score


def test_speed_and_duration_cannot_create_risk_without_evidence() -> None:
    result = assess(
        agent(), TemporalMessage(perclos_60s=0), speed=120, drive_minutes=600
    )
    assert result.risk_score == 0
    assert result.risk_level == "LOW"


def test_critical_cannot_drop_to_low_in_one_update() -> None:
    risk = agent()
    extreme = TemporalMessage(
        perclos_60s=1,
        eye_closed_duration_ms=3000,
        yawns_5m=3,
        head_nod_count=3,
    )
    assert assess(risk, extreme, speed=100, fatigue_trend=1).risk_level == "CRITICAL"

    cleared = assess(risk, TemporalMessage(perclos_60s=0), speed=0)
    assert cleared.risk_score == 0
    assert cleared.risk_level == "HIGH"


def test_non_temporal_input_is_rejected() -> None:
    with pytest.raises(TypeError, match="TemporalMessage metadata only"):
        assess(agent(), object())  # type: ignore[arg-type]
