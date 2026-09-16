from pydantic import BaseModel, Field


class TemporalMessage(BaseModel):
    """Metadata-only temporal summary consumed by RiskAgent."""

    perclos_60s: float = Field(ge=0, le=1)
    eye_closed_duration_ms: int = 0
    blink_count: int = 0
    yawn_duration_ms: int = 0
    yawns_5m: int = 0
    look_away_duration_ms: int = 0
    phone_duration_ms: int = 0
    head_down_duration_ms: int = 0
    neck_tilt_duration_ms: int = 0
    head_slump_duration_ms: int = 0
    head_nod_count: int = 0


# Backwards-compatible name used by the rest of the MVP.
TemporalFeatures = TemporalMessage
