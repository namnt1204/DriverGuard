from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class QualityResult(BaseModel):
    timestamp: str = Field(default_factory=now_iso)
    face_visible: bool
    brightness_score: float = Field(ge=0, le=1)
    blur_score: float = Field(ge=0, le=1)
    eye_visibility: float = Field(ge=0, le=1)
    mouth_visibility: float = Field(ge=0, le=1)
    quality: Literal["GOOD", "PARTIAL", "POOR", "LOST"]


class VisionMessage(BaseModel):
    """Metadata-only observation emitted by VisionAgent.

    This contract intentionally contains no frame, image, crop or embedding.
    """

    timestamp: str = Field(default_factory=now_iso)
    face_detected: bool
    face_confidence: float = Field(ge=0, le=1)
    ear: float | None = None
    eye_state: Literal["OPEN", "CLOSED", "UNKNOWN"] = "UNKNOWN"
    eye_confidence: float = Field(default=0, ge=0, le=1)
    mar: float | None = None
    mouth_state: Literal["NORMAL", "YAWN", "UNKNOWN"] = "UNKNOWN"
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    phone_detected: bool = False
    phone_confidence: float = Field(default=0, ge=0, le=1)


# Backwards-compatible name for modules created before the message terminology
# was standardized. Both names refer to the same metadata-only model.
VisionResult = VisionMessage
