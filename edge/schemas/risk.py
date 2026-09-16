from typing import Literal

from pydantic import BaseModel, Field


class RiskResult(BaseModel):
    fatigue_score: float = Field(ge=0, le=1)
    distraction_score: float = Field(ge=0, le=1)
    risk_score: float = Field(ge=0, le=1)
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    primary_cause: str
    confidence: float = Field(ge=0, le=1)

