from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from edge.schemas.risk import RiskResult
from edge.schemas.temporal import TemporalMessage


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(max(float(value), lower), upper)


class RiskAgent:
    """Deterministic and explainable contextual risk engine."""

    LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.level_index = 0
        self._validate_config()

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    @staticmethod
    def _normalize(value: float, full_scale: float) -> float:
        if full_scale <= 0:
            raise ValueError("Risk normalization scales must be positive")
        return _clamp(value / full_scale)

    @staticmethod
    def _weighted_score(
        normalized: Mapping[str, float], weights: Mapping[str, float]
    ) -> tuple[float, dict[str, float]]:
        contributions = {
            name: normalized[name] * float(weight)
            for name, weight in weights.items()
        }
        total_weight = sum(float(weight) for weight in weights.values())
        if total_weight <= 0:
            raise ValueError("Risk weights must have a positive sum")
        return _clamp(sum(contributions.values()) / total_weight), contributions

    def _validate_config(self) -> None:
        for section in ("normalization", "weights", "context", "levels"):
            if section not in self.config:
                raise ValueError(f"Missing risk config section: {section}")
        levels = self.config["levels"]
        enter = [levels["medium_enter"], levels["high_enter"], levels["critical_enter"]]
        if not (0 <= enter[0] < enter[1] < enter[2] <= 1):
            raise ValueError("Risk enter thresholds must be strictly increasing")
        if not (
            levels["medium_exit"] < levels["medium_enter"]
            and levels["high_exit"] < levels["high_enter"]
            and levels["critical_exit"] < levels["critical_enter"]
        ):
            raise ValueError("Every risk exit threshold must be below its enter threshold")

    def _normalized_features(
        self, temporal: TemporalMessage, fatigue_trend: float
    ) -> tuple[dict[str, float], dict[str, float]]:
        scale = self.config["normalization"]
        eye_duration_ms = temporal.eye_closed_duration_ms
        prolonged_eye = (
            0.0
            if eye_duration_ms < float(scale["prolonged_eye_min_ms"])
            else self._normalize(eye_duration_ms, float(scale["prolonged_eye_ms"]))
        )
        fatigue = {
            "perclos": self._normalize(temporal.perclos_60s, float(scale["perclos"])),
            "prolonged_eye": prolonged_eye,
            "yawn": self._normalize(temporal.yawns_5m, float(scale["yawns_5m"])),
            "head_nod": self._normalize(temporal.head_nod_count, float(scale["head_nods"])),
            "fatigue_trend": self._normalize(
                max(fatigue_trend, 0.0), float(scale["fatigue_trend"])
            ),
        }

        phone_ms = temporal.phone_duration_ms
        phone = 0.0 if phone_ms < float(scale["phone_min_ms"]) else self._normalize(
            phone_ms, float(scale["phone_full_scale_ms"])
        )
        look_ms = temporal.look_away_duration_ms
        look_away = 0.0 if look_ms < float(scale["look_away_min_ms"]) else self._normalize(
            look_ms, float(scale["look_away_full_scale_ms"])
        )
        return fatigue, {"phone": phone, "look_away": look_away}

    def _context_multiplier(
        self, speed_kmh: float, continuous_drive_minutes: float
    ) -> float:
        context = self.config["context"]
        speed_config = context["speed"]
        speed = max(float(speed_kmh), 0.0)
        if speed == 0:
            speed_multiplier = float(speed_config["parked_multiplier"])
        else:
            speed_fraction = _clamp(speed / float(speed_config["max_kmh"]))
            speed_multiplier = float(speed_config["base_multiplier"]) + (
                speed_fraction * float(speed_config["max_bonus"])
            )

        duration_config = context["driving_duration"]
        duration_fraction = _clamp(
            max(float(continuous_drive_minutes), 0.0)
            / float(duration_config["full_scale_minutes"])
        )
        duration_multiplier = 1.0 + (
            duration_fraction * float(duration_config["max_bonus"])
        )
        return speed_multiplier * duration_multiplier

    @staticmethod
    def _primary_cause(contributions: Mapping[str, float]) -> str:
        cause, contribution = max(contributions.items(), key=lambda item: item[1])
        return cause if contribution > 0 else "none"

    def process(
        self,
        temporal: TemporalMessage,
        speed_kmh: float,
        continuous_drive_minutes: float,
        fatigue_trend: float,
        confidence: float,
    ) -> RiskResult:
        if not isinstance(temporal, TemporalMessage):
            raise TypeError("RiskAgent accepts TemporalMessage metadata only")

        fatigue_features, distraction_features = self._normalized_features(
            temporal, fatigue_trend
        )
        weights = self.config["weights"]
        raw_fatigue, fatigue_contributions = self._weighted_score(
            fatigue_features, weights["fatigue"]
        )
        raw_distraction, distraction_contributions = self._weighted_score(
            distraction_features, weights["distraction"]
        )

        # Confidence can only attenuate evidence. It can never create or
        # amplify risk, including when callers pass values outside [0, 1].
        effective_confidence = _clamp(confidence)
        fatigue_score = raw_fatigue * effective_confidence
        distraction_score = raw_distraction * effective_confidence
        evidence_score = max(fatigue_score, distraction_score)
        risk_score = _clamp(
            evidence_score
            * self._context_multiplier(speed_kmh, continuous_drive_minutes)
        )

        self._apply_hysteresis(risk_score)
        contributions = fatigue_contributions | distraction_contributions
        return RiskResult(
            fatigue_score=fatigue_score,
            distraction_score=distraction_score,
            risk_score=risk_score,
            risk_level=self.LEVELS[self.level_index],
            primary_cause=self._primary_cause(contributions),
            confidence=effective_confidence,
        )

    def _apply_hysteresis(self, score: float) -> None:
        levels = self.config["levels"]
        enter = (
            0.0,
            float(levels["medium_enter"]),
            float(levels["high_enter"]),
            float(levels["critical_enter"]),
        )
        exit_threshold = (
            0.0,
            float(levels["medium_exit"]),
            float(levels["high_exit"]),
            float(levels["critical_exit"]),
        )

        # Escalation may immediately reflect strong evidence. De-escalation is
        # limited to one state per update, so CRITICAL can never jump to LOW.
        while self.level_index < 3 and score >= enter[self.level_index + 1]:
            self.level_index += 1
        if self.level_index > 0 and score < exit_threshold[self.level_index]:
            self.level_index -= 1
