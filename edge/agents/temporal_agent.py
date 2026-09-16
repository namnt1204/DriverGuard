from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from edge.schemas.temporal import TemporalFeatures
from edge.schemas.vision import VisionMessage

EyeState = Literal["OPEN", "CLOSED", "UNKNOWN"]


@dataclass(frozen=True, slots=True)
class _EyeSample:
    timestamp_s: float
    state: EyeState


class TemporalAgent:
    """Convert timestamped vision metadata into smoothed temporal features.

    The agent accepts only ``VisionMessage`` metadata. PERCLOS is integrated
    over time rather than calculated from frame counts, so variable FPS does
    not bias the result. UNKNOWN intervals contribute to neither numerator nor
    denominator.
    """

    def __init__(self, config: dict[str, float]) -> None:
        self.config = config
        self._eye_samples: deque[_EyeSample] = deque(
            maxlen=int(config.get("max_eye_samples", 3600))
        )
        self._yawn_events: deque[float] = deque(
            maxlen=int(config.get("max_yawn_events", 300))
        )
        self._last_timestamp_s: float | None = None
        self._eye_closed_since_s: float | None = None
        self._yawn_since_s: float | None = None
        self._look_away_since_s: float | None = None
        self._phone_since_s: float | None = None
        self._head_down_since_s: float | None = None
        self._neck_tilt_since_s: float | None = None
        self._head_slump_since_s: float | None = None
        self._blink_count = 0

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    @staticmethod
    def _parse_timestamp(timestamp: str) -> float:
        """Parse an ISO-8601 message timestamp into UTC epoch seconds."""
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"Invalid VisionMessage timestamp: {timestamp!r}") from error
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()

    @staticmethod
    def _duration_ms(start_s: float | None, now_s: float) -> int:
        if start_s is None:
            return 0
        return max(0, round((now_s - start_s) * 1000))

    @staticmethod
    def _continuous_start(current: float | None, active: bool, now_s: float) -> float | None:
        if not active:
            return None
        return now_s if current is None else current

    def _record_eye_sample(self, now_s: float, state: EyeState) -> None:
        if self._eye_samples and self._eye_samples[-1].timestamp_s == now_s:
            self._eye_samples[-1] = _EyeSample(now_s, state)
        else:
            self._eye_samples.append(_EyeSample(now_s, state))

        cutoff_s = now_s - float(self.config["perclos_window_seconds"])
        # Keep the last sample before the cutoff because it defines the state
        # at the left boundary. Older samples cannot affect the window.
        while len(self._eye_samples) >= 2 and self._eye_samples[1].timestamp_s <= cutoff_s:
            self._eye_samples.popleft()

    def _perclos(self, now_s: float) -> float:
        if len(self._eye_samples) < 2:
            return 0.0
        cutoff_s = now_s - float(self.config["perclos_window_seconds"])
        closed_s = 0.0
        known_s = 0.0

        samples = tuple(self._eye_samples)
        for current, following in zip(samples, samples[1:]):
            start_s = max(current.timestamp_s, cutoff_s)
            end_s = min(following.timestamp_s, now_s)
            duration_s = max(0.0, end_s - start_s)
            if current.state == "UNKNOWN":
                continue
            known_s += duration_s
            if current.state == "CLOSED":
                closed_s += duration_s

        return closed_s / known_s if known_s > 0 else 0.0

    def _update_eye_episode(self, state: EyeState, now_s: float) -> None:
        if state == "CLOSED":
            if self._eye_closed_since_s is None:
                self._eye_closed_since_s = now_s
            return

        if state == "OPEN" and self._eye_closed_since_s is not None:
            duration_ms = self._duration_ms(self._eye_closed_since_s, now_s)
            if duration_ms <= int(self.config["blink_max_ms"]):
                self._blink_count += 1

        # OPEN completes the episode. UNKNOWN invalidates it so an occlusion or
        # sunglasses interval can never be interpreted as eye closure.
        self._eye_closed_since_s = None

    def _update_yawn_episode(self, mouth_state: str, now_s: float) -> None:
        if mouth_state == "YAWN":
            if self._yawn_since_s is None:
                self._yawn_since_s = now_s
            return
        if mouth_state == "NORMAL" and self._yawn_since_s is not None:
            if self._duration_ms(self._yawn_since_s, now_s) >= int(self.config["yawn_min_ms"]):
                self._yawn_events.append(now_s)
        # UNKNOWN invalidates the episode rather than completing a yawn.
        self._yawn_since_s = None

    def process(self, vision: VisionMessage) -> TemporalFeatures:
        if not isinstance(vision, VisionMessage):
            raise TypeError("TemporalAgent accepts VisionMessage metadata only")

        now_s = self._parse_timestamp(vision.timestamp)
        if self._last_timestamp_s is not None and now_s < self._last_timestamp_s:
            raise ValueError("VisionMessage timestamps must be monotonic")
        self._last_timestamp_s = now_s

        self._record_eye_sample(now_s, vision.eye_state)
        self._update_eye_episode(vision.eye_state, now_s)
        self._update_yawn_episode(vision.mouth_state, now_s)

        yawn_cutoff_s = now_s - 300.0
        while self._yawn_events and self._yawn_events[0] < yawn_cutoff_s:
            self._yawn_events.popleft()

        look_threshold = float(self.config.get("look_away_degrees", 25.0))
        looking_away = vision.yaw is not None and abs(vision.yaw) >= look_threshold
        self._look_away_since_s = self._continuous_start(
            self._look_away_since_s, looking_away, now_s
        )
        self._phone_since_s = self._continuous_start(
            self._phone_since_s, vision.phone_detected, now_s
        )
        head_down_threshold = float(self.config.get("head_down_degrees", 20.0))
        head_down = vision.pitch is not None and vision.pitch >= head_down_threshold
        self._head_down_since_s = self._continuous_start(
            self._head_down_since_s, head_down, now_s
        )
        neck_tilt_threshold = float(self.config.get("neck_tilt_degrees", 25.0))
        neck_tilt = vision.roll is not None and abs(vision.roll) >= neck_tilt_threshold
        self._neck_tilt_since_s = self._continuous_start(
            self._neck_tilt_since_s, neck_tilt, now_s
        )
        self._head_slump_since_s = self._continuous_start(
            self._head_slump_since_s, head_down or neck_tilt, now_s
        )

        return TemporalFeatures(
            perclos_60s=self._perclos(now_s),
            eye_closed_duration_ms=self._duration_ms(self._eye_closed_since_s, now_s),
            blink_count=self._blink_count,
            yawn_duration_ms=self._duration_ms(self._yawn_since_s, now_s),
            yawns_5m=len(self._yawn_events),
            look_away_duration_ms=self._duration_ms(self._look_away_since_s, now_s),
            phone_duration_ms=self._duration_ms(self._phone_since_s, now_s),
            head_down_duration_ms=self._duration_ms(self._head_down_since_s, now_s),
            neck_tilt_duration_ms=self._duration_ms(self._neck_tilt_since_s, now_s),
            head_slump_duration_ms=self._duration_ms(self._head_slump_since_s, now_s),
            head_nod_count=0,
        )
