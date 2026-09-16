from __future__ import annotations

import asyncio
import logging
import math
import os
import sys
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable

import cv2

from edge.agents.alert_agent import AlertAgent
from edge.agents.memory_agent import MemoryAgent
from edge.agents.phone_detector import PhoneDetector
from edge.agents.quality_agent import QualityAgent
from edge.agents.risk_agent import RiskAgent
from edge.agents.temporal_agent import TemporalAgent
from edge.agents.vision_agent import VisionAgent
from edge.config_loader import load_yaml
from edge.event_bus import EventBus
from edge.schemas.vision import VisionResult
from simulator.can_simulator import CANSimulator

SCENARIOS = ("NORMAL", "BLINK", "DROWSY", "YAWNING", "LOOK_AWAY", "PHONE_HIGHWAY",
             "PHONE_PARKED", "SUNGLASSES")
SCENARIO_SPEEDS = {
    "NORMAL": 50.0,
    "BLINK": 50.0,
    "DROWSY": 65.0,
    "YAWNING": 50.0,
    "LOOK_AWAY": 80.0,
    "PHONE_HIGHWAY": 80.0,
    "PHONE_PARKED": 0.0,
    "SUNGLASSES": 50.0,
}
LOGGER = logging.getLogger(__name__)


class EdgeOrchestrator:
    """Publish metadata and expose one transient annotated local preview frame."""

    def __init__(
        self,
        bus: EventBus,
        persist_event: Callable[[dict[str, Any]], int] | None = None,
        camera_index: int = 0,
        initial_mode: str = "SIMULATION",
    ) -> None:
        if initial_mode not in {"SIMULATION", "LIVE_CV"}:
            raise ValueError("DRIVERGUARD_SOURCE must be 'simulation' or 'live_cv'")
        self.bus = bus
        self.persist_event = persist_event
        self.camera_index = camera_index
        thresholds = load_yaml("thresholds.yaml")
        self.thresholds = thresholds
        self._risk_config = load_yaml("risk.yaml")["risk"]
        self._alert_config = load_yaml("alerts.yaml")["alert"]
        self.quality = QualityAgent(thresholds["quality"])
        self.vision = VisionAgent(thresholds["vision"])
        self.phone_detector = PhoneDetector(thresholds.get("phone", {}))
        self.temporal = TemporalAgent(thresholds["temporal"])
        self.risk = RiskAgent(self._risk_config)
        self.memory = MemoryAgent()
        self.alert = AlertAgent(self._alert_config)
        self.can = CANSimulator()
        self.mode = initial_mode
        self.scenario = "NORMAL"
        self._task: asyncio.Task[None] | None = None
        self._scenario_started = time.monotonic()
        self._started = time.monotonic()
        self._latencies: deque[float] = deque(maxlen=600)
        self._frames = 0
        self._last_event_key: tuple[str, str] | None = None
        self._state_revision = 0
        self._capture: cv2.VideoCapture | None = None
        self._worker_task: asyncio.Task[Any] | None = None
        self._camera_retry_at = 0.0
        self._camera_read_failures = 0
        self._last_phone_detection_at = 0.0
        self._phone_hits = 0
        self._phone_misses = 0
        self._phone_active = False
        self._phone_confidence = 0.0
        self.camera_status = "OFF"

    async def start(self) -> None:
        if self._task is None:
            self._started = time.monotonic()
            self._scenario_started = self._started
            self._frames = 0
            self._latencies.clear()
            self._reset_agents()
            self._task = asyncio.create_task(self._run(), name="edge-orchestrator")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try: await self._task
            except asyncio.CancelledError: pass
            self._task = None
        if self._worker_task is not None:
            try:
                await asyncio.shield(self._worker_task)
            except Exception:
                LOGGER.exception("CV worker failed during shutdown")
            self._worker_task = None
        self._release_capture()
        await self.vision.stop()

    def configure(self, mode: str | None = None, scenario: str | None = None,
                  speed_kmh: float | None = None) -> dict[str, Any]:
        if mode is not None:
            if mode not in {"SIMULATION", "LIVE_CV"}: raise ValueError("Unknown mode")
            self.mode = mode
            self._reset_phone_detection()
            self.camera_status = "STARTING" if mode == "LIVE_CV" else "OFF"
            if mode != "LIVE_CV":
                self.vision.clear_preview()
        if scenario is not None:
            if scenario not in SCENARIOS: raise ValueError("Unknown scenario")
            self.scenario = scenario
            self._scenario_started = time.monotonic()
            self._reset_agents()
            self.can.set_speed(SCENARIO_SPEEDS[scenario])
        if speed_kmh is not None: self.can.set_speed(speed_kmh)
        if mode is not None or scenario is not None or speed_kmh is not None:
            self._state_revision += 1
        return self.status()

    def _reset_agents(self) -> None:
        self.temporal = TemporalAgent(self.thresholds["temporal"])
        self.risk = RiskAgent(self._risk_config)
        self.memory = MemoryAgent()
        self.alert = AlertAgent(self._alert_config)
        self._last_event_key = None

    def _reset_phone_detection(self) -> None:
        self._last_phone_detection_at = 0.0
        self._phone_hits = 0
        self._phone_misses = 0
        self._phone_active = False
        self._phone_confidence = 0.0

    def reset_trip(self) -> dict[str, Any]:
        """Reset all temporal trip state without restarting the process."""
        now = time.monotonic()
        self.mode = "SIMULATION"
        self.camera_status = "OFF"
        self.scenario = "NORMAL"
        self.can.set_speed(SCENARIO_SPEEDS["NORMAL"])
        self._started = now
        self._scenario_started = now
        self._frames = 0
        self._latencies.clear()
        self._reset_agents()
        self._reset_phone_detection()
        self.vision.clear_preview()
        self._state_revision += 1
        return self.status() | {"trip_reset": True}

    def status(self) -> dict[str, Any]:
        return {"mode": self.mode, "scenario": self.scenario, "speed_kmh": self.can.speed_kmh,
                "camera_status": self.camera_status, "scenarios": list(SCENARIOS)}

    def metrics(self) -> dict[str, float]:
        values = sorted(self._latencies)
        percentile = lambda p: values[min(int(len(values) * p), len(values)-1)] if values else 0.0
        elapsed = max(time.monotonic() - self._started, 1e-6)
        return {"processed_fps": self._frames / elapsed, "latency_p50_ms": percentile(.50),
                "latency_p95_ms": percentile(.95), "frames_processed": float(self._frames)}

    def acknowledge(self, alert_id: str) -> bool: return self.alert.acknowledge(alert_id)

    def preview_jpeg(self) -> bytes | None:
        return self.vision.preview_jpeg() if self.mode == "LIVE_CV" else None

    def settings(self) -> dict[str, float]:
        vision = self.thresholds["vision"]
        temporal = self.thresholds["temporal"]
        return {"ear_closed_threshold": float(vision["ear_closed_threshold"]),
                "perclos_warning_threshold": float(self.risk.config["normalization"]["perclos"]),
                "look_away_ms": float(temporal["look_away_ms"]),
                "phone_presence_ms": float(temporal["phone_presence_ms"])}

    def update_settings(self, values: dict[str, float]) -> dict[str, float]:
        if "ear_closed_threshold" in values:
            value = min(max(values["ear_closed_threshold"], .1), .4)
            self.thresholds["vision"]["ear_closed_threshold"] = value
            self.vision.config["ear_closed_threshold"] = value
        if "perclos_warning_threshold" in values:
            self.risk.config["normalization"]["perclos"] = min(max(values["perclos_warning_threshold"], .1), .8)
        for key in ("look_away_ms", "phone_presence_ms"):
            if key in values:
                value = min(max(values[key], 200), 10000)
                self.thresholds["temporal"][key] = value
                self.temporal.config[key] = value
                risk_key = "phone_min_ms" if key == "phone_presence_ms" else "look_away_min_ms"
                self.risk.config["normalization"][risk_key] = value
        return self.settings()

    async def _in_worker(self, function: Callable[..., Any], *args: Any) -> Any:
        """Run blocking OpenCV/MediaPipe work without blocking FastAPI."""
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        self._worker_task = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self._worker_task is task:
                self._worker_task = None

    def _release_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self.camera_status = "OFF"
        self.vision.clear_preview()

    def _open_capture(self) -> cv2.VideoCapture:
        """Prefer DirectShow on Windows; MSMF often conflicts with browsers."""
        backend = os.environ.get("DRIVERGUARD_CAMERA_BACKEND", "auto").lower()
        if sys.platform == "win32" and backend in {"auto", "dshow"}:
            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if capture.isOpened() or backend == "dshow":
                return capture
            capture.release()
        if sys.platform == "win32" and backend == "msmf":
            return cv2.VideoCapture(self.camera_index, cv2.CAP_MSMF)
        return cv2.VideoCapture(self.camera_index)

    def _read_and_process_frame(self) -> VisionResult:
        capture = self._capture
        if capture is None or not capture.isOpened():
            return VisionResult(face_detected=False, face_confidence=0)
        ok, frame = capture.read()
        if not ok or frame is None:
            self._camera_read_failures += 1
            if self._camera_read_failures >= 10:
                capture.release()
                self._capture = None
                self.camera_status = "NO_FRAMES"
                self._camera_retry_at = time.monotonic() + 1.0
            return VisionResult(face_detected=False, face_confidence=0)
        self._camera_read_failures = 0
        self.camera_status = "READY"
        try:
            quality = self.quality.process(frame)
            observation = self.vision.process(frame, quality)
            now = time.monotonic()
            phone_config = self.thresholds.get("phone", {})
            interval_s = float(phone_config.get("detection_interval_ms", 350)) / 1000
            if now - self._last_phone_detection_at >= interval_s:
                self._last_phone_detection_at = now
                try:
                    detected, confidence = self.phone_detector.process(frame)
                except Exception:
                    LOGGER.exception("Phone inference failed; preserving the vision result")
                    detected, confidence = False, 0.0
                if detected:
                    self._phone_hits += 1
                    self._phone_misses = 0
                    self._phone_confidence = confidence
                    if self._phone_hits >= int(phone_config.get("enter_hits", 2)):
                        self._phone_active = True
                else:
                    self._phone_hits = 0
                    self._phone_misses += 1
                    if self._phone_misses >= int(phone_config.get("exit_misses", 3)):
                        self._phone_active = False
                        self._phone_confidence = 0.0
            return observation.model_copy(update={
                "phone_detected": self._phone_active,
                "phone_confidence": self._phone_confidence,
            })
        except Exception:
            LOGGER.exception("CV frame processing failed; emitting UNKNOWN metadata")
            return VisionResult(face_detected=False, face_confidence=0)

    async def _run(self) -> None:
        while True:
            tick = time.perf_counter()
            now = time.monotonic()
            revision = self._state_revision
            if self.mode == "LIVE_CV":
                if self._capture is not None and not self._capture.isOpened() and now >= self._camera_retry_at:
                    await self._in_worker(self._release_capture)
                    if revision != self._state_revision:
                        continue
                if self._capture is None and now >= self._camera_retry_at:
                    self.camera_status = "STARTING"
                    candidate = await self._in_worker(self._open_capture)
                    if revision != self._state_revision or self.mode != "LIVE_CV":
                        candidate.release()
                        continue
                    self._capture = candidate
                    self.camera_status = "READY" if candidate.isOpened() else "UNAVAILABLE"
                    if not candidate.isOpened():
                        self._camera_retry_at = now + 2.0
                observation = await self._in_worker(self._read_and_process_frame)
                # A mode/scenario/reset request may arrive while the worker is
                # reading a frame. Never label that stale frame as new state.
                if revision != self._state_revision or self.mode != "LIVE_CV":
                    continue
            else:
                if self._capture is not None:
                    await self._in_worker(self._release_capture)
                    if revision != self._state_revision:
                        continue
                self.camera_status = "OFF"
                observation = self._simulation_observation(now - self._scenario_started)
            temporal = self.temporal.process(observation)
            risk = self.risk.process(
                temporal=temporal,
                speed_kmh=self.can.speed_kmh,
                continuous_drive_minutes=(now - self._started) / 60,
                fatigue_trend=self.memory.ewma_fatigue,
                confidence=observation.face_confidence,
            )
            memory = self.memory.process(temporal, risk, now)
            active_alert = self.alert.process(risk, now)
            latency = (time.perf_counter() - tick) * 1000
            self._latencies.append(latency); self._frames += 1
            metrics = self.metrics()
            payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "mode": self.mode,
                       "scenario": self.scenario, "speed_kmh": self.can.speed_kmh,
                       "fps": metrics["processed_fps"], "latency_ms": latency,
                       **observation.model_dump(exclude={"timestamp", "face_detected", "face_confidence"}),
                       **temporal.model_dump(), **risk.model_dump(), **memory,
                       "head_pose": {"yaw": observation.yaw, "pitch": observation.pitch, "roll": observation.roll},
                       "active_alert": active_alert.model_dump() if active_alert else None,
                       "phone_detector_status": "READY" if self.phone_detector.available else "UNAVAILABLE",
                       "camera_status": self.camera_status}
            await self.bus.publish(payload)
            self._persist_transition(payload)
            await asyncio.sleep(max(0, 0.05 - (time.perf_counter() - tick)))

    def _simulation_observation(self, elapsed: float) -> VisionResult:
        scenario = self.scenario
        eye, mouth, phone, confidence = "OPEN", "NORMAL", False, .98
        ear = .29 + .012 * math.sin(elapsed * 1.7)
        mar = .28 + .018 * math.sin(elapsed * 1.1)
        yaw = 2.0 * math.sin(elapsed * .7)
        pitch = -1.5 + 1.2 * math.sin(elapsed * .5)
        roll = .8 * math.sin(elapsed * .4)

        if scenario == "BLINK":
            # A natural 200 ms blink every three seconds after a short warm-up.
            phase = elapsed % 3.0
            if 1.0 <= phase < 1.2:
                eye, ear = "CLOSED", .13
        elif scenario == "DROWSY":
            # 800 ms attentive warm-up followed by a 2.8 s closure and recovery.
            phase = elapsed % 5.0
            if .8 <= phase < 3.6:
                eye, ear, pitch = "CLOSED", .11, 10.0 + (phase - .8) * 3.0
            elif 3.6 <= phase < 4.2:
                ear = .22
        elif scenario == "YAWNING":
            # A 1.5 s yawn every four seconds, long enough for TemporalAgent.
            phase = elapsed % 4.0
            if 1.0 <= phase < 2.5:
                mouth, mar = "YAWN", .72 + .04 * math.sin(phase * math.pi)
        elif scenario == "LOOK_AWAY":
            # Turn after 700 ms and remain away long enough to pass persistence.
            if elapsed % 5.0 >= .7 and elapsed % 5.0 < 4.2:
                yaw = 36.0
        elif scenario in {"PHONE_HIGHWAY", "PHONE_PARKED"}:
            # A short clean lead-in proves that one phone frame does not alert.
            phone = elapsed % 5.0 >= .6 and elapsed % 5.0 < 4.4
            if phone:
                yaw, pitch = 12.0, 8.0
        elif scenario == "SUNGLASSES":
            eye, ear, confidence = "UNKNOWN", None, .55

        return VisionResult(
            face_detected=True,
            face_confidence=confidence,
            ear=ear,
            eye_state=eye,
            mar=mar,
            mouth_state=mouth,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            phone_detected=phone,
            phone_confidence=.92 if phone else 0,
        )

    def _persist_transition(self, payload: dict[str, Any]) -> None:
        if self.persist_event is None or payload["risk_level"] == "LOW": return
        key = (payload["risk_level"], payload["primary_cause"])
        if key == self._last_event_key: return
        event = {"timestamp": payload["timestamp"], "event_type": payload["primary_cause"].upper(),
                 "duration_ms": max(payload["eye_closed_duration_ms"], payload["look_away_duration_ms"], payload["phone_duration_ms"]),
                 "speed_kmh": payload["speed_kmh"], "risk_score": payload["risk_score"],
                 "risk_level": payload["risk_level"], "scenario": payload["scenario"]}
        self.persist_event(event); self._last_event_key = key
