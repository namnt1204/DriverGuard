from __future__ import annotations


class CANSimulator:
    PRESETS = {"PARKED": 0.0, "CITY": 40.0, "HIGHWAY": 80.0}

    def __init__(self, speed_kmh: float = 50.0) -> None:
        self.speed_kmh = speed_kmh

    def set_speed(self, speed_kmh: float) -> float:
        self.speed_kmh = min(max(float(speed_kmh), 0), 120)
        return self.speed_kmh

    def set_preset(self, preset: str) -> float:
        return self.set_speed(self.PRESETS[preset])

