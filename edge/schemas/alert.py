from typing import Literal

from pydantic import BaseModel


class AlertEvent(BaseModel):
    alert_id: str
    timestamp: str
    level: Literal["MEDIUM", "HIGH", "CRITICAL"]
    message: str
    sound: bool
    vibration: bool
    acknowledged: bool = False

