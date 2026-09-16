from __future__ import annotations

from collections.abc import Callable
from typing import Any


class TelemetryAgent:
    """Forwards metadata events; its callback may persist them without image access."""

    def __init__(self, persist: Callable[[dict[str, Any]], None]) -> None:
        self.persist = persist

    async def start(self) -> None: pass
    async def stop(self) -> None: pass
    def process(self, event: dict[str, Any]) -> None: self.persist(event)

