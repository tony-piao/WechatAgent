from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventType(str, Enum):
    THINKING = "thinking"
    VISION = "vision"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    MESSAGE = "message"
    STATUS = "status"
    ERROR = "error"


@dataclass
class AgentEvent:
    type: EventType
    data: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    run_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "data": self.data,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
        }

    def to_sse(self) -> str:
        return f"data: {json.dumps(self.to_dict(), ensure_ascii=False)}\n\n"


class EventEmitter:
    """线程安全的同步事件发射器，供 RPA / Agent 回调。"""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self._events: list[AgentEvent] = []
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def emit(self, event_type: EventType, data: dict[str, Any]) -> AgentEvent:
        event = AgentEvent(type=event_type, data=data, run_id=self.run_id)
        self._events.append(event)
        return event

    def thinking(self, content: str) -> AgentEvent:
        return self.emit(EventType.THINKING, {"content": content})

    def vision(
        self,
        *,
        stage: str,
        target: str,
        confidence: float | None = None,
        summary: str = "",
        raw: dict[str, Any] | None = None,
    ) -> AgentEvent:
        payload: dict[str, Any] = {
            "stage": stage,
            "target": target,
            "summary": summary,
        }
        if confidence is not None:
            payload["confidence"] = confidence
        if raw is not None:
            payload["raw"] = raw
        return self.emit(EventType.VISION, payload)

    def tool_call(self, name: str, args: dict[str, Any]) -> AgentEvent:
        return self.emit(EventType.TOOL_CALL, {"name": name, "args": args})

    def tool_result(self, name: str, result: str, success: bool = True) -> AgentEvent:
        return self.emit(
            EventType.TOOL_RESULT,
            {"name": name, "result": result, "success": success},
        )

    def message(self, content: str) -> AgentEvent:
        return self.emit(EventType.MESSAGE, {"content": content})

    def status(self, phase: str, detail: str = "") -> AgentEvent:
        return self.emit(EventType.STATUS, {"phase": phase, "detail": detail})

    def error(self, message: str, retryable: bool = False) -> AgentEvent:
        return self.emit(EventType.ERROR, {"message": message, "retryable": retryable})

    def drain(self, offset: int = 0) -> list[AgentEvent]:
        return self._events[offset:]

    def close(self) -> None:
        self._closed = True


@dataclass
class RunRecord:
    run_id: str
    emitter: EventEmitter
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    request: dict[str, Any] = field(default_factory=dict)
    result: str | None = None


class RunStore:
    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}

    def create(self, request: dict[str, Any]) -> RunRecord:
        run_id = str(uuid.uuid4())
        record = RunRecord(run_id=run_id, emitter=EventEmitter(run_id), request=request)
        self._runs[run_id] = record
        return record

    def get(self, run_id: str) -> RunRecord | None:
        return self._runs.get(run_id)

    def finish(self, run_id: str, *, status: str, result: str | None = None) -> None:
        record = self._runs.get(run_id)
        if record is None:
            return
        record.status = status
        record.result = result
        record.finished_at = time.time()
        record.emitter.close()


run_store = RunStore()
