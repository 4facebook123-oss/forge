from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: str


class CallResult(BaseModel):
    model: str
    response: str
    timestamp: datetime = Field(default_factory=datetime.now)
    cost_usd: float | None = None
    usage: dict[str, Any] | None = None
    task_type: str = "general"


class MemoryEntry(BaseModel):
    key: str
    value: str
    created_at: datetime = Field(default_factory=datetime.now)
    tags: list[str] = Field(default_factory=list)
