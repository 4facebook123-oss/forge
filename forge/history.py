import json
from pathlib import Path

from forge.models import Message


class ConversationHistory:
    """In-memory conversation history with optional JSON persistence."""

    def __init__(self, session_id: str = "default", persist_path: Path | None = None):
        self.session_id = session_id
        self.persist_path = persist_path
        self.messages: list[Message] = []
        if persist_path and persist_path.exists():
            self._load()

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role=role, content=content))
        self._save()

    def extend(self, messages: list[dict[str, str]]) -> None:
        for message in messages:
            self.add(message["role"], message["content"])

    def as_litellm_messages(self) -> list[dict[str, str]]:
        return [message.model_dump() for message in self.messages]

    def clear(self) -> None:
        self.messages.clear()
        self._save()

    def _load(self) -> None:
        if not self.persist_path:
            return
        data = json.loads(self.persist_path.read_text(encoding="utf-8"))
        self.messages = [Message(**item) for item in data.get("messages", [])]

    def _save(self) -> None:
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_id": self.session_id,
            "messages": [message.model_dump(mode="json") for message in self.messages],
        }
        self.persist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
