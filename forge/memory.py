import json
from pathlib import Path

from forge.models import MemoryEntry


class MemoryStore:
    """Simple JSON-backed key/value memory for agent context."""

    def __init__(self, path: Path | None = None):
        self.path = path or Path("data/memory.json")
        self.entries: dict[str, MemoryEntry] = {}
        self._load()

    def set(self, key: str, value: str, tags: list[str] | None = None) -> MemoryEntry:
        entry = MemoryEntry(key=key, value=value, tags=tags or [])
        self.entries[key] = entry
        self._save()
        return entry

    def get(self, key: str) -> MemoryEntry | None:
        return self.entries.get(key)

    def delete(self, key: str) -> None:
        self.entries.pop(key, None)
        self._save()

    def search(self, query: str) -> list[MemoryEntry]:
        query_lower = query.lower()
        return [
            entry
            for entry in self.entries.values()
            if query_lower in entry.key.lower() or query_lower in entry.value.lower()
        ]

    def as_context_block(self) -> str:
        if not self.entries:
            return ""
        lines = ["Known context:"]
        for entry in self.entries.values():
            lines.append(f"- {entry.key}: {entry.value}")
        return "\n".join(lines)

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries = {key: MemoryEntry(**value) for key, value in data.items()}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {key: entry.model_dump(mode="json") for key, entry in self.entries.items()}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
