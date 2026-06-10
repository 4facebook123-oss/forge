import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from litellm import completion, completion_cost

from forge.history import ConversationHistory
from forge.memory import MemoryStore
from forge.models import CallResult

load_dotenv()

CODING_TASK_TYPES = {"coding", "debug", "tool_use"}
XAI_MODEL = "xai/grok-4.3"
GEMINI_MODEL = "gemini/gemini-2.5-pro"


def select_model(task_type: str) -> str:
    if task_type in CODING_TASK_TYPES:
        return XAI_MODEL
    return GEMINI_MODEL


def api_key_for_model(model: str) -> str | None:
    if "xai" in model:
        return os.getenv("XAI_API_KEY")
    return os.getenv("GEMINI_API_KEY")


def extract_usage(response) -> dict | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if isinstance(usage, dict):
        return usage
    return dict(usage)


def route_and_call(
    prompt: str,
    task_type: str = "general",
    history: ConversationHistory | None = None,
    memory: MemoryStore | None = None,
) -> CallResult:
    model = select_model(task_type)
    messages: list[dict[str, str]] = []

    if memory:
        context = memory.as_context_block()
        if context:
            messages.append({"role": "system", "content": context})

    if history:
        messages.extend(history.as_litellm_messages())

    messages.append({"role": "user", "content": prompt})

    response = completion(
        model=model,
        messages=messages,
        api_key=api_key_for_model(model),
    )

    content = response.choices[0].message.content or ""
    cost_usd = None
    try:
        cost_usd = completion_cost(completion_response=response)
    except Exception:
        pass

    if history:
        history.add("user", prompt)
        history.add("assistant", content)

    return CallResult(
        model=model,
        response=content,
        timestamp=datetime.now(),
        cost_usd=cost_usd,
        usage=extract_usage(response),
        task_type=task_type,
    )


def compare_models(
    prompt: str,
    task_types: list[str] | None = None,
    models: list[str] | None = None,
) -> list[CallResult]:
    """Run the same prompt against multiple models in parallel."""
    targets = models or [select_model(task_type) for task_type in (task_types or ["general", "coding"])]
    unique_models = list(dict.fromkeys(targets))
    results: list[CallResult] = []

    def call_model(model: str) -> CallResult:
        response = completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            api_key=api_key_for_model(model),
        )
        content = response.choices[0].message.content or ""
        cost_usd = None
        try:
            cost_usd = completion_cost(completion_response=response)
        except Exception:
            pass
        return CallResult(
            model=model,
            response=content,
            timestamp=datetime.now(),
            cost_usd=cost_usd,
            usage=extract_usage(response),
            task_type="comparison",
        )

    with ThreadPoolExecutor(max_workers=len(unique_models)) as executor:
        futures = {executor.submit(call_model, model): model for model in unique_models}
        for future in as_completed(futures):
            results.append(future.result())

    return sorted(results, key=lambda item: item.model)


class ForgeRouter:
    """Stateful router with conversation history and memory."""

    def __init__(
        self,
        session_id: str = "default",
        history_path: str | None = "data/history.json",
        memory_path: str | None = "data/memory.json",
    ):
        self.history = ConversationHistory(
            session_id=session_id,
            persist_path=Path(history_path) if history_path else None,
        )
        self.memory = MemoryStore(path=Path(memory_path) if memory_path else None)

    def call(self, prompt: str, task_type: str = "general") -> CallResult:
        return route_and_call(
            prompt=prompt,
            task_type=task_type,
            history=self.history,
            memory=self.memory,
        )

    def remember(self, key: str, value: str, tags: list[str] | None = None) -> None:
        self.memory.set(key, value, tags)

    def compare(self, prompt: str, models: list[str] | None = None) -> list[CallResult]:
        return compare_models(prompt, models=models)
