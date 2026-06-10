# Forge

Multi-model LLM router using LiteLLM. Routes coding/debug tasks to xAI Grok and general tasks to Gemini.

## Setup

```bash
uv sync
cp .env.example .env   # then add your API keys
```

## Usage

```bash
uv run python main.py "Explain how to build a desktop vision agent" --task-type coding
uv run python main.py "Summarize this idea" --compare
uv run python main.py "What do I prefer?" --remember preference "dark mode UI"
```

## Environment

- `GEMINI_API_KEY` — Google Gemini API key
- `XAI_API_KEY` — xAI API key
