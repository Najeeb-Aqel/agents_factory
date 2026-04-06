# Minimal Local LlamaIndex Agent

This project uses `uv` and the LlamaIndex Python SDK to run a small local CLI agent.

## Setup

```bash
~/.local/bin/uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`.

## Run

```bash
~/.local/bin/uv run main
```

The agent includes a few simple tools:

- list files in the current project
- read a text file from the current project
- return the current UTC time

The conversation keeps state for the lifetime of the CLI session.
