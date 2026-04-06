import argparse
import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI


PROJECT_ROOT = Path.cwd().resolve()


def _resolve_path(relative_path: str) -> Path:
    candidate = (PROJECT_ROOT / relative_path).resolve()
    if not str(candidate).startswith(str(PROJECT_ROOT)):
        raise ValueError("Path must stay inside the current project directory.")
    return candidate


def list_project_files() -> str:
    """List files in the current project directory."""
    entries = sorted(path.relative_to(PROJECT_ROOT) for path in PROJECT_ROOT.rglob("*"))
    if not entries:
        return "The project directory is empty."
    return "\n".join(str(entry) for entry in entries[:200])


def read_project_file(relative_path: str) -> str:
    """Read a UTF-8 text file from the current project directory."""
    path = _resolve_path(relative_path)
    if not path.exists():
        return f"File not found: {relative_path}"
    if path.is_dir():
        return f"Path is a directory, not a file: {relative_path}"
    return path.read_text(encoding="utf-8")[:4000]


def current_time_utc() -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def build_agent() -> FunctionAgent:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your shell or a .env file.")

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    llm = OpenAI(model=model, api_key=api_key)

    return FunctionAgent(
        name="LocalProjectAgent",
        description="A minimal local-first assistant for inspecting the current project.",
        system_prompt=(
            "You are a helpful coding assistant running inside a local project. "
            "Use tools when they help. Keep answers concise and mention tool use when relevant."
        ),
        tools=[list_project_files, read_project_file, current_time_utc],
        llm=llm,
        verbose=False,
    )


async def ask_once(agent: FunctionAgent, ctx: Context, user_msg: str) -> None:
    handler = agent.run(user_msg=user_msg, ctx=ctx)
    response = await handler
    print(response)


async def chat_loop() -> None:
    agent = build_agent()
    ctx = Context(agent)

    print("Local LlamaIndex agent ready. Type 'exit' or 'quit' to stop.")
    while True:
        user_msg = input("\nYou> ").strip()
        if user_msg.lower() in {"exit", "quit"}:
            print("Bye.")
            return
        if not user_msg:
            continue

        handler = agent.run(user_msg=user_msg, ctx=ctx)
        response = await handler
        print(f"\nAgent> {response}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a minimal local LlamaIndex agent.")
    parser.add_argument("--prompt", help="Run a single prompt and exit.")
    args = parser.parse_args()

    if args.prompt:
        agent = build_agent()
        ctx = Context(agent)
        asyncio.run(ask_once(agent, ctx, args.prompt))
        return

    asyncio.run(chat_loop())
