"""Chooses the AI provider and sends chat requests to it.

Providers:
- "openai":      OpenAI GPT + OpenAI embeddings (needs OPENAI_API_KEY).
- "claude_code": demo mode. Answers come from Claude through the locally installed
                 Claude Code CLI (your own login); embeddings run locally.
LLM_PROVIDER=auto (default) uses OpenAI when a key is set, otherwise Claude Code if found.
"""

import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def find_claude_cli() -> str | None:
    """Locate the Claude Code executable: CLAUDE_CODE_PATH, PATH, or the VS Code extension."""
    if os.getenv("CLAUDE_CODE_PATH"):
        return os.getenv("CLAUDE_CODE_PATH")
    if found := shutil.which("claude"):
        return found
    ext_dir = Path.home() / ".vscode" / "extensions"
    candidates = list(ext_dir.glob("anthropic.claude-code-*/resources/native-binary/claude*"))

    def version(p: Path) -> tuple:
        m = re.search(r"claude-code-(\d+)\.(\d+)\.(\d+)", str(p))
        return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)

    candidates = [c for c in candidates if c.is_file()]
    return str(max(candidates, key=version)) if candidates else None


def get_provider() -> str:
    """Return "openai", "claude_code" or "none" (nothing available)."""
    provider = os.getenv("LLM_PROVIDER", "auto").lower()
    if provider != "auto":
        return provider
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key and not key.startswith("your-"):  # ignore the .env.example placeholder
        return "openai"
    return "claude_code" if find_claude_cli() else "none"


def _chat_openai(system: str, user: str) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=os.getenv("CHAT_MODEL", "gpt-4o-mini"), temperature=0)
    return llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content


def _chat_claude_code(system: str, user: str) -> str:
    cli = find_claude_cli()
    if not cli:
        raise RuntimeError("Claude Code CLI not found. Set CLAUDE_CODE_PATH in .env.")
    cmd = [
        cli, "-p",
        "--system-prompt", system,
        "--tools", "",             # plain text answer, no file/shell access
        "--strict-mcp-config",     # no MCP servers
        "--no-session-persistence",
        "--model", os.getenv("CLAUDE_MODEL", "haiku"),
        "--output-format", "text",
    ]
    # Run from a neutral folder so no project instructions are picked up.
    result = subprocess.run(
        cmd, input=user, capture_output=True, text=True, encoding="utf-8",
        cwd=tempfile.gettempdir(), timeout=180,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Claude Code failed: {(result.stderr or result.stdout).strip()[:500]}")
    return result.stdout


def chat(system: str, user: str) -> str:
    provider = get_provider()
    if provider == "openai":
        return _chat_openai(system, user).strip()
    if provider == "claude_code":
        return _chat_claude_code(system, user).strip()
    raise RuntimeError("No AI provider configured. Add OPENAI_API_KEY to .env.")
