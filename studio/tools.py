from __future__ import annotations

import asyncio
import os
from pathlib import Path

from . import config

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "build", ".build", "dist", "target",
    ".venv", "venv", "__pycache__", "models", "engines", ".basalt", "DerivedData",
}
MAX_FILE_BYTES = 256 * 1024
MAX_OUTPUT = 20000


def _safe(path: str | None) -> Path:
    raw = Path(path or ".")
    target = (config.WORKSPACE / raw).resolve() if not raw.is_absolute() else raw.resolve()
    if target != config.WORKSPACE and not target.is_relative_to(config.WORKSPACE):
        raise ValueError(f"path escapes workspace: {path}")
    return target


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(config.WORKSPACE))
    except ValueError:
        return str(path)


def list_files(path: str = ".", depth: int = 2) -> str:
    root = _safe(path)
    if not root.exists():
        return f"not found: {path}"
    if root.is_file():
        return f"file {_rel(root)} ({root.stat().st_size} bytes)"
    depth = max(1, min(int(depth), 4))
    lines: list[str] = []
    base_depth = len(root.parts)

    def walk(directory: Path, remaining: int) -> None:
        if remaining <= 0 or len(lines) >= 300:
            return
        try:
            entries = sorted(os.scandir(directory), key=lambda e: (not e.is_dir(), e.name.lower()))
        except OSError as exc:
            lines.append(f"[error] {_rel(directory)}: {exc}")
            return
        for entry in entries:
            if len(lines) >= 300:
                break
            if entry.name.startswith(".") or entry.name in SKIP_DIRS:
                continue
            entry_path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                lines.append(f"{_rel(entry_path)}/")
                walk(entry_path, remaining - 1)
            else:
                try:
                    size = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    size = 0
                lines.append(f"{_rel(entry_path)}  {size} B")

    walk(root, depth)
    if not lines:
        return "(empty)"
    if len(lines) >= 300:
        lines.append("... truncated (300 entries)")
    return "\n".join(lines)


def read_file(path: str, start: int = 1, end: int = 200) -> str:
    target = _safe(path)
    if not target.is_file():
        return f"not a file: {path}"
    size = target.stat().st_size
    if size > MAX_FILE_BYTES:
        return f"file too large: {size} bytes (limit {MAX_FILE_BYTES})"
    data = target.read_bytes()
    if b"\x00" in data:
        return "binary file; not shown"
    text = data.decode("utf-8", "replace")
    lines = text.splitlines()
    start = max(1, int(start))
    end = min(len(lines), max(start, int(end)))
    body = "\n".join(f"{i:>4}  {lines[i-1]}" for i in range(start, end + 1))
    if end < len(lines):
        body += f"\n... {len(lines) - end} more lines"
    return body or "(empty file)"


def search_text(query: str, path: str = ".") -> str:
    root = _safe(path)
    if not query.strip():
        return "empty query"
    needle = query.lower()
    hits: list[str] = []
    checked = 0
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS]
        for filename in filenames:
            if filename.startswith("."):
                continue
            candidate = Path(directory) / filename
            try:
                if candidate.stat().st_size > MAX_FILE_BYTES:
                    continue
                data = candidate.read_bytes()
            except OSError:
                continue
            checked += 1
            if b"\x00" in data:
                continue
            text = data.decode("utf-8", "replace")
            for number, line in enumerate(text.splitlines(), 1):
                if needle in line.lower():
                    hits.append(f"{_rel(candidate)}:{number}: {line.strip()[:240]}")
                    if len(hits) >= 60:
                        return "\n".join(hits) + "\n... truncated"
    if not hits:
        return f"no matches (checked {checked} files)"
    return "\n".join(hits)


def write_file(path: str, content: str) -> str:
    target = _safe(path)
    if len(content.encode()) > MAX_FILE_BYTES:
        return f"content too large (limit {MAX_FILE_BYTES} bytes)"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return f"wrote {_rel(target)} ({len(content.encode())} bytes)"


async def run_command(command: str, timeout: int = 30) -> str:
    if not command.strip():
        return "empty command"
    timeout = max(1, min(int(timeout), 120))
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(config.WORKSPACE),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except (ProcessLookupError, PermissionError):
            pass
        await proc.wait()
        return f"command timed out after {timeout}s"
    text = output.decode("utf-8", "replace")
    if len(text) > MAX_OUTPUT:
        text = text[:MAX_OUTPUT] + "\n... truncated"
    return f"exit {proc.returncode}\n{text}"


TOOL_SPECS = {
    "list_files": {
        "description": "List files under the workspace.",
        "args": {"path": "relative path, default .", "depth": "1-4, default 2"},
        "approval": False,
    },
    "read_file": {
        "description": "Read a UTF-8 text file inside the workspace.",
        "args": {"path": "relative path", "start": "first line, default 1", "end": "last line, default 200"},
        "approval": False,
    },
    "search_text": {
        "description": "Search text files in the workspace.",
        "args": {"query": "case-insensitive text", "path": "relative root, default ."},
        "approval": False,
    },
    "write_file": {
        "description": "Create or overwrite a file inside the workspace.",
        "args": {"path": "relative path", "content": "full file content"},
        "approval": True,
    },
    "run_command": {
        "description": "Run a shell command in the workspace.",
        "args": {"command": "shell command", "timeout": "seconds, max 120"},
        "approval": True,
    },
}


async def execute(name: str, arguments: dict) -> str:
    if name == "list_files":
        return list_files(arguments.get("path", "."), arguments.get("depth", 2))
    if name == "read_file":
        return read_file(
            arguments.get("path", ""),
            arguments.get("start", 1),
            arguments.get("end", 200),
        )
    if name == "search_text":
        return search_text(arguments.get("query", ""), arguments.get("path", "."))
    if name == "write_file":
        return write_file(arguments.get("path", ""), arguments.get("content", ""))
    if name == "run_command":
        return await run_command(arguments.get("command", ""), arguments.get("timeout", 30))
    return f"unknown tool: {name}"