from __future__ import annotations

import asyncio
import json
import uuid
from typing import AsyncIterator

import httpx

from . import config, tools
from .backend import runtime

PENDING_APPROVALS: dict[str, asyncio.Future] = {}

AGENT_SYSTEM = """You are Basalt Agent, a local workspace assistant.
Workspace root: {workspace}

Use the provided tools for filesystem and command work. Do not claim to have
inspected a file unless a tool returned its contents. Prefer a tool over guessing.
Write files or run commands only when the task needs it; those calls require the
user's approval. When you have enough information, answer in the user's language,
concisely, and mention the files you used."""


def _schema(properties: dict[str, str], required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": "string", "description": desc} for name, desc in properties.items()},
        "required": required or [],
        "additionalProperties": False,
    }


def _openai_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": tools.TOOL_SPECS["list_files"]["description"],
                "parameters": _schema(
                    {
                        "path": "relative path, default .",
                        "depth": "1-4, default 2",
                    }
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": tools.TOOL_SPECS["read_file"]["description"],
                "parameters": _schema(
                    {
                        "path": "relative path",
                        "start": "first line, default 1",
                        "end": "last line, default 200",
                    },
                    ["path"],
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_text",
                "description": tools.TOOL_SPECS["search_text"]["description"],
                "parameters": _schema(
                    {"query": "case-insensitive text", "path": "relative root, default ."},
                    ["query"],
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": tools.TOOL_SPECS["write_file"]["description"],
                "parameters": _schema(
                    {"path": "relative path", "content": "full file content"},
                    ["path", "content"],
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": tools.TOOL_SPECS["run_command"]["description"],
                "parameters": _schema(
                    {"command": "shell command", "timeout": "seconds, max 120"},
                    ["command"],
                ),
            },
        },
    ]


def resolve_approval(approval_id: str, approved: bool) -> bool:
    future = PENDING_APPROVALS.get(approval_id)
    if not future or future.done():
        return False
    future.set_result(bool(approved))
    return True


async def _complete(
    messages: list[dict], max_tokens: int = 1400, force_tool: bool = False
) -> dict:
    if not runtime.model_name:
        raise RuntimeError("no model is loaded")
    body = {
        "model": runtime.model_name,
        "messages": messages,
        "tools": _openai_tools(),
        "tool_choice": "required" if force_tool else "auto",
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with httpx.AsyncClient(timeout=None) as client:
        response = await client.post(f"{runtime.base_url}/v1/chat/completions", json=body)
        response.raise_for_status()
        return response.json()


def event_approval(approval_id: str, name: str, arguments: dict, spec: dict) -> dict:
    return {
        "event": "approval",
        "data": {
            "id": approval_id,
            "tool": name,
            "arguments": arguments,
            "description": spec["description"],
        },
    }


async def run_agent(
    messages: list[dict],
    *,
    system_prompt: str = "",
    max_steps: int = 6,
) -> AsyncIterator[dict]:
    system = AGENT_SYSTEM.format(workspace=config.WORKSPACE)
    if system_prompt.strip():
        system += "\n\nUser preferences:\n" + system_prompt.strip()

    history = [{"role": "system", "content": system}]
    history += [m for m in messages if m.get("role") != "system"]

    total_tokens = 0
    for step in range(1, max_steps + 1):
        try:
            payload = await _complete(history, force_tool=(step == 1))
        except Exception as exc:  # noqa: BLE001
            yield {"event": "error", "data": {"message": f"agent backend error: {exc}"}}
            return

        usage = payload.get("usage") or {}
        total_tokens += usage.get("completion_tokens", 0)
        message = (payload.get("choices") or [{}])[0].get("message") or {}
        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            if content:
                yield {"event": "content", "data": {"text": content}}
            yield {
                "event": "usage",
                "data": {
                    "completion_tokens": total_tokens,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "steps": step,
                },
            }
            return

        if content:
            yield {"event": "content", "data": {"text": content}}
        history.append(
            {"role": "assistant", "content": content or None, "tool_calls": tool_calls}
        )
        for call in tool_calls:
            function = call.get("function") or {}
            name = function.get("name") or "unknown"
            raw_args = function.get("arguments") or "{}"
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                arguments = {}
            call_id = call.get("id") or str(uuid.uuid4())
            yield {
                "event": "tool_call",
                "data": {"id": call_id, "name": name, "arguments": arguments},
            }

            spec = tools.TOOL_SPECS.get(name)
            if spec and spec.get("approval"):
                approval_id = str(uuid.uuid4())
                future = asyncio.get_running_loop().create_future()
                PENDING_APPROVALS[approval_id] = future
                yield event_approval(approval_id, name, arguments, spec)
                try:
                    approved = await asyncio.wait_for(future, timeout=300)
                except asyncio.TimeoutError:
                    approved = False
                finally:
                    PENDING_APPROVALS.pop(approval_id, None)
                if not approved:
                    result = "user denied this tool call"
                else:
                    try:
                        result = await tools.execute(name, arguments)
                    except Exception as exc:  # noqa: BLE001
                        result = f"tool error: {exc}"
            else:
                try:
                    result = await tools.execute(name, arguments)
                except Exception as exc:  # noqa: BLE001
                    result = f"tool error: {exc}"

            result = result[:20000]
            yield {
                "event": "tool_result",
                "data": {"name": name, "output": result, "step": step},
            }
            history.append(
                {"role": "tool", "tool_call_id": call_id, "name": name, "content": result}
            )

    yield {
        "event": "content",
        "data": {"text": "Agent reached the tool-call limit. Please refine the request."},
    }
    yield {"event": "usage", "data": {"completion_tokens": total_tokens, "steps": max_steps}}