from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .agent import PENDING_APPROVALS, resolve_approval, run_agent
from .backend import runtime


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    await runtime.stop()


app = FastAPI(title="Basalt Studio", version="0.1.0", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str | None = None
    agent: bool = False
    thinking: bool = False
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(1200, ge=32, le=8192)
    system: str = ""


class ApprovalRequest(BaseModel):
    approved: bool


@app.get("/api/health")
async def health():
    return {"ok": True, "name": "basalt-studio", "version": "0.1.0"}


@app.get("/api/models")
async def models():
    items = []
    for model in config.MODELS:
        item = dict(model)
        item["exists"] = Path(model["path"]).exists()
        items.append(item)
    return {"models": items, "default": config.DEFAULT_MODEL}


@app.get("/api/status")
async def status():
    return {"runtime": runtime.status(), "workspace": str(config.WORKSPACE)}


@app.post("/api/models/{model_id}/load")
async def load_model(model_id: str):
    try:
        config.model_by_id(model_id)
    except KeyError:
        raise HTTPException(404, "unknown model") from None
    runtime.start_background(model_id)
    return {"runtime": runtime.status()}


@app.post("/api/runtime/stop")
async def stop_runtime():
    await runtime.stop()
    return {"runtime": runtime.status()}


@app.post("/api/approvals/{approval_id}")
async def approval(approval_id: str, body: ApprovalRequest):
    if not resolve_approval(approval_id, body.approved):
        raise HTTPException(404, "approval is not pending")
    return {"ok": True}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    model_id = req.model or runtime.model_id or config.DEFAULT_MODEL
    try:
        model = config.model_by_id(model_id)
    except KeyError:
        raise HTTPException(404, "unknown model") from None

    async def events():
        if runtime.model_id != model_id or runtime.phase != "ready":
            yield sse("status", {"phase": "loading", "model": model["short"]})
            try:
                await runtime.ensure(model_id)
            except Exception as exc:  # noqa: BLE001
                yield sse("error", {"message": str(exc)})
                return
        yield sse("meta", {"model": model_id, "model_name": runtime.model_name, "agent": req.agent})
        if req.agent:
            async for item in run_agent(
                [m.model_dump() for m in req.messages],
                system_prompt=req.system,
            ):
                yield sse(item["event"], item["data"])
            yield sse("done", {"agent": True})
            return

        system = req.system.strip() or config.DEFAULT_SYSTEM_PROMPT
        messages = [{"role": "system", "content": system}]
        messages += [m.model_dump() for m in req.messages if m.role != "system"]
        body = {
            "model": runtime.model_name,
            "messages": messages,
            "temperature": req.temperature,
            "top_p": 0.9,
            "max_tokens": req.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": "high" if req.thinking else "none",
            "chat_template_kwargs": {"enable_thinking": req.thinking},
        }

        usage = {}
        tokens = 0
        started = time.time()
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", f"{runtime.base_url}/v1/chat/completions", json=body
                ) as response:
                    if response.status_code != 200:
                        detail = (await response.aread()).decode("utf-8", "replace")
                        yield sse("error", {"message": f"backend HTTP {response.status_code}: {detail[:800]}"})
                        return
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("usage"):
                            usage = obj["usage"]
                        for choice in obj.get("choices") or []:
                            delta = choice.get("delta") or {}
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            content = delta.get("content")
                            if reasoning:
                                tokens += 1
                                yield sse("reasoning", {"text": reasoning})
                            if content:
                                tokens += 1
                                yield sse("content", {"text": content})
        except Exception as exc:  # noqa: BLE001
            yield sse("error", {"message": f"stream failed: {exc}"})
            return

        if not usage:
            usage = {"completion_tokens": tokens}
        usage["elapsed_s"] = round(time.time() - started, 3)
        yield sse("usage", usage)
        yield sse("done", {"agent": False})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


app.mount("/", StaticFiles(directory=str(config.WEB_DIR), html=True), name="web")


def main() -> None:
    print(f"Basalt Studio → http://{config.STUDIO_HOST}:{config.STUDIO_PORT}")
    print(f"workspace: {config.WORKSPACE}")
    print(f"models: {config.MODEL_ROOT}")
    uvicorn.run(app, host=config.STUDIO_HOST, port=config.STUDIO_PORT, log_level="info")


if __name__ == "__main__":
    main()