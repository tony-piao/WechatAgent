from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from wechat_agent.agent import WeChatAgent
from wechat_agent.config import get_settings
from wechat_agent.events import run_store

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="WeChat Desktop Agent",
    description="LangChain + Kimi Vision 微信桌面 Agent API",
    version="0.1.0",
)


class CreateRunRequest(BaseModel):
    message: str = Field(description="自然语言任务描述，Agent 将自行选择工具")
    contact: str | None = Field(default=None, description="可选，预置联系人上下文")
    file_paths: list[str] | None = Field(default=None, description="可选，预置文件路径")


class CreateRunResponse(BaseModel):
    run_id: str
    status: str


def _compose_prompt(request: CreateRunRequest) -> str:
    parts = [request.message.strip()]
    if request.contact:
        parts.append(f"目标联系人: {request.contact}")
    if request.file_paths:
        parts.append("相关文件: " + ", ".join(request.file_paths))
    return "\n".join(parts)


def _execute_run(run_id: str, prompt: str) -> None:
    record = run_store.get(run_id)
    if record is None:
        return
    emitter = record.emitter
    try:
        agent = WeChatAgent()
        result = agent.run(prompt, emitter)
        run_store.finish(run_id, status="completed", result=result)
    except Exception as exc:
        logger.exception("Run %s failed: %s", run_id, exc)
        run_store.finish(run_id, status="failed", result=str(exc))


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/kimi")
async def health_kimi() -> dict[str, str]:
    settings = get_settings()
    if not settings.kimi_api_key:
        raise HTTPException(status_code=500, detail="KIMI_API_KEY 未配置")
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.kimi_api_key, base_url=settings.kimi_base_url)
        models = client.models.list()
        count = len(models.data) if models.data else 0
        return {"status": "ok", "base_url": settings.kimi_base_url, "models": str(count)}
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Kimi 认证失败: {exc}. "
                "国内 Key 请用 https://api.moonshot.cn/v1，"
                "国际 Key 请用 https://api.moonshot.ai/v1"
            ),
        ) from exc


@app.post("/api/agent/runs", response_model=CreateRunResponse)
async def create_run(request: CreateRunRequest) -> CreateRunResponse:
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="message 不能为空")

    settings = get_settings()
    if not settings.kimi_api_key:
        raise HTTPException(status_code=500, detail="KIMI_API_KEY 未配置")

    record = run_store.create(request.model_dump())
    prompt = _compose_prompt(request)

    thread = threading.Thread(target=_execute_run, args=(record.run_id, prompt), daemon=True)
    thread.start()

    return CreateRunResponse(run_id=record.run_id, status="running")


@app.get("/api/agent/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    record = run_store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="run_id 不存在")
    return {
        "run_id": record.run_id,
        "status": record.status,
        "created_at": record.created_at,
        "finished_at": record.finished_at,
        "request": record.request,
        "result": record.result,
        "event_count": len(record.emitter.drain()),
    }


@app.get("/api/agent/runs/{run_id}/events")
async def stream_events(run_id: str) -> StreamingResponse:
    record = run_store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="run_id 不存在")

    async def event_generator():
        offset = 0
        while True:
            events = record.emitter.drain(offset)
            for event in events:
                yield event.to_sse()
                offset += 1
            if record.emitter.closed and offset >= len(record.emitter.drain()):
                break
            await asyncio.sleep(0.3)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
