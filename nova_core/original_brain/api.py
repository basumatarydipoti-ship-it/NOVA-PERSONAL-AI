"""FastAPI service for NOVA's independent research inference engine.

Set NOVA_BRAIN_CHECKPOINT to a trained checkpoint path. Set
NOVA_BRAIN_API_TOKEN before exposing the service beyond localhost.
"""
from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .assistant import CognitiveAssistant
from .context import ContextMessage
from .inference import InferenceEngine
from .runtime import CognitiveRuntime


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=16000)
    max_new_tokens: int = Field(default=80, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    top_k: int = Field(default=40, ge=0, le=260)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=2.0)


class HistoryMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant|system)$")
    content: str = Field(min_length=1, max_length=6000)


class AssistRequest(GenerateRequest):
    history: list[HistoryMessage] = Field(default_factory=list, max_length=30)


def create_app(
    checkpoint_path: str | Path | None = None,
    *,
    device: str | None = None,
    api_token: str | None = None,
    cognitive_runtime: CognitiveRuntime | None = None,
) -> FastAPI:
    """Create an app; model loading occurs during startup, not module import."""
    configured_checkpoint = checkpoint_path or os.getenv("NOVA_BRAIN_CHECKPOINT")
    configured_device = device or os.getenv("NOVA_BRAIN_DEVICE", "cpu")
    configured_token = api_token if api_token is not None else os.getenv("NOVA_BRAIN_API_TOKEN")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = None
        app.state.assistant = None
        app.state.load_error = None
        if configured_checkpoint:
            try:
                app.state.engine = InferenceEngine(configured_checkpoint, device=configured_device)
                app.state.assistant = CognitiveAssistant(
                    app.state.engine, cognitive_runtime or CognitiveRuntime()
                )
            except Exception as exc:
                app.state.load_error = type(exc).__name__
        else:
            app.state.load_error = "checkpoint_not_configured"
        yield
        app.state.engine = None
        app.state.assistant = None

    app = FastAPI(
        title="NOVA Original Brain API",
        version="0.1.0",
        description="Independent checkpoint-backed inference API for NOVA's research brain.",
        lifespan=lifespan,
    )

    def authorize(authorization: str | None) -> None:
        if configured_token:
            expected = "Bearer " + configured_token
            if not authorization or not hmac.compare_digest(authorization, expected):
                raise HTTPException(status_code=401, detail="unauthorized")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        engine = getattr(app.state, "engine", None)
        if engine is None:
            return {
                "status": "not_ready",
                "model_loaded": False,
                "reason": getattr(app.state, "load_error", "not_started"),
            }
        return {"status": "ok", "model_loaded": True, **engine.model_info}

    @app.post("/v1/generate")
    async def generate(
        request: GenerateRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        authorize(authorization)
        engine = getattr(app.state, "engine", None)
        if engine is None:
            raise HTTPException(status_code=503, detail="NOVA model checkpoint is not loaded")
        try:
            return engine.generate(
                request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/assist")
    async def assist(
        request: AssistRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        authorize(authorization)
        assistant = getattr(app.state, "assistant", None)
        if assistant is None:
            raise HTTPException(status_code=503, detail="NOVA cognitive assistant is not ready")
        try:
            result = assistant.respond(
                request.prompt,
                history=[
                    ContextMessage(message.role, message.content)
                    for message in request.history
                ],
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "text": result.response,
            "intent": result.cognitive.intent.intent.value,
            "plan": list(result.cognitive.plan.steps),
            "reasoning_status": (
                result.cognitive.reasoning.status
                if result.cognitive.reasoning is not None else "unavailable"
            ),
            "generated_tokens": result.generation.get("generated_tokens", 0),
            "model": result.generation.get("model", {}),
        }

    return app


app = create_app()


__all__ = ["AssistRequest", "GenerateRequest", "HistoryMessage", "create_app", "app"]
