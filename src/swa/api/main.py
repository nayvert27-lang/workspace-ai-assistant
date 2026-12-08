"""Приложение FastAPI.

    uvicorn swa.api.main:app

Один общий workspace в памяти. Если задан `API_KEY`, `/chat` требует заголовок `X-API-Key`.
"""

import hmac
import time
from contextlib import asynccontextmanager
from datetime import date

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from swa.api.schemas import ChatRequest, ChatResponse, Health
from swa.config import Settings

REQUESTS = Counter("swa_chat_requests_total", "Chat requests", ["intent", "blocked"])
LATENCY = Histogram("swa_chat_latency_seconds", "Chat latency")


def create_app(services=None, api_key: str | None = None) -> FastAPI:
    """Передайте `services`, чтобы подставить заглушки; иначе модели загружаются при старте."""

    expected_key = api_key if api_key is not None else Settings().api_key

    async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if expected_key and not hmac.compare_digest(x_api_key or "", expected_key):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is None:
            from swa.api.bootstrap import build_services

            app.state.services = await build_services(Settings())
        else:
            app.state.services = services
        yield
        if services is None:
            await app.state.services.close()

    app = FastAPI(title="Smart Workspace Assistant", lifespan=lifespan)

    @app.get("/health", response_model=Health)
    async def health(request: Request):
        return Health(status="ok", components=request.app.state.services.components)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
    async def chat(body: ChatRequest, request: Request):
        start = time.perf_counter()
        state = await request.app.state.services.graph.ainvoke(
            {"message": body.message, "reference_date": body.reference_date or date.today()}
        )
        elapsed = time.perf_counter() - start
        LATENCY.observe(elapsed)
        REQUESTS.labels(state["intent"], str(state["blocked"]).lower()).inc()
        return ChatResponse(
            answer=state["answer"],
            intent=state["intent"],
            blocked=state["blocked"],
            citations=state.get("citations", []),
            action=state.get("action"),
            trace=state["trace"],
            latency_ms=elapsed * 1000,
        )

    return app


app = create_app()
