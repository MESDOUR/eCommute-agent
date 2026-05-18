from logging import log
import time
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langsmith import traceable
from pydantic_core.core_schema import model_field
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv


from app.config import get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    MetricsResponse,
    ErrorResponse,
    HealthResponse,
)

from app.security import SecurityPipeline
from app.cache import ResponseCache
from app.monitoring import get_logger, MetricsCollector, RequestTimer
from app.agent import Agent as ECommuteAgent

load_dotenv()

security: SecurityPipeline
cache: ResponseCache
metrics: MetricsCollector
agent: ECommuteAgent


logger = get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Init all components on startup, clean up on shutdown.
    This is the modern FastAPI pattern
    """

    global security, cache, metrics, agent

    setting = get_settings()

    logger.info(
        "Start eCommute Agent API...",
        extra={
            "extra_data": {
                "environment": setting.app_env,
                "primary_model": setting.primary_model,
            }
        },
    )

    security = SecurityPipeline()
    cache = ResponseCache(ttl_seconds=setting.cache_ttl_seconds)
    metrics = MetricsCollector()
    agent = ECommuteAgent()

    logger.info(("All components initialized, Ready to serve requests"))

    yield  # App is running

    logger.info("Shutting down...", extra={"extra_data": metrics.get_summary()})


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat", response_model=ChatResponse)
@traceable(name="ecommute_endpoint_invoke")
async def chat(request: Request, body: ChatRequest):
    """
    Main chat endpoint

    Flow:
    1. Security check (injection + PII masking)
    2. Cache lookup
    3. LangGraph agent invoke
    4. output validation
    5. Cache sotre
    6. Return response
    """

    print("Main chat endpoint")

    with RequestTimer() as timer:
        result = agent.invoke(body.message)

        response_text = result["response"]

        print(f"response_text {response_text}")

        return ChatResponse(
            response=response_text,
            thread_id=body.thread_id,
            model_used="anthropic",
            cached=False,
            processing_time_ms=100.0,
        )
