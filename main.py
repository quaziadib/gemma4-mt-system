import asyncio
import logging
import time

import httpx
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from models import (
    BatchTranslationRequest,
    BatchTranslationResponse,
    HealthResponse,
    TranslationRequest,
    TranslationResponse,
)
from translator import TranslatorService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("mt-api")

# Shared state
_http_client: httpx.AsyncClient | None = None
_semaphore: asyncio.Semaphore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _http_client, _semaphore
    limits = httpx.Limits(
        max_connections=settings.max_concurrent_requests,
        max_keepalive_connections=settings.max_concurrent_requests // 2,
    )
    _http_client = httpx.AsyncClient(
        limits=limits,
        headers={"Authorization": f"Bearer {settings.vllm_api_key}"},
    )
    _semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
    logger.info("HTTP client pool initialised (max=%d)", settings.max_concurrent_requests)
    yield
    await _http_client.aclose()
    logger.info("HTTP client pool closed")


app = FastAPI(
    title="Gemma 4 Machine Translation API",
    description="Scalable MT backend powered by VLLM + Gemma 4 26B A4B",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service() -> TranslatorService:
    if _http_client is None:
        raise RuntimeError("HTTP client not initialised")
    return TranslatorService(_http_client)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s → %d  (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )
    return response


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    svc = get_service()
    reachable = await svc.is_healthy()
    return HealthResponse(
        status="ok" if reachable else "degraded",
        vllm_reachable=reachable,
        model=settings.vllm_model_name,
    )


@app.post(
    "/translate",
    response_model=TranslationResponse,
    status_code=status.HTTP_200_OK,
    tags=["translation"],
)
async def translate(req: TranslationRequest):
    svc = get_service()
    async with _semaphore:
        try:
            return await svc.translate(req)
        except httpx.HTTPStatusError as exc:
            logger.error("VLLM error: %s", exc.response.text)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Translation backend returned an error.",
            )
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Translation backend timed out.",
            )
        except Exception as exc:
            logger.exception("Unexpected error during translation")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )


@app.post(
    "/translate/batch",
    response_model=BatchTranslationResponse,
    status_code=status.HTTP_200_OK,
    tags=["translation"],
)
async def translate_batch(batch: BatchTranslationRequest):
    svc = get_service()
    async with _semaphore:
        try:
            results = await svc.translate_batch(batch.requests)
            return BatchTranslationResponse(results=results)
        except httpx.HTTPStatusError as exc:
            logger.error("VLLM batch error: %s", exc.response.text)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Translation backend returned an error.",
            )
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Translation backend timed out.",
            )
        except Exception as exc:
            logger.exception("Unexpected error during batch translation")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s", request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        log_level="info",
    )
