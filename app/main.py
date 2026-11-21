import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import candidates, jobs, pipeline, resume, tpo
from app.core.config import get_settings
from app.repositories.repository import RepositoryUnavailableError

settings = get_settings()
logger = logging.getLogger("hiring_bazaar")


def _warm_up_models() -> None:
    """
    Loads every model once so the first real request is not slow: the
    bi-encoder, the cross-encoder, the semantic skill vocabulary, the three
    XGBoost models + SHAP explainers, and spaCy for the resume parser. Runs in
    a background thread so the server answers health checks immediately.
    """
    from app.services.embedding_service import get_embedding_service
    from app.services.readiness_service import get_readiness_service
    from app.services.reranking_service import get_reranking_service
    from app.services.skill_extractor import get_skill_extractor

    started = time.perf_counter()
    try:
        get_embedding_service().embed_text("warm-up")
        get_reranking_service().score_pairs([("warm-up", "warm-up")])
        get_skill_extractor().extract("Python")
        get_readiness_service()
        resume._parser._get_nlp()
        logger.info("Models warmed up in %.1fs", time.perf_counter() - started)
    except Exception:  # never take the API down because warm-up failed; requests load lazily
        logger.exception("Model warm-up failed; models will load on first use")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if settings.warm_up_models:
        threading.Thread(target=_warm_up_models, name="model-warm-up", daemon=True).start()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.api_version,
    description="ML-powered API for candidate-JD matching, resume parsing, and placement readiness scoring.",
    lifespan=lifespan,
    # Interactive docs only outside production
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(resume.router)
app.include_router(candidates.router)
app.include_router(jobs.router)
app.include_router(pipeline.router)
app.include_router(tpo.router)


@app.exception_handler(RepositoryUnavailableError)
async def database_unavailable(_: Request, exc: RepositoryUnavailableError) -> JSONResponse:
    """The database is down or unreachable: a 503 the client can retry, not a 500."""
    logger.warning("Database unavailable: %s", exc)
    content: dict[str, str] = {"detail": "Database unavailable. Try again shortly."}
    if not settings.is_production:
        content["error"] = str(exc)[:300]
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=content)


@app.get("/", tags=["health"])
async def root() -> dict[str, str]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.api_version,
    }


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    return {"status": "healthy"}
