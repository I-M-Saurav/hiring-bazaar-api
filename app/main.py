from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import candidates, jobs, pipeline, resume, tpo
from app.core.config import get_settings
from app.repositories.repository import RepositoryUnavailableError

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.api_version,
    description="ML-powered API for candidate-JD matching, resume parsing, and placement readiness scoring.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(resume.router)
app.include_router(candidates.router)
app.include_router(jobs.router)
app.include_router(pipeline.router)
app.include_router(tpo.router)


@app.exception_handler(RepositoryUnavailableError)
async def database_unavailable(_: Request, exc: RepositoryUnavailableError) -> JSONResponse:
    """The database is down or unreachable: a 503 the client can retry, not a 500."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Database unavailable. Try again shortly.", "error": str(exc)[:300]},
    )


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
