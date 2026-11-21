import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.auth import AuthUser, require_roles
from app.core.config import get_settings
from app.models.resume import ParsedResumeResponse
from app.services.resume_parser import ResumeParser

router = APIRouter(prefix="/api", tags=["resume"])

# Parser is instantiated once at module load. The spaCy model is
# lazy-loaded internally (see ResumeParser._get_nlp), so this is cheap
# at import time — the actual model load happens on first request.
_parser = ResumeParser()


@router.post(
    "/parse-resume",
    response_model=ParsedResumeResponse,
    status_code=status.HTTP_200_OK,
    summary="Parse an uploaded PDF resume into a structured candidate profile",
)
async def parse_resume(
    file: UploadFile = File(...),
    _: AuthUser = Depends(require_roles("candidate", "tpo")),
) -> ParsedResumeResponse:
    settings = get_settings()

    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Expected a PDF file, got content type '{file.content_type}'.",
        )

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > settings.max_resume_file_size_mb:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size {size_mb:.1f}MB exceeds the "
                f"{settings.max_resume_file_size_mb}MB limit."
            ),
        )

    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # pdfplumber needs a file path, so we write the upload to a temp file,
    # parse it, then clean up. Using tempfile ensures no leftover files
    # accumulate on disk and no path collisions under concurrent requests.
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(contents)
            tmp_path = tmp_file.name

        result = _parser.parse(tmp_path)
        return ParsedResumeResponse(**result)

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse resume: {exc}",
        ) from exc

    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)