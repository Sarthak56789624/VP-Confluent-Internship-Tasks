"""Centralized exception hierarchy and FastAPI exception handlers."""
import uuid
from typing import Any, Optional

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from backend.core.logging import get_logger

logger = get_logger(__name__)


class ResumeIntelligenceError(Exception):
    """Base exception for all application errors."""

    error_code = "INTERNAL_ERROR"
    http_status = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = None,
        http_status: Optional[int] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code:
            self.error_code = error_code
        if http_status:
            self.http_status = http_status
        self.details = details or {}


class ConfigurationError(ResumeIntelligenceError):
    error_code = "CONFIGURATION_ERROR"
    http_status = status.HTTP_500_INTERNAL_SERVER_ERROR


class HardwareResourceError(ResumeIntelligenceError):
    error_code = "HARDWARE_RESOURCE_ERROR"
    http_status = status.HTTP_503_SERVICE_UNAVAILABLE


class StorageAccessError(ResumeIntelligenceError):
    error_code = "STORAGE_ACCESS_ERROR"
    http_status = status.HTTP_400_BAD_REQUEST


class DocumentProcessingError(ResumeIntelligenceError):
    error_code = "DOCUMENT_PROCESSING_ERROR"
    http_status = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


class AIProviderError(ResumeIntelligenceError):
    error_code = "AI_PROVIDER_ERROR"
    http_status = status.HTTP_502_BAD_GATEWAY


class DatabaseError(ResumeIntelligenceError):
    error_code = "DATABASE_ERROR"
    http_status = status.HTTP_503_SERVICE_UNAVAILABLE


class AuthorizationError(ResumeIntelligenceError):
    error_code = "AUTHORIZATION_ERROR"
    http_status = status.HTTP_403_FORBIDDEN


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI app."""

    @app.exception_handler(ResumeIntelligenceError)
    async def handle_app_error(request: Request, exc: ResumeIntelligenceError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        logger.warning(
            "Handled application error [%s] %s: %s",
            request_id,
            exc.error_code,
            exc.message,
        )
        return JSONResponse(
            status_code=exc.http_status,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "details": exc.details,
                "request_id": request_id,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        logger.exception("Unhandled exception [%s]: %s", request_id, exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error_code": "UNEXPECTED_ERROR",
                "message": "An unexpected internal error occurred.",
                "details": {},
                "request_id": request_id,
            },
        )
