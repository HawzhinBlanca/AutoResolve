"""
Request Size Limit Middleware - Production Security

Prevents DoS attacks via large request bodies by:
- Enforcing maximum request size
- Rejecting oversized requests early
- Configurable limits per endpoint
- Proper error responses

Usage:
    app.add_middleware(RequestSizeLimitMiddleware, max_size=10 * 1024 * 1024)  # 10MB
"""

import logging

from fastapi import HTTPException, Request, status
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# Default limits (in bytes)
DEFAULT_MAX_REQUEST_SIZE = 10 * 1024 * 1024  # 10MB
MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500MB (for file uploads)


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """
    Middleware to enforce maximum request body size

    Prevents DoS attacks via large request bodies by rejecting
    oversized requests before they consume server resources.
    """

    def __init__(self, app, max_size: int = DEFAULT_MAX_REQUEST_SIZE):
        """
        Initialize request size limit middleware

        Args:
            app: FastAPI application
            max_size: Maximum request body size in bytes
        """
        super().__init__(app)
        self.max_size = max_size

    async def dispatch(self, request: Request, call_next):
        """
        Check request size before processing

        Args:
            request: FastAPI request
            call_next: Next middleware/handler

        Returns:
            Response

        Raises:
            HTTPException: If request exceeds size limit
        """
        # FIX: Skip size check for upload endpoints - UploadSizeLimitMiddleware handles them
        if request.url.path.startswith("/api/upload"):
            response = await call_next(request)
            return response

        # Check Content-Length header if present
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                size = int(content_length)
                if size > self.max_size:
                    logger.warning(
                        f"Request rejected: size {size} exceeds limit {self.max_size} "
                        f"(path: {request.url.path})"
                    )
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Request body too large. Maximum size: {self.max_size / (1024*1024):.1f}MB",
                    )
            except ValueError:
                # Invalid Content-Length header - let it through, will fail later
                pass

        # For streaming requests, we can't check size upfront
        # But we can limit the body stream
        response = await call_next(request)
        return response


class UploadSizeLimitMiddleware(BaseHTTPMiddleware):
    """
    Specialized middleware for file upload endpoints

    Enforces larger limits for file uploads while still
    preventing DoS attacks.
    """

    def __init__(self, app, max_upload_size: int = MAX_UPLOAD_SIZE):
        """
        Initialize upload size limit middleware

        Args:
            app: FastAPI application
            max_upload_size: Maximum upload size in bytes
        """
        super().__init__(app)
        self.max_upload_size = max_upload_size

    async def dispatch(self, request: Request, call_next):
        """
        Check upload size for file upload endpoints

        Args:
            request: FastAPI request
            call_next: Next middleware/handler

        Returns:
            Response

        Raises:
            HTTPException: If upload exceeds size limit
        """
        # Only check upload endpoints
        if request.url.path.startswith("/api/upload"):
            content_length = request.headers.get("content-length")
            if content_length:
                try:
                    size = int(content_length)
                    if size > self.max_upload_size:
                        logger.warning(
                            f"Upload rejected: size {size} exceeds limit {self.max_upload_size} "
                            f"(path: {request.url.path})"
                        )
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"File too large. Maximum size: {self.max_upload_size / (1024*1024):.1f}MB",
                        )
                except ValueError:
                    pass

        response = await call_next(request)
        return response
