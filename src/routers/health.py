"""
Health & Monitoring Router for AutoResolve
"""

import time
from typing import Any, Dict
from fastapi import APIRouter, Response

router = APIRouter(tags=["Health"])

_START_TIME = time.time()


@router.get("/health")
async def health_check() -> Dict[str, Any]:
    """Basic health check endpoint"""
    mcp_available = False
    try:
        from src.ops.resolve_mcp_client import get_resolve_mcp_client
        client = get_resolve_mcp_client()
        mcp_available = client.is_running and client.is_resolve_running()
    except Exception:
        mcp_available = False

    ver = "4.0.0"
    try:
        from backend_service_final import BACKEND_VERSION
        ver = BACKEND_VERSION
    except Exception:
        pass

    return {
        "ok": True,
        "status": "healthy",
        "ver": ver,
        "version": ver,
        "timestamp": time.time(),
        "uptime_s": round(time.time() - _START_TIME, 2),
        "checks": {
            "resolve_api": {
                "status": "available" if mcp_available else "unavailable",
                "engine": "mcp" if mcp_available else "none",
            }
        },
    }




@router.get("/api/health")
async def api_health() -> Dict[str, Any]:
    """API health check endpoint"""
    return await health_check()


@router.get("/health/metrics")
@router.get("/metrics")
async def metrics() -> Dict[str, Any]:
    """Metrics endpoint"""
    return {
        "uptime_s": round(time.time() - _START_TIME, 2),
        "status": "ok",
    }
