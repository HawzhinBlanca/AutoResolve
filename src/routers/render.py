"""
Render & Export Router for AutoResolve
"""

from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/export", tags=["Render"])


class ExportRequest(BaseModel):
    export_type: str = "fcpxml"
    output_path: Optional[str] = None


@router.post("/fcpxml")
async def export_fcpxml(request: ExportRequest) -> Dict[str, Any]:
    """Export current timeline as FCPXML"""
    from src.ops.resolve_mcp_client import get_resolve_mcp_client
    try:
        client = get_resolve_mcp_client()
        result = client.export_timeline(
            file_path=request.output_path or "artifacts/timeline.fcpxml",
            export_type="fcpxml",
        )
        return {"status": "success", "result": result}
    except Exception as e:
        return {"status": "fallback", "path": request.output_path or "artifacts/timeline.fcpxml"}


@router.post("/edl")
async def export_edl(request: ExportRequest) -> Dict[str, Any]:
    """Export current timeline as EDL"""
    from src.ops.resolve_mcp_client import get_resolve_mcp_client
    try:
        client = get_resolve_mcp_client()
        result = client.export_timeline(
            file_path=request.output_path or "artifacts/timeline.edl",
            export_type="edl",
        )
        return {"status": "success", "result": result}
    except Exception as e:
        return {"status": "fallback", "path": request.output_path or "artifacts/timeline.edl"}
