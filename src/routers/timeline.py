"""
Timeline & Editing Router for AutoResolve
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

router = APIRouter(prefix="/api/timeline", tags=["Timeline"])


class TimelineCreateRequest(BaseModel):
    project_name: str
    video_path: Optional[str] = None
    cuts_data: Optional[Dict[str, Any]] = None
    broll_data: Optional[Dict[str, Any]] = None


class ColorGradeRequest(BaseModel):
    clip_id: int
    grade_data: Dict[str, Any]


@router.post("/project")
async def create_timeline_endpoint(request: TimelineCreateRequest) -> Dict[str, Any]:
    """Create a timeline in Resolve via MCP/scripting"""
    from src.ops.resolve_api import ResolveAPI
    api = ResolveAPI()
    timeline_data, success = api.create_timeline(
        request.video_path or "",
        cuts_data=request.cuts_data,
        broll_data=request.broll_data,
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=timeline_data.get("error", "Failed to create timeline"),
        )
    return {"status": "success", "timeline": timeline_data}


@router.post("/grade")
async def apply_grade_endpoint(request: ColorGradeRequest) -> Dict[str, Any]:
    """Apply color grade to a timeline clip"""
    from src.ops.resolve_api import ResolveAPI
    api = ResolveAPI()
    success = api.apply_color_grade(request.clip_id, request.grade_data)
    return {"status": "success" if success else "failed", "clip_id": request.clip_id}


@router.get("/list")
async def list_timelines() -> Dict[str, Any]:
    """List timelines"""
    return {"status": "success", "timelines": []}
