from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.services.planning_service import PlanEditsResult, PlanEditsService, PlanningError

router = APIRouter()

_planner = PlanEditsService()

# --- Data Models ---


class PlanContext(BaseModel):
    goal: str
    context: Dict[str, Any]


class EditAction(BaseModel):
    action_type: str
    params: Dict[str, Any]


class PlanProof(BaseModel):
    features: List[float]
    weights: List[float]


class PlanResponse(BaseModel):
    edits: List[EditAction]
    proof: PlanProof


class VersionResponse(BaseModel):
    backend: str
    ver: str


# --- API Endpoints ---


@router.post("/plan", response_model=PlanResponse, tags=["Director"])
async def plan_edits(context: PlanContext):
    """
    Creates an editing plan based on a goal and context.
    - Blueprint Ref: Section 6 - AIDirector
    """

    video_path = context.context.get("video_path")
    if not video_path:
        raise HTTPException(status_code=400, detail="Valid video_path required in context")

    try:
        result: PlanEditsResult = await _planner.plan_edits(Path(video_path), goal=context.goal)
    except PlanningError as exc:
        raise exc.to_http_exception()

    edits = [EditAction(**edit) for edit in result.edits]
    proof = PlanProof(features=result.features, weights=result.weights)
    return PlanResponse(edits=edits, proof=proof)


@router.get("/version", response_model=VersionResponse, tags=["Director"])
async def get_backend_version():
    """
    Returns the version of the backend service.
    - Blueprint Ref: Section 11
    """
    # Delegate to unified version in backend_service_final
    import os

    backend = "autorez"
    ver = os.getenv("BACKEND_VERSION", "3.2.0")
    return VersionResponse(backend=backend, ver=ver)
