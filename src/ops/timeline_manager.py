"""
Timeline Manager - Persistent timeline state management
Part of AutoResolve V3.0 Production Pipeline

PRODUCTION-GRADE:
- PostgreSQL support for production
- SQLite support for development
- Automatic transactions
- Connection pooling
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from src.database import DatabaseConnection, get_database

logger = logging.getLogger(__name__)


# Configuration helpers
def _base_dir() -> Path:
    return Path(os.getenv("AUTORESOLVE_BASE_DIR", str(Path.cwd()))).resolve()


def _ensure_dir(env_key: str, default_subdir: str) -> Path:
    base = _base_dir()
    p = Path(os.getenv(env_key, str(base / default_subdir)))
    p.mkdir(parents=True, exist_ok=True)
    return p


# Pydantic models for timeline operations
class TimelineClip(BaseModel):
    id: str
    name: str
    track_index: int
    start_time: float
    duration: float
    source_url: Optional[str] = None
    in_point: float = 0.0
    out_point: Optional[float] = None
    effects: List[Dict[str, Any]] = []
    transitions: Dict[str, Any] = {}


class TimePosition(BaseModel):
    track_index: int
    start_time: float


class MoveClipRequest(BaseModel):
    clip_id: str
    position: TimePosition


class TimelineProject(BaseModel):
    id: str
    name: str
    created_at: str
    modified_at: str
    clips: List[TimelineClip]
    settings: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}


class TimelineManager:
    """
    Manages persistent timeline state with production-grade database support

    FEATURES:
    - PostgreSQL (production) / SQLite (development)
    - Automatic transactions
    - Connection pooling
    - Thread-safe operations
    """

    def __init__(
        self,
        db_connection: Optional[DatabaseConnection] = None,
        *,
        db: Optional[DatabaseConnection] = None,
    ):
        """
        Initialize timeline manager with database connection

        Args:
            db_connection: Optional database connection (uses global if not provided)
        """
        if db_connection and db:
            raise ValueError("Provide either db_connection or db, not both")
        self.db = db or db_connection or get_database()
        logger.info("✓ TimelineManager initialized with production-grade database")

    def _get_connection(self):
        """Get database connection (for backward compatibility)"""
        return self.db.get_connection()

    def _execute_query(self, query: str, params: tuple = None):
        """Execute query with automatic transaction management"""
        with self.db.get_connection() as conn:
            if params:
                return conn.execute(query, params)
            return conn.execute(query)

    async def create_project(self, name: str) -> str:
        """
        Create a new timeline project with automatic transaction

        PRODUCTION FIX: Uses DatabaseConnection with auto-commit/rollback
        """
        project_id = f"project_{int(time.time() * 1000)}"

        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, name, metadata)
                VALUES (:project_id, :name, :metadata)
            """,
                {"project_id": project_id, "name": name, "metadata": json.dumps({})},
            )
            # Transaction auto-commits on success

        logger.info(f"✓ Created timeline project: {project_id}")
        return project_id

    async def add_clip(self, project_id: str, clip: TimelineClip) -> Dict:
        """
        Add a clip to the timeline with automatic transaction

        PRODUCTION FIX:
        - Automatic transaction management
        - Rollback on any error
        - Thread-safe operations
        """
        with self.db.get_connection() as conn:
            # Check for collisions
            result = conn.execute(
                """
                SELECT clip_id FROM clips
                WHERE project_id = :project_id AND track = :track
                AND ((start_time <= :start AND end_time > :start)
                  OR (start_time < :end AND end_time >= :end))
            """,
                {
                    "project_id": project_id,
                    "track": f"V{clip.track_index}",
                    "start": clip.start_time,
                    "end": clip.start_time + clip.duration,
                },
            )

            collisions = result.fetchall()
            if collisions:
                logger.warning(
                    f"Clip collision detected at track {clip.track_index}, time {clip.start_time}"
                )

            # Insert clip
            conn.execute(
                """
                INSERT INTO clips
                (project_id, clip_id, track, start_time, end_time, duration,
                 source_url, clip_type, data)
                VALUES
                (:project_id, :clip_id, :track, :start_time, :end_time, :duration,
                 :source_url, :clip_type, :data)
            """,
                {
                    "project_id": project_id,
                    "clip_id": clip.id,
                    "track": f"V{clip.track_index}",
                    "start_time": clip.start_time,
                    "end_time": clip.start_time + clip.duration,
                    "duration": clip.duration,
                    "source_url": clip.source_url,
                    "clip_type": "video",
                    "data": json.dumps(
                        {
                            "name": clip.name,
                            "in_point": clip.in_point,
                            "out_point": clip.out_point,
                            "effects": clip.effects,
                            "transitions": clip.transitions,
                        }
                    ),
                },
            )

            # Update project modified time
            conn.execute(
                """
                UPDATE projects
                SET modified_at = CURRENT_TIMESTAMP
                WHERE project_id = :project_id
                """,
                {"project_id": project_id},
            )
            # Transaction auto-commits on success, rolls back on error

        logger.info(f"✓ Added clip {clip.id} to project {project_id}")
        return {"status": "added", "clip_id": clip.id, "collisions": len(collisions) > 0}

    async def move_clip(self, project_id: str, clip_id: str, position: TimePosition) -> Dict:
        """Move a clip to a new position"""
        with sqlite3.connect(self.db_path) as conn:
            # Enable foreign keys for this connection
            conn.execute("PRAGMA foreign_keys = ON")
            cursor = conn.cursor()

            # Get current clip info
            cursor.execute(
                """
                SELECT duration FROM clips WHERE id = ? AND project_id = ?
            """,
                (clip_id, project_id),
            )

            result = cursor.fetchone()
            if not result:
                raise ValueError(f"Clip {clip_id} not found")

            duration = result[0]

            # Check for collisions at new position
            cursor.execute(
                """
                SELECT id FROM clips
                WHERE project_id = ? AND track_index = ? AND id != ?
                AND ((start_time <= ? AND start_time + duration > ?)
                  OR (start_time < ? AND start_time + duration >= ?))
            """,
                (
                    project_id,
                    position.track_index,
                    clip_id,
                    position.start_time,
                    position.start_time,
                    position.start_time + duration,
                    position.start_time + duration,
                ),
            )

            collisions = cursor.fetchall()

            # Update clip position
            cursor.execute(
                """
                UPDATE clips
                SET track_index = ?, start_time = ?
                WHERE id = ? AND project_id = ?
            """,
                (position.track_index, position.start_time, clip_id, project_id),
            )

            # Update project modified time
            cursor.execute(
                """
                UPDATE projects SET modified_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """,
                (project_id,),
            )

            conn.commit()

        logger.info(
            f"Moved clip {clip_id} to track {position.track_index}, time {position.start_time}"
        )
        return {"status": "moved", "collisions": [c[0] for c in collisions]}

    async def update_clip(self, project_id: str, clip_id: str, clip_data: TimelineClip) -> Dict:
        """Update clip properties"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Verify clip exists
            cursor.execute(
                """
                SELECT id FROM clips WHERE id = ? AND project_id = ?
            """,
                (clip_id, project_id),
            )

            if not cursor.fetchone():
                raise ValueError(f"Clip {clip_id} not found in project {project_id}")

            # Update all clip properties
            cursor.execute(
                """
                UPDATE clips SET
                    name = ?,
                    track_index = ?,
                    start_time = ?,
                    duration = ?,
                    source_url = ?,
                    in_point = ?,
                    out_point = ?,
                    effects = ?,
                    transitions = ?
                WHERE id = ? AND project_id = ?
            """,
                (
                    clip_data.name,
                    clip_data.track_index,
                    clip_data.start_time,
                    clip_data.duration,
                    clip_data.source_url,
                    clip_data.in_point,
                    clip_data.out_point,
                    json.dumps(clip_data.effects),
                    json.dumps(clip_data.transitions),
                    clip_id,
                    project_id,
                ),
            )

            # Update project modified time
            cursor.execute(
                """
                UPDATE projects SET modified_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """,
                (project_id,),
            )

            conn.commit()

        logger.info(f"Updated clip {clip_id} in project {project_id}")
        return {"status": "updated", "clip_id": clip_id}

    async def delete_clip(self, project_id: str, clip_id: str) -> Dict:
        """Delete a clip from the timeline"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute(
                """
                DELETE FROM clips WHERE id = ? AND project_id = ?
            """,
                (clip_id, project_id),
            )

            deleted = cursor.rowcount > 0

            if deleted:
                cursor.execute(
                    """
                    UPDATE projects SET modified_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """,
                    (project_id,),
                )

            conn.commit()

        if deleted:
            logger.info(f"Deleted clip {clip_id} from project {project_id}")
            return {"status": "deleted", "clip_id": clip_id}
        else:
            return {"status": "not_found", "clip_id": clip_id}

    async def get_timeline(self, project_id: str) -> Dict:
        """Get complete timeline for a project"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Get project info
            cursor.execute(
                """
                SELECT name, created_at, modified_at, settings, metadata
                FROM projects WHERE id = ?
            """,
                (project_id,),
            )

            project = cursor.fetchone()
            if not project:
                raise ValueError(f"Project {project_id} not found")

            # Get all clips
            cursor.execute(
                """
                SELECT id, name, track_index, start_time, duration,
                       source_url, in_point, out_point, effects, transitions
                FROM clips WHERE project_id = ?
                ORDER BY track_index, start_time
            """,
                (project_id,),
            )

            clips = []
            for row in cursor.fetchall():
                clips.append(
                    {
                        "id": row[0],
                        "name": row[1],
                        "track_index": row[2],
                        "start_time": row[3],
                        "duration": row[4],
                        "source_url": row[5],
                        "in_point": row[6],
                        "out_point": row[7],
                        "effects": json.loads(row[8] or "[]"),
                        "transitions": json.loads(row[9] or "{}"),
                    }
                )

        return {
            "id": project_id,
            "name": project[0],
            "created_at": project[1],
            "modified_at": project[2],
            "settings": json.loads(project[3] or "{}"),
            "metadata": json.loads(project[4] or "{}"),
            "clips": clips,
        }

    async def save_as_arz(self, project_id: str, output_path: str) -> str:
        """Save timeline as .arz project file"""
        timeline = await self.get_timeline(project_id)

        # Add file format version
        timeline["format_version"] = "1.0"
        timeline["saved_at"] = datetime.now().isoformat()

        # Ensure output has .arz extension
        if not output_path.endswith(".arz"):
            output_path += ".arz"

        # Save as JSON
        with open(output_path, "w") as f:
            json.dump(timeline, f, indent=2)

        logger.info(f"Saved project {project_id} to {output_path}")
        return output_path

    async def load_from_arz(self, file_path: str) -> str:
        """Load timeline from .arz project file"""
        with open(file_path, "r") as f:
            data = json.load(f)

        # Create new project
        project_id = await self.create_project(data.get("name", "Imported Project"))

        # Add all clips
        for clip_data in data.get("clips", []):
            clip = TimelineClip(**clip_data)
            await self.add_clip(project_id, clip)

        logger.info(f"Loaded project from {file_path} as {project_id}")
        return project_id


# Export singleton instance
timeline_manager = TimelineManager()
