"""
Comprehensive test suite for ops/timeline_manager.py
Tests database transactions, clip operations, and project management

COVERAGE TARGETS:
- TimelineManager: initialization, database integration
- Project operations: create, get
- Clip operations: add, collision detection
- Database transactions: commit, rollback
- Edge cases: concurrent operations, error handling
"""

import pytest
import asyncio
import json
import time
from unittest.mock import Mock, MagicMock, patch
from pathlib import Path

# Import module under test
from src.ops.timeline_manager import (
    TimelineClip,
    TimePosition,
    MoveClipRequest,
    TimelineProject,
    TimelineManager,
    timeline_manager
)


class TestTimelineClip:
    """Test TimelineClip model"""
    
    def test_clip_creation(self):
        """Test creating timeline clip"""
        clip = TimelineClip(
            id="clip_1",
            name="Test Clip",
            track_index=0,
            start_time=0.0,
            duration=5.0,
            source_url="file:///test.mp4"
        )
        
        assert clip.id == "clip_1"
        assert clip.name == "Test Clip"
        assert clip.track_index == 0
        assert clip.start_time == 0.0
        assert clip.duration == 5.0
        assert clip.source_url == "file:///test.mp4"
    
    def test_clip_with_defaults(self):
        """Test clip with default values"""
        clip = TimelineClip(
            id="clip_1",
            name="Test",
            track_index=0,
            start_time=0.0,
            duration=5.0
        )
        
        assert clip.source_url is None
        assert clip.in_point == 0.0
        assert clip.out_point is None
        assert clip.effects == []
        assert clip.transitions == {}
    
    def test_clip_with_effects(self):
        """Test clip with effects"""
        clip = TimelineClip(
            id="clip_1",
            name="Test",
            track_index=0,
            start_time=0.0,
            duration=5.0,
            effects=[{"type": "color_grade", "intensity": 0.5}]
        )
        
        assert len(clip.effects) == 1
        assert clip.effects[0]["type"] == "color_grade"


class TestTimePosition:
    """Test TimePosition model"""
    
    def test_position_creation(self):
        """Test creating time position"""
        pos = TimePosition(track_index=1, start_time=10.5)
        
        assert pos.track_index == 1
        assert pos.start_time == 10.5


class TestMoveClipRequest:
    """Test MoveClipRequest model"""
    
    def test_move_request_creation(self):
        """Test creating move clip request"""
        position = TimePosition(track_index=2, start_time=5.0)
        request = MoveClipRequest(clip_id="clip_1", position=position)
        
        assert request.clip_id == "clip_1"
        assert request.position.track_index == 2
        assert request.position.start_time == 5.0


class TestTimelineProject:
    """Test TimelineProject model"""
    
    def test_project_creation(self):
        """Test creating timeline project"""
        project = TimelineProject(
            id="project_1",
            name="Test Project",
            created_at="2025-10-31T12:00:00",
            modified_at="2025-10-31T12:00:00",
            clips=[]
        )
        
        assert project.id == "project_1"
        assert project.name == "Test Project"
        assert len(project.clips) == 0
        assert project.settings == {}
        assert project.metadata == {}


@pytest.mark.asyncio
class TestTimelineManagerInitialization:
    """Test TimelineManager initialization"""
    
    def test_manager_with_default_db(self):
        """Test manager initializes with default database"""
        with patch('src.ops.timeline_manager.get_database') as mock_get_db:
            mock_db = MagicMock()
            mock_get_db.return_value = mock_db
            
            manager = TimelineManager()
            
            assert manager.db is mock_db
    
    def test_manager_with_custom_db(self):
        """Test manager initializes with custom database"""
        custom_db = MagicMock()
        
        manager = TimelineManager(db_connection=custom_db)
        
        assert manager.db is custom_db


@pytest.mark.asyncio
class TestTimelineManagerProjectOperations:
    """Test project operations"""
    
    @pytest.fixture
    def mock_manager(self):
        """Create manager with mocked database"""
        mock_db = MagicMock()
        
        # Mock get_connection context manager
        mock_conn = MagicMock()
        mock_db.get_connection.return_value.__enter__.return_value = mock_conn
        mock_db.get_connection.return_value.__exit__.return_value = None
        
        manager = TimelineManager(db_connection=mock_db)
        return manager, mock_db, mock_conn
    
    async def test_create_project(self, mock_manager):
        """Test creating project"""
        manager, mock_db, mock_conn = mock_manager
        
        project_id = await manager.create_project("Test Project")
        
        # Should return project ID
        assert project_id.startswith("project_")
        
        # Should execute INSERT query
        mock_conn.execute.assert_called_once()
        call_args = mock_conn.execute.call_args
        query = call_args[0][0]
        params = call_args[0][1]
        
        assert "INSERT INTO projects" in query
        assert params["name"] == "Test Project"
        assert params["project_id"] == project_id
    
    async def test_create_project_generates_unique_ids(self, mock_manager):
        """Test create_project generates unique IDs"""
        manager, _, _ = mock_manager
        
        id1 = await manager.create_project("Project 1")
        await asyncio.sleep(0.001)  # Small delay
        id2 = await manager.create_project("Project 2")
        
        assert id1 != id2


@pytest.mark.asyncio
class TestTimelineManagerClipOperations:
    """Test clip operations"""
    
    @pytest.fixture
    def mock_manager(self):
        """Create manager with mocked database"""
        mock_db = MagicMock()
        
        # Mock get_connection context manager
        mock_conn = MagicMock()
        mock_db.get_connection.return_value.__enter__.return_value = mock_conn
        mock_db.get_connection.return_value.__exit__.return_value = None
        
        manager = TimelineManager(db_connection=mock_db)
        return manager, mock_db, mock_conn
    
    async def test_add_clip_without_collision(self, mock_manager):
        """Test adding clip without collision"""
        manager, _, mock_conn = mock_manager
        
        # Mock no collisions
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_1",
            name="Test Clip",
            track_index=0,
            start_time=0.0,
            duration=5.0,
            source_url="file:///test.mp4"
        )
        
        result = await manager.add_clip("project_1", clip)
        
        assert result["status"] == "added"
        assert result["clip_id"] == "clip_1"
        assert not result["collisions"]
        
        # Should execute collision check and insert
        assert mock_conn.execute.call_count >= 2
    
    async def test_add_clip_with_collision(self, mock_manager):
        """Test adding clip with collision detection"""
        manager, _, mock_conn = mock_manager
        
        # Mock collision detected
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [("existing_clip_1",)]
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_2",
            name="Colliding Clip",
            track_index=0,
            start_time=2.0,
            duration=3.0
        )
        
        result = await manager.add_clip("project_1", clip)
        
        assert result["status"] == "added"
        assert result["collisions"] is True
    
    async def test_add_clip_collision_query(self, mock_manager):
        """Test collision detection query is correct"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_1",
            name="Test",
            track_index=1,
            start_time=5.0,
            duration=10.0
        )
        
        await manager.add_clip("project_1", clip)
        
        # First call should be collision check
        first_call = mock_conn.execute.call_args_list[0]
        query = first_call[0][0]
        params = first_call[0][1]
        
        assert "SELECT clip_id FROM clips" in query
        assert "WHERE project_id" in query
        assert params["project_id"] == "project_1"
        assert params["track"] == "V1"
        assert params["start"] == 5.0
        assert params["end"] == 15.0  # start + duration
    
    async def test_add_clip_inserts_data(self, mock_manager):
        """Test add_clip inserts correct data"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_1",
            name="Test Clip",
            track_index=2,
            start_time=10.0,
            duration=5.0,
            source_url="file:///video.mp4",
            in_point=1.0,
            out_point=6.0,
            effects=[{"type": "blur"}],
            transitions={"in": "fade"}
        )
        
        await manager.add_clip("project_1", clip)
        
        # Find INSERT call
        insert_call = None
        for call in mock_conn.execute.call_args_list:
            if "INSERT INTO clips" in call[0][0]:
                insert_call = call
                break
        
        assert insert_call is not None
        params = insert_call[0][1]
        
        assert params["clip_id"] == "clip_1"
        assert params["track"] == "V2"
        assert params["start_time"] == 10.0
        assert params["end_time"] == 15.0
        assert params["duration"] == 5.0
        assert params["source_url"] == "file:///video.mp4"
        
        # Check data field
        data = json.loads(params["data"])
        assert data["name"] == "Test Clip"
        assert data["in_point"] == 1.0
        assert data["out_point"] == 6.0
        assert len(data["effects"]) == 1
        assert data["transitions"]["in"] == "fade"
    
    async def test_add_clip_updates_modified_time(self, mock_manager):
        """Test add_clip updates project modified time"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_1",
            name="Test",
            track_index=0,
            start_time=0.0,
            duration=5.0
        )
        
        await manager.add_clip("project_1", clip)
        
        # Find UPDATE call
        update_call = None
        for call in mock_conn.execute.call_args_list:
            if "UPDATE projects" in call[0][0]:
                update_call = call
                break
        
        assert update_call is not None
        query = update_call[0][0]
        params = update_call[0][1]
        
        assert "SET modified_at = CURRENT_TIMESTAMP" in query
        assert params["project_id"] == "project_1"


@pytest.mark.asyncio
class TestTimelineManagerTransactions:
    """Test database transaction handling"""
    
    @pytest.fixture
    def mock_manager_with_transaction(self):
        """Create manager that can test transaction behavior"""
        mock_db = MagicMock()
        
        # Create mock context manager that can raise exceptions
        class MockContextManager:
            def __init__(self, mock_conn, should_fail=False):
                self.mock_conn = mock_conn
                self.should_fail = should_fail
                self.entered = False
                self.exited = False
            
            def __enter__(self):
                self.entered = True
                if self.should_fail:
                    raise Exception("Database error")
                return self.mock_conn
            
            def __exit__(self, exc_type, exc_val, exc_tb):
                self.exited = True
                return False
        
        mock_conn = MagicMock()
        
        manager = TimelineManager(db_connection=mock_db)
        return manager, mock_db, mock_conn, MockContextManager
    
    async def test_transaction_commits_on_success(self, mock_manager_with_transaction):
        """Test transaction commits on successful operation"""
        manager, mock_db, mock_conn, MockCtxMgr = mock_manager_with_transaction
        
        ctx_mgr = MockCtxMgr(mock_conn, should_fail=False)
        mock_db.get_connection.return_value = ctx_mgr
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_1",
            name="Test",
            track_index=0,
            start_time=0.0,
            duration=5.0
        )
        
        await manager.add_clip("project_1", clip)
        
        # Context manager should be entered and exited normally
        assert ctx_mgr.entered
        assert ctx_mgr.exited
    
    async def test_transaction_rolls_back_on_error(self, mock_manager_with_transaction):
        """Test transaction rolls back on database error"""
        manager, mock_db, mock_conn, MockCtxMgr = mock_manager_with_transaction
        
        ctx_mgr = MockCtxMgr(mock_conn, should_fail=True)
        mock_db.get_connection.return_value = ctx_mgr
        
        clip = TimelineClip(
            id="clip_1",
            name="Test",
            track_index=0,
            start_time=0.0,
            duration=5.0
        )
        
        # Should raise the database error
        with pytest.raises(Exception) as exc_info:
            await manager.add_clip("project_1", clip)
        
        assert "Database error" in str(exc_info.value)


@pytest.mark.asyncio
class TestTimelineManagerEdgeCases:
    """Test edge cases and error handling"""
    
    @pytest.fixture
    def mock_manager(self):
        """Create manager with mocked database"""
        mock_db = MagicMock()
        mock_conn = MagicMock()
        mock_db.get_connection.return_value.__enter__.return_value = mock_conn
        mock_db.get_connection.return_value.__exit__.return_value = None
        
        manager = TimelineManager(db_connection=mock_db)
        return manager, mock_db, mock_conn
    
    async def test_add_clip_to_same_position_multiple_tracks(self, mock_manager):
        """Test adding clips at same time on different tracks"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        # Add clip on track 0
        clip1 = TimelineClip(
            id="clip_1",
            name="Track 0 Clip",
            track_index=0,
            start_time=5.0,
            duration=10.0
        )
        await manager.add_clip("project_1", clip1)
        
        # Add clip at same time on track 1 (should not collide)
        clip2 = TimelineClip(
            id="clip_2",
            name="Track 1 Clip",
            track_index=1,
            start_time=5.0,
            duration=10.0
        )
        result = await manager.add_clip("project_1", clip2)
        
        # Should succeed without collision (different tracks)
        assert result["status"] == "added"
    
    async def test_add_clip_with_zero_duration(self, mock_manager):
        """Test adding clip with zero duration"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_1",
            name="Zero Duration",
            track_index=0,
            start_time=5.0,
            duration=0.0
        )
        
        # Should still process (database may have constraints)
        await manager.add_clip("project_1", clip)
        
        # Verify end_time calculation
        insert_call = None
        for call in mock_conn.execute.call_args_list:
            if "INSERT INTO clips" in call[0][0]:
                insert_call = call
                break
        
        params = insert_call[0][1]
        assert params["end_time"] == 5.0  # start + 0
    
    async def test_add_clip_with_very_long_duration(self, mock_manager):
        """Test adding clip with very long duration"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        clip = TimelineClip(
            id="clip_1",
            name="Long Clip",
            track_index=0,
            start_time=0.0,
            duration=86400.0  # 24 hours
        )
        
        result = await manager.add_clip("project_1", clip)
        
        assert result["status"] == "added"
    
    async def test_concurrent_clip_additions(self, mock_manager):
        """Test concurrent clip additions"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        # Create multiple clips
        clips = [
            TimelineClip(
                id=f"clip_{i}",
                name=f"Clip {i}",
                track_index=i % 3,  # Distribute across tracks
                start_time=float(i * 10),
                duration=5.0
            )
            for i in range(10)
        ]
        
        # Add all clips concurrently
        tasks = [
            manager.add_clip("project_1", clip)
            for clip in clips
        ]
        
        results = await asyncio.gather(*tasks)
        
        # All should succeed
        assert len(results) == 10
        assert all(r["status"] == "added" for r in results)


class TestGlobalTimelineManager:
    """Test global timeline_manager singleton"""
    
    def test_timeline_manager_singleton(self):
        """Test global timeline_manager is a TimelineManager instance"""
        assert isinstance(timeline_manager, TimelineManager)


@pytest.mark.asyncio
class TestTimelineManagerComplexScenarios:
    """Test complex real-world scenarios"""
    
    @pytest.fixture
    def mock_manager(self):
        """Create manager with mocked database"""
        mock_db = MagicMock()
        mock_conn = MagicMock()
        mock_db.get_connection.return_value.__enter__.return_value = mock_conn
        mock_db.get_connection.return_value.__exit__.return_value = None
        
        manager = TimelineManager(db_connection=mock_db)
        return manager, mock_db, mock_conn
    
    async def test_build_complex_timeline(self, mock_manager):
        """Test building a complex multi-track timeline"""
        manager, _, mock_conn = mock_manager
        
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_conn.execute.return_value = mock_result
        
        # Create project
        project_id = await manager.create_project("Complex Timeline")
        
        # Add clips on multiple tracks
        clips = [
            # Track 0: Main video track
            TimelineClip(
                id="main_1",
                name="Opening Shot",
                track_index=0,
                start_time=0.0,
                duration=10.0
            ),
            TimelineClip(
                id="main_2",
                name="Main Content",
                track_index=0,
                start_time=10.0,
                duration=30.0
            ),
            # Track 1: B-roll
            TimelineClip(
                id="broll_1",
                name="B-roll 1",
                track_index=1,
                start_time=5.0,
                duration=5.0
            ),
            # Track 2: Graphics
            TimelineClip(
                id="graphic_1",
                name="Lower Third",
                track_index=2,
                start_time=2.0,
                duration=5.0
            ),
        ]
        
        # Add all clips
        for clip in clips:
            await manager.add_clip(project_id, clip)
        
        # Verify all clips were added
        assert mock_conn.execute.call_count >= len(clips) * 2  # Each add = collision check + insert
    
    async def test_collision_detection_scenarios(self, mock_manager):
        """Test various collision scenarios"""
        manager, _, mock_conn = mock_manager
        
        # Scenario 1: Exact overlap
        mock_result1 = MagicMock()
        mock_result1.fetchall.return_value = [("existing",)]
        
        # Scenario 2: No collision
        mock_result2 = MagicMock()
        mock_result2.fetchall.return_value = []
        
        mock_conn.execute.side_effect = [mock_result1, None, None,  # First clip: collision + insert + update
                                          mock_result2, None, None]  # Second clip: no collision + insert + update
        
        # Clip that collides
        clip1 = TimelineClip(
            id="clip_1",
            name="Colliding",
            track_index=0,
            start_time=5.0,
            duration=10.0
        )
        result1 = await manager.add_clip("project_1", clip1)
        assert result1["collisions"] is True
        
        # Clip that doesn't collide
        clip2 = TimelineClip(
            id="clip_2",
            name="Non-colliding",
            track_index=0,
            start_time=20.0,
            duration=5.0
        )
        result2 = await manager.add_clip("project_1", clip2)
        assert not result2["collisions"]


# Pytest configuration
pytestmark = pytest.mark.unit

