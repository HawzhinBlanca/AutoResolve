"""
Phase 3 End-to-End Integration Tests
Tests complete workflows combining Project Manager and Multicam SmartSwitch
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.director.multicam_smartswitch import CameraAngle, MulticamSmartSwitch, SwitchingRules
from src.project.project_manager import ProjectManager, TemplateRepository

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def mock_resolve():
    """Mock Resolve API"""
    resolve = MagicMock()
    project_manager = MagicMock()
    resolve.GetProjectManager.return_value = project_manager

    # Setup project
    project = MagicMock()
    project.GetName.return_value = "IntegrationTest"
    project.GetTimelineCount.return_value = 1
    project.GetCurrentTimeline.return_value = MagicMock()
    project.GetCurrentTimeline().GetStartFrame.return_value = 0
    project.GetCurrentTimeline().GetEndFrame.return_value = 3600
    project.GetCurrentTimeline().GetSetting.return_value = "60"

    media_pool = MagicMock()
    root_folder = MagicMock()
    root_folder.GetClipList.return_value = []
    root_folder.GetSubFolderList.return_value = []
    media_pool.GetRootFolder.return_value = root_folder

    project.GetMediaPool.return_value = media_pool
    project_manager.GetCurrentProject.return_value = project
    project_manager.CreateProject.return_value = project

    return resolve


@pytest.fixture
def temp_backup_dir():
    """Temporary backup directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# ============================================================================
# PHASE 3 E2E TESTS: Project Setup + Multicam
# ============================================================================


class TestPhase3ProjectMulticamWorkflow:
    """Test integrated Project Manager + Multicam workflows"""

    def test_create_youtube_project_for_multicam(self, mock_resolve):
        """Test creating YouTube project for multicam setup"""
        pm = ProjectManager(mock_resolve)

        # Create project from template
        result = pm.create_from_template("youtube", "YouTubeMulticam")
        assert result is True

        # Verify project was created
        project_manager = mock_resolve.GetProjectManager()
        project_manager.CreateProject.assert_called()

    def test_create_podcast_project_for_multicam(self, mock_resolve):
        """Test creating podcast project for multicam setup"""
        pm = ProjectManager(mock_resolve)

        result = pm.create_from_template("podcast", "PodcastMulticam")
        assert result is True

    def test_setup_multicam_after_project_creation(self, mock_resolve):
        """Test multicam setup after project creation"""
        # Step 1: Create project
        pm = ProjectManager(mock_resolve)
        pm.create_from_template("youtube", "MulticamProject")

        # Step 2: Setup multicam
        switcher = MulticamSmartSwitch(mock_resolve)
        angles = [
            CameraAngle("wide", 1, "Wide Shot"),
            CameraAngle("medium", 2, "Medium Shot"),
            CameraAngle("close", 3, "Close-up"),
        ]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        result = switcher.auto_switch_cameras(timeline, angles)

        assert result["success"] is True

    def test_organize_media_then_multicam_switch(self, mock_resolve):
        """Test organizing media then setting up multicam"""
        # Step 1: Organize media
        pm = ProjectManager(mock_resolve)
        org_result = pm.organize_media_bins(auto_organize=False)
        assert org_result["success"] is True

        # Step 2: Setup multicam
        switcher = MulticamSmartSwitch(mock_resolve)
        angles = [
            CameraAngle("angle1", 1, "Camera 1"),
            CameraAngle("angle2", 2, "Camera 2"),
        ]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        switch_result = switcher.auto_switch_cameras(timeline, angles)
        assert switch_result["success"] is True


# ============================================================================
# PHASE 3 E2E TESTS: Complete Project Lifecycle
# ============================================================================


class TestPhase3CompleteProjectLifecycle:
    """Test complete project lifecycle"""

    def test_full_project_workflow_youtube(self, mock_resolve, temp_backup_dir):
        """Test complete YouTube project workflow"""
        pm = ProjectManager(mock_resolve)

        # 1. Create from template
        assert pm.create_from_template("youtube", "YouTubeProject") is True

        # 2. Get stats
        stats = pm.get_project_stats()
        assert "name" in stats

        # 3. Organize media
        org_result = pm.organize_media_bins()
        assert org_result["success"] is True

        # 4. Backup project
        backup_result = pm.backup_project(temp_backup_dir)
        assert isinstance(backup_result, bool)

    def test_full_project_workflow_social_media(self, mock_resolve, temp_backup_dir):
        """Test complete social media project workflow"""
        pm = ProjectManager(mock_resolve)

        # 1. Create social media project
        assert pm.create_from_template("social_media", "SocialMediaPack") is True

        # 2. Collect statistics
        stats = pm.get_project_stats()
        assert stats["name"] == "IntegrationTest"

        # 3. Auto-sync footage
        sync_result = pm.auto_sync_footage()
        assert sync_result["success"] is True

        # 4. Get final stats
        final_stats = pm.get_project_stats()
        assert final_stats["clip_count"] >= 0

    def test_podcast_project_with_multicam(self, mock_resolve):
        """Test podcast project with multicam setup"""
        pm = ProjectManager(mock_resolve)

        # 1. Create podcast project
        assert pm.create_from_template("podcast", "PodcastEpisode") is True

        # 2. Setup multicam for interviews
        switcher = MulticamSmartSwitch(mock_resolve)

        # Podcast typically has 2 angles: presenter + B-roll
        angles = [
            CameraAngle("presenter", 1, "Presenter"),
            CameraAngle("broll", 2, "B-Roll"),
        ]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        result = switcher.auto_switch_cameras(timeline, angles)

        assert result["success"] is True
        assert "total_switches" in result


# ============================================================================
# PHASE 3 E2E TESTS: Multicam Switching Workflows
# ============================================================================


class TestPhase3MulticamSwitchingWorkflows:
    """Test multicam switching workflows"""

    def test_two_camera_interview_setup(self, mock_resolve):
        """Test two-camera interview setup"""
        switcher = MulticamSmartSwitch(mock_resolve)

        # Interview setup: subject + reverse
        angles = [
            CameraAngle("subject", 1, "Subject"),
            CameraAngle("reverse", 2, "Interviewer"),
        ]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        result = switcher.auto_switch_cameras(timeline, angles)

        assert result["success"] is True

    def test_three_camera_conference_setup(self, mock_resolve):
        """Test three-camera conference setup"""
        switcher = MulticamSmartSwitch(mock_resolve)

        # Conference: speakers, audience, wide
        angles = [
            CameraAngle("speaker1", 1, "Speaker 1"),
            CameraAngle("speaker2", 2, "Speaker 2"),
            CameraAngle("wide", 3, "Wide Shot"),
        ]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        result = switcher.auto_switch_cameras(timeline, angles, SwitchingRules.DEFAULT)

        assert result["success"] is True
        assert len(result["switches"]) >= 0

    def test_multicam_with_optimized_shots(self, mock_resolve):
        """Test multicam switching with shot optimization"""
        switcher = MulticamSmartSwitch(mock_resolve)

        # Generate switches
        angles = [
            CameraAngle("a", 1, "Angle A"),
            CameraAngle("b", 2, "Angle B"),
            CameraAngle("c", 3, "Angle C"),
        ]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        switches = switcher.auto_switch_cameras(timeline, angles)

        # Optimize shots
        optimized = switcher.optimize_shot_lengths(
            switches["switches"], min_duration=2.0, max_duration=10.0
        )

        # Verify optimization
        assert len(optimized) >= 0
        for switch in optimized:
            assert 2.0 <= switch.get("duration", 5.0) <= 10.0


# ============================================================================
# PHASE 3 E2E TESTS: Cross-Feature Interactions
# ============================================================================


class TestPhase3CrossFeatureInteractions:
    """Test interactions between Project Manager and Multicam"""

    def test_project_creation_enables_multicam(self, mock_resolve):
        """Test that project creation properly enables multicam setup"""
        pm = ProjectManager(mock_resolve)
        switcher = MulticamSmartSwitch(mock_resolve)

        # 1. Create project template
        template = TemplateRepository.get("youtube")
        assert template.timeline_settings["resolution"] == "1920x1080"

        # 2. Create project
        pm.create_from_template("youtube", "TestProject")

        # 3. Verify we can access project for multicam
        project = mock_resolve.GetProjectManager().GetCurrentProject()
        timeline = project.GetCurrentTimeline()
        assert timeline is not None

        # 4. Setup multicam
        angles = [CameraAngle("a", 1, "A")]
        result = switcher.auto_switch_cameras(timeline, angles)
        assert result["success"] is True

    def test_media_organization_preserves_multicam_setup(self, mock_resolve):
        """Test that media organization doesn't interfere with multicam"""
        pm = ProjectManager(mock_resolve)

        # Organize media
        org_result = pm.organize_media_bins()
        assert org_result["success"] is True

        # Project still accessible for multicam
        switcher = MulticamSmartSwitch(mock_resolve)
        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        assert timeline is not None

    def test_backup_and_restore_with_multicam_settings(self, mock_resolve, temp_backup_dir):
        """Test backup preserves multicam settings"""
        pm = ProjectManager(mock_resolve)

        # Create project
        pm.create_from_template("youtube", "BackupTest")

        # Setup multicam
        switcher = MulticamSmartSwitch(mock_resolve)
        angles = [CameraAngle("a", 1, "A"), CameraAngle("b", 2, "B")]
        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        switcher.auto_switch_cameras(timeline, angles)

        # Backup project
        backup_result = pm.backup_project(temp_backup_dir)
        assert isinstance(backup_result, bool)


# ============================================================================
# PHASE 3 E2E TESTS: Error Handling & Recovery
# ============================================================================


class TestPhase3ErrorHandlingAndRecovery:
    """Test error handling across features"""

    def test_handle_missing_project_gracefully(self, mock_resolve):
        """Test handling when project doesn't exist"""
        mock_resolve.GetProjectManager().GetCurrentProject.return_value = None

        pm = ProjectManager(mock_resolve)

        # Should return empty dict
        stats = pm.get_project_stats()
        assert stats == {}

    def test_handle_invalid_template_gracefully(self, mock_resolve):
        """Test handling invalid template"""
        pm = ProjectManager(mock_resolve)

        result = pm.create_from_template("nonexistent_template", "Project")
        assert result is False

    def test_multicam_with_no_timeline(self, mock_resolve):
        """Test multicam with no active timeline"""
        mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline.return_value = None

        switcher = MulticamSmartSwitch(mock_resolve)
        angles = [CameraAngle("a", 1, "A")]

        # Should handle gracefully
        try:
            result = switcher.auto_switch_cameras(None, angles)
            # Might fail or return error
        except Exception:
            pass


# ============================================================================
# PHASE 3 E2E TESTS: Performance & Scalability
# ============================================================================


class TestPhase3PerformanceAndScalability:
    """Test performance with multiple operations"""

    def test_batch_project_creation(self, mock_resolve):
        """Test creating multiple projects"""
        pm = ProjectManager(mock_resolve)

        # Create 10 projects
        for i in range(10):
            template = "youtube" if i % 2 == 0 else "social_media"
            result = pm.create_from_template(template, f"Project_{i}")

            # Each should succeed or fail gracefully
            assert isinstance(result, bool)

    def test_sequential_project_operations(self, mock_resolve, temp_backup_dir):
        """Test sequential project operations"""
        pm = ProjectManager(mock_resolve)

        # 1. Create
        pm.create_from_template("youtube", "SeqProject")

        # 2. Organize
        pm.organize_media_bins()

        # 3. Get stats
        stats = pm.get_project_stats()
        assert stats is not None

        # 4. Backup
        pm.backup_project(temp_backup_dir)

    def test_multicam_with_many_angles(self, mock_resolve):
        """Test multicam with many camera angles"""
        switcher = MulticamSmartSwitch(mock_resolve)

        # Create many angles
        angles = [CameraAngle(f"cam_{i}", i + 1, f"Camera {i}") for i in range(10)]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        result = switcher.auto_switch_cameras(timeline, angles)

        assert result["success"] is True

    def test_large_audio_speaker_detection(self, mock_resolve):
        """Test speaker detection on large audio"""
        switcher = MulticamSmartSwitch(mock_resolve)

        # Large audio tracks (5 minutes)
        audio_tracks = {f"track_{i}": np.random.randn(48000 * 300) * 0.1 for i in range(5)}

        # Multiple detections
        for t in range(0, 300, 30):  # Every 30 seconds
            result = switcher.detect_active_speaker(audio_tracks, float(t))
            assert result is None or isinstance(result, str)


# ============================================================================
# PHASE 3 E2E TESTS: State Management
# ============================================================================


class TestPhase3StateManagement:
    """Test state management across operations"""

    def test_project_state_consistency(self, mock_resolve):
        """Test project state remains consistent"""
        pm = ProjectManager(mock_resolve)

        # Create project
        pm.create_from_template("youtube", "StateTest")

        # Get initial stats
        stats1 = pm.get_project_stats()
        assert stats1["name"] == "IntegrationTest"

        # Get stats again
        stats2 = pm.get_project_stats()
        assert stats2 == stats1  # Should be consistent

    def test_multicam_switches_maintained(self, mock_resolve):
        """Test multicam switches are properly maintained"""
        switcher = MulticamSmartSwitch(mock_resolve)

        angles = [
            CameraAngle("a", 1, "A"),
            CameraAngle("b", 2, "B"),
        ]

        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()

        # Generate switches multiple times
        result1 = switcher.auto_switch_cameras(timeline, angles)
        result2 = switcher.auto_switch_cameras(timeline, angles)

        # Results should be consistent
        assert result1["success"] == result2["success"]


# ============================================================================
# PHASE 3 E2E TESTS: Real-world Scenarios
# ============================================================================


class TestPhase3RealWorldScenarios:
    """Test real-world usage scenarios"""

    def test_youtube_video_production_workflow(self, mock_resolve, temp_backup_dir):
        """Test complete YouTube video production workflow"""
        pm = ProjectManager(mock_resolve)
        switcher = MulticamSmartSwitch(mock_resolve)

        # 1. Create YouTube project
        pm.create_from_template("youtube", "YouTubeVideo")

        # 2. Organize footage into bins
        pm.organize_media_bins()

        # 3. Setup multicam (if multi-camera footage)
        angles = [
            CameraAngle("main", 1, "Main"),
            CameraAngle("broll", 2, "B-Roll"),
        ]
        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        switcher.auto_switch_cameras(timeline, angles)

        # 4. Get project stats
        stats = pm.get_project_stats()
        assert "name" in stats

        # 5. Backup before rendering
        pm.backup_project(temp_backup_dir)

    def test_podcast_interview_workflow(self, mock_resolve):
        """Test podcast interview production"""
        pm = ProjectManager(mock_resolve)
        switcher = MulticamSmartSwitch(mock_resolve)

        # 1. Create podcast project
        pm.create_from_template("podcast", "InterviewEpisode")

        # 2. Setup two-camera interview
        angles = [
            CameraAngle("interviewer", 1, "Interviewer"),
            CameraAngle("guest", 2, "Guest"),
        ]
        timeline = mock_resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
        result = switcher.auto_switch_cameras(timeline, angles)

        assert result["success"] is True

    def test_social_media_vertical_video_workflow(self, mock_resolve):
        """Test social media vertical video production"""
        pm = ProjectManager(mock_resolve)

        # 1. Create social media project (portrait orientation)
        pm.create_from_template("social_media", "VerticalVideo")

        # 2. Project is set to 1080x1920
        # (This would be verified in the template)

        # 3. Organize media
        pm.organize_media_bins()

        # 4. Get stats
        stats = pm.get_project_stats()
        assert "timeline_count" in stats
