"""
Comprehensive tests for Project Manager - Phase 3
Tests all components: templates, bins, media organization, backup, stats
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.project.project_manager import (
    AutoSyncService,
    BinStructureCreator,
    MediaOrganizer,
    ProjectBackupService,
    ProjectFactory,
    ProjectManager,
    ProjectSettingsApplicator,
    ProjectStatsCollector,
    ProjectTemplate,
    TemplateRepository,
    TimelineCreator,
    quick_project_setup,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def mock_resolve():
    """Mock Resolve API"""
    resolve = MagicMock()
    project_manager = MagicMock()
    resolve.GetProjectManager.return_value = project_manager
    return resolve


@pytest.fixture
def mock_project():
    """Mock project"""
    project = MagicMock()
    project.GetName.return_value = "Test Project"
    project.GetTimelineCount.return_value = 2
    return project


@pytest.fixture
def mock_media_pool():
    """Mock media pool"""
    media_pool = MagicMock()
    root_folder = MagicMock()
    media_pool.GetRootFolder.return_value = root_folder
    return media_pool


@pytest.fixture
def mock_timeline():
    """Mock timeline"""
    timeline = MagicMock()
    timeline.GetName.return_value = "Main Timeline"
    return timeline


@pytest.fixture
def temp_backup_dir():
    """Temporary backup directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# ============================================================================
# UNIT TESTS: Data Structures
# ============================================================================


class TestProjectTemplate:
    """Test project template data structure"""

    def test_template_creation(self):
        """Test creating project template"""
        template = ProjectTemplate(
            name="YouTube Video",
            description="Standard YouTube video project",
            timeline_settings={"resolution": "1920x1080", "framerate": "30"},
            bin_structure=["Raw Footage", "B-Roll", "Music"],
            color_presets=["Rec709", "YouTube"],
            default_settings={"working_color_space": "Rec709"},
        )

        assert template.name == "YouTube Video"
        assert template.timeline_settings["resolution"] == "1920x1080"
        assert "B-Roll" in template.bin_structure

    def test_template_color_presets(self):
        """Test template color presets"""
        template = ProjectTemplate(
            name="Test",
            description="Test",
            timeline_settings={},
            bin_structure=[],
            color_presets=["Rec709", "Vibrant", "Natural"],
            default_settings={},
        )

        assert len(template.color_presets) == 3
        assert "Vibrant" in template.color_presets


# ============================================================================
# UNIT TESTS: Template Repository
# ============================================================================


class TestTemplateRepository:
    """Test template repository"""

    def test_get_youtube_template(self):
        """Test getting YouTube template"""
        template = TemplateRepository.get("youtube")
        assert template is not None
        assert template.name == "YouTube Video"
        assert template.timeline_settings["resolution"] == "1920x1080"

    def test_get_social_media_template(self):
        """Test getting social media template"""
        template = TemplateRepository.get("social_media")
        assert template is not None
        assert template.name == "Social Media Pack"
        assert template.timeline_settings["resolution"] == "1080x1920"

    def test_get_podcast_template(self):
        """Test getting podcast template"""
        template = TemplateRepository.get("podcast")
        assert template is not None
        assert template.name == "Podcast Episode"

    def test_template_exists(self):
        """Test checking template existence"""
        assert TemplateRepository.exists("youtube") is True
        assert TemplateRepository.exists("social_media") is True
        assert TemplateRepository.exists("podcast") is True

    def test_template_not_exists(self):
        """Test non-existent template"""
        assert TemplateRepository.exists("nonexistent") is False
        assert TemplateRepository.get("nonexistent") is None

    def test_all_templates_have_bin_structure(self):
        """Test all templates have bin structure"""
        for name, template in TemplateRepository.TEMPLATES.items():
            assert len(template.bin_structure) > 0
            assert all(isinstance(b, str) for b in template.bin_structure)

    def test_all_templates_have_color_presets(self):
        """Test all templates have color presets"""
        for name, template in TemplateRepository.TEMPLATES.items():
            assert len(template.color_presets) > 0


# ============================================================================
# UNIT TESTS: Bin Structure Creator
# ============================================================================


class TestBinStructureCreator:
    """Test bin structure creator"""

    def test_create_bins(self, mock_media_pool):
        """Test creating bin structure"""
        root_folder = MagicMock()
        mock_media_pool.GetRootFolder.return_value = root_folder

        bin_names = ["Raw Footage", "B-Roll", "Music"]
        BinStructureCreator.create(mock_media_pool, root_folder, bin_names)

        assert mock_media_pool.AddSubFolder.call_count == 3

    def test_create_empty_bins(self, mock_media_pool):
        """Test with empty bin list"""
        root_folder = MagicMock()
        BinStructureCreator.create(mock_media_pool, root_folder, [])
        assert mock_media_pool.AddSubFolder.call_count == 0


# ============================================================================
# UNIT TESTS: Settings Applicator
# ============================================================================


class TestProjectSettingsApplicator:
    """Test project settings applicator"""

    def test_apply_settings(self, mock_project):
        """Test applying settings"""
        settings = {"working_color_space": "Rec709", "timeline_format": "HD"}
        ProjectSettingsApplicator.apply(mock_project, settings)

        assert mock_project.SetSetting.call_count == 2

    def test_apply_empty_settings(self, mock_project):
        """Test with empty settings"""
        ProjectSettingsApplicator.apply(mock_project, {})
        assert mock_project.SetSetting.call_count == 0


# ============================================================================
# UNIT TESTS: Timeline Creator
# ============================================================================


class TestTimelineCreator:
    """Test timeline creator"""

    def test_create_default_timeline(self, mock_media_pool):
        """Test creating default timeline"""
        mock_media_pool.CreateEmptyTimeline.return_value = True
        result = TimelineCreator.create_default(mock_media_pool, "TestProject")

        assert result is True
        mock_media_pool.CreateEmptyTimeline.assert_called_once()

    def test_create_timeline_fails(self, mock_media_pool):
        """Test timeline creation failure"""
        mock_media_pool.CreateEmptyTimeline.side_effect = Exception("API Error")
        result = TimelineCreator.create_default(mock_media_pool, "TestProject")

        assert result is False


# ============================================================================
# UNIT TESTS: Project Factory
# ============================================================================


class TestProjectFactory:
    """Test project factory"""

    def test_create_from_template(self, mock_resolve, mock_project, mock_media_pool):
        """Test creating project from template"""
        project_manager = MagicMock()
        project_manager.CreateProject.return_value = mock_project
        mock_resolve.GetProjectManager.return_value = project_manager

        mock_project.GetMediaPool.return_value = mock_media_pool
        root_folder = MagicMock()
        mock_media_pool.GetRootFolder.return_value = root_folder

        factory = ProjectFactory(mock_resolve)
        template = TemplateRepository.get("youtube")

        result = factory.create_from_template(template, "NewProject")

        assert result is True
        project_manager.CreateProject.assert_called_once_with("NewProject")

    def test_create_from_template_fails(self, mock_resolve):
        """Test template creation failure"""
        project_manager = MagicMock()
        project_manager.CreateProject.return_value = None
        mock_resolve.GetProjectManager.return_value = project_manager

        factory = ProjectFactory(mock_resolve)
        template = TemplateRepository.get("youtube")

        result = factory.create_from_template(template, "NewProject")

        assert result is False


# ============================================================================
# UNIT TESTS: Media Organizer
# ============================================================================


class TestMediaOrganizer:
    """Test media organizer"""

    def test_classify_clips_video(self):
        """Test classifying video clips"""
        video_clip = MagicMock()
        video_clip.GetClipProperty.return_value = "VIDEO"

        organized = MediaOrganizer._classify_clips([video_clip])

        assert len(organized["video"]) == 1
        assert len(organized["audio"]) == 0

    def test_classify_clips_audio(self):
        """Test classifying audio clips"""
        audio_clip = MagicMock()
        audio_clip.GetClipProperty.return_value = "AUDIO"

        organized = MediaOrganizer._classify_clips([audio_clip])

        assert len(organized["audio"]) == 1
        assert len(organized["video"]) == 0

    def test_classify_clips_mixed(self):
        """Test classifying mixed clips"""
        video_clip = MagicMock()
        video_clip.GetClipProperty.return_value = "VIDEO"

        audio_clip = MagicMock()
        audio_clip.GetClipProperty.return_value = "AUDIO"

        image_clip = MagicMock()
        image_clip.GetClipProperty.return_value = "IMAGE"

        organized = MediaOrganizer._classify_clips([video_clip, audio_clip, image_clip])

        assert len(organized["video"]) == 1
        assert len(organized["audio"]) == 1
        assert len(organized["image"]) == 1

    def test_organize_media_success(self, mock_project, mock_media_pool):
        """Test organizing media"""
        mock_project.GetMediaPool.return_value = mock_media_pool
        root_folder = MagicMock()
        root_folder.GetClipList.return_value = []
        mock_media_pool.GetRootFolder.return_value = root_folder

        result = MediaOrganizer.organize(mock_project, auto_organize=False)

        assert result["success"] is True


# ============================================================================
# UNIT TESTS: Auto Sync Service
# ============================================================================


class TestAutoSyncService:
    """Test auto sync service"""

    def test_sync_success(self, mock_project, mock_timeline):
        """Test successful sync"""
        mock_project.GetCurrentTimeline.return_value = mock_timeline

        result = AutoSyncService.sync(mock_project)

        assert result["success"] is True

    def test_sync_no_timeline(self, mock_project):
        """Test sync with no active timeline"""
        mock_project.GetCurrentTimeline.return_value = None

        result = AutoSyncService.sync(mock_project)

        assert result["success"] is False


# ============================================================================
# UNIT TESTS: Project Backup Service
# ============================================================================


class TestProjectBackupService:
    """Test project backup service"""

    def test_backup_success(self, mock_project, temp_backup_dir):
        """Test successful backup"""
        mock_project.GetName.return_value = "TestProject"
        mock_project.ExportProject.return_value = True

        result = ProjectBackupService.backup(mock_project, temp_backup_dir)

        assert result is True

    def test_backup_no_export_support(self, mock_project, temp_backup_dir):
        """Test backup with no export support"""
        mock_project.GetName.return_value = "TestProject"
        mock_project.ExportProject = None

        result = ProjectBackupService.backup(mock_project, temp_backup_dir)

        assert result is False

    def test_backup_creates_directory(self, mock_project, temp_backup_dir):
        """Test backup creates directory"""
        mock_project.GetName.return_value = "TestProject"
        mock_project.ExportProject.return_value = True

        ProjectBackupService.backup(mock_project, temp_backup_dir)

        assert len(list(temp_backup_dir.iterdir())) > 0


# ============================================================================
# UNIT TESTS: Project Stats Collector
# ============================================================================


class TestProjectStatsCollector:
    """Test project stats collector"""

    def test_collect_stats(self, mock_project, mock_media_pool):
        """Test collecting project statistics"""
        mock_project.GetMediaPool.return_value = mock_media_pool
        root_folder = MagicMock()
        root_folder.GetClipList.return_value = [MagicMock(), MagicMock()]
        root_folder.GetSubFolderList.return_value = [MagicMock()]
        mock_media_pool.GetRootFolder.return_value = root_folder

        stats = ProjectStatsCollector.collect(mock_project)

        assert stats["name"] == "Test Project"
        assert stats["clip_count"] == 2
        assert stats["subfolder_count"] == 1

    def test_collect_stats_empty_project(self, mock_project, mock_media_pool):
        """Test collecting stats for empty project"""
        mock_project.GetMediaPool.return_value = mock_media_pool
        root_folder = MagicMock()
        root_folder.GetClipList.return_value = []
        root_folder.GetSubFolderList.return_value = []
        mock_media_pool.GetRootFolder.return_value = root_folder

        stats = ProjectStatsCollector.collect(mock_project)

        assert stats["clip_count"] == 0
        assert stats["subfolder_count"] == 0


# ============================================================================
# INTEGRATION TESTS: Project Manager
# ============================================================================


class TestProjectManagerIntegration:
    """Integration tests for project manager"""

    def test_create_from_template_workflow(self, mock_resolve):
        """Test complete project creation workflow"""
        project_manager_mock = MagicMock()
        project = MagicMock()
        project.GetMediaPool.return_value = MagicMock()
        project.GetMediaPool().GetRootFolder.return_value = MagicMock()

        project_manager_mock.CreateProject.return_value = project
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        pm = ProjectManager(mock_resolve)
        result = pm.create_from_template("youtube", "NewYouTubeProject")

        assert result is True

    def test_organize_media_workflow(self, mock_resolve, mock_project, mock_media_pool):
        """Test media organization workflow"""
        project_manager_mock = MagicMock()
        project_manager_mock.GetCurrentProject.return_value = mock_project
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        mock_project.GetMediaPool.return_value = mock_media_pool
        root_folder = MagicMock()
        root_folder.GetClipList.return_value = []
        mock_media_pool.GetRootFolder.return_value = root_folder

        pm = ProjectManager(mock_resolve)
        result = pm.organize_media_bins()

        assert result["success"] is True

    def test_get_project_stats_workflow(self, mock_resolve, mock_project, mock_media_pool):
        """Test project stats collection workflow"""
        project_manager_mock = MagicMock()
        project_manager_mock.GetCurrentProject.return_value = mock_project
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        mock_project.GetMediaPool.return_value = mock_media_pool
        root_folder = MagicMock()
        root_folder.GetClipList.return_value = [MagicMock()]
        root_folder.GetSubFolderList.return_value = []
        mock_media_pool.GetRootFolder.return_value = root_folder

        pm = ProjectManager(mock_resolve)
        stats = pm.get_project_stats()

        assert "name" in stats
        assert stats["clip_count"] == 1

    def test_backup_project_workflow(self, mock_resolve, mock_project, temp_backup_dir):
        """Test project backup workflow"""
        project_manager_mock = MagicMock()
        project_manager_mock.GetCurrentProject.return_value = mock_project
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        mock_project.GetName.return_value = "TestProject"
        mock_project.ExportProject.return_value = True

        pm = ProjectManager(mock_resolve)
        result = pm.backup_project(temp_backup_dir)

        assert result is True


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestProjectManagerEdgeCases:
    """Test edge cases"""

    def test_create_from_nonexistent_template(self, mock_resolve):
        """Test creating from non-existent template"""
        pm = ProjectManager(mock_resolve)
        result = pm.create_from_template("invalid_template", "Project")

        assert result is False

    def test_organize_with_no_active_project(self, mock_resolve):
        """Test organize with no active project"""
        project_manager_mock = MagicMock()
        project_manager_mock.GetCurrentProject.return_value = None
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        pm = ProjectManager(mock_resolve)
        result = pm.organize_media_bins()

        assert result["success"] is False

    def test_backup_with_no_active_project(self, mock_resolve, temp_backup_dir):
        """Test backup with no active project"""
        project_manager_mock = MagicMock()
        project_manager_mock.GetCurrentProject.return_value = None
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        pm = ProjectManager(mock_resolve)
        result = pm.backup_project(temp_backup_dir)

        assert result is False

    def test_get_stats_with_no_active_project(self, mock_resolve):
        """Test get stats with no active project"""
        project_manager_mock = MagicMock()
        project_manager_mock.GetCurrentProject.return_value = None
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        pm = ProjectManager(mock_resolve)
        result = pm.get_project_stats()

        assert result == {}


# ============================================================================
# TEMPLATE CORRECTNESS TESTS
# ============================================================================


class TestTemplateCorrectness:
    """Test template correctness"""

    def test_youtube_template_structure(self):
        """Test YouTube template has correct structure"""
        template = TemplateRepository.get("youtube")

        assert template.timeline_settings["resolution"] == "1920x1080"
        assert template.timeline_settings["framerate"] == "30"
        assert "Raw Footage" in template.bin_structure

    def test_social_media_template_structure(self):
        """Test social media template for vertical video"""
        template = TemplateRepository.get("social_media")

        assert template.timeline_settings["resolution"] == "1080x1920"
        assert "Vertical Clips" in template.bin_structure

    def test_podcast_template_structure(self):
        """Test podcast template structure"""
        template = TemplateRepository.get("podcast")

        assert "Audio Files" in template.bin_structure
        assert "Raw Footage" in template.bin_structure


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestProjectManagerPerformance:
    """Test performance characteristics"""

    def test_batch_template_lookups(self):
        """Test batch template lookups"""
        for i in range(100):
            template = TemplateRepository.get("youtube")
            assert template is not None

    def test_batch_media_classification(self):
        """Test batch media classification"""
        clips = []
        for i in range(10):
            clip = MagicMock()
            clip.GetClipProperty.return_value = "VIDEO" if i % 2 == 0 else "AUDIO"
            clips.append(clip)

        for _ in range(10):
            organized = MediaOrganizer._classify_clips(clips)
            assert len(organized) == 4

    def test_quick_project_setup(self, mock_resolve):
        """Test quick project setup function"""
        project_manager_mock = MagicMock()
        project = MagicMock()
        project.GetMediaPool.return_value = MagicMock()
        project.GetMediaPool().GetRootFolder.return_value = MagicMock()

        project_manager_mock.CreateProject.return_value = project
        mock_resolve.GetProjectManager.return_value = project_manager_mock

        result = quick_project_setup(mock_resolve, "youtube", "QuickProject")
        assert result is True
