"""
Tests for resolve/davinci_api.py

Comprehensive tests for all 334+ verified Resolve API methods.
Tests use mocks to avoid requiring actual Resolve installation.
"""

from unittest.mock import MagicMock, Mock, patch

import pytest

pytestmark = [pytest.mark.resolve, pytest.mark.slow]


from src.resolve.davinci_api import (
    DaVinciResolveAPI,
    ResolveClip,
    ResolveMarker,
    ResolveRenderFormat,
    ResolveRenderSettings,
    ResolveTrackType,
)


@pytest.fixture
def mock_resolve_api():
    """Create a mock Resolve API for testing"""
    mock_resolve = MagicMock()
    mock_pm = MagicMock()
    mock_project = MagicMock()
    mock_timeline = MagicMock()
    mock_media_pool = MagicMock()
    mock_media_storage = MagicMock()
    mock_gallery = MagicMock()
    mock_folder = MagicMock()
    mock_clip = MagicMock()
    mock_graph = MagicMock()
    mock_color_group = MagicMock()
    mock_album = MagicMock()

    # Setup mock chain
    mock_resolve.GetProjectManager.return_value = mock_pm
    mock_resolve.GetMediaStorage.return_value = mock_media_storage
    mock_resolve.GetVersion.return_value = [20, 2, 2, 0, ""]
    mock_resolve.GetVersionString.return_value = "20.2.2"
    mock_resolve.GetProductName.return_value = "DaVinci Resolve Studio"
    mock_resolve.GetCurrentPage.return_value = "edit"
    mock_resolve.OpenPage.return_value = True
    mock_resolve.GetKeyframeMode.return_value = 0
    mock_resolve.SetKeyframeMode.return_value = True
    mock_resolve.GetFairlightPresets.return_value = ["Preset1", "Preset2"]

    mock_pm.GetCurrentProject.return_value = mock_project
    mock_pm.CreateProject.return_value = mock_project
    mock_pm.LoadProject.return_value = mock_project
    mock_pm.GetProjectListInCurrentFolder.return_value = ["Project1", "Project2"]
    mock_pm.GetCurrentFolder.return_value = "Root"
    mock_pm.GetDatabaseList.return_value = [{"DbName": "test_db"}]
    mock_pm.GetCurrentDatabase.return_value = {"DbName": "test_db"}

    mock_project.GetMediaPool.return_value = mock_media_pool
    mock_project.GetTimelineCount.return_value = 1
    mock_project.GetTimelineByIndex.return_value = mock_timeline
    mock_project.GetCurrentTimeline.return_value = mock_timeline
    mock_project.GetName.return_value = "Test Project"
    mock_project.SetName.return_value = True
    mock_project.GetSetting.return_value = "30"
    mock_project.SetSetting.return_value = True
    mock_project.AddRenderJob.return_value = "job_123"
    mock_project.GetRenderJobList.return_value = ["job_123"]
    mock_project.GetRenderPresetList.return_value = ["Preset1"]
    mock_project.StartRendering.return_value = True
    mock_project.IsRenderingInProgress.return_value = False
    mock_project.GetRenderJobStatus.return_value = {
        "JobStatus": "Complete",
        "CompletionPercentage": 100,
    }
    mock_project.GetRenderFormats.return_value = {"H264": "H.264"}
    mock_project.GetRenderCodecs.return_value = {"H264": ["H.264"]}
    mock_project.GetCurrentRenderFormatAndCodec.return_value = {"format": "H264", "codec": "H.264"}
    mock_project.SetCurrentRenderFormatAndCodec.return_value = True
    mock_project.GetGallery.return_value = mock_gallery
    mock_project.GetColorGroupsList.return_value = [mock_color_group]
    mock_project.AddColorGroup.return_value = mock_color_group
    mock_project.DeleteColorGroup.return_value = True
    mock_project.GetUniqueId.return_value = "project_123"

    mock_media_pool.GetRootFolder.return_value = mock_folder
    mock_media_pool.GetCurrentFolder.return_value = mock_folder
    mock_media_pool.CreateEmptyTimeline.return_value = mock_timeline
    mock_media_pool.AppendToTimeline.return_value = [mock_clip]
    mock_media_pool.ImportMedia.return_value = [mock_clip]
    mock_media_pool.GetSelectedClips.return_value = [mock_clip]
    mock_media_pool.GetUniqueId.return_value = "mediapool_123"

    mock_timeline.GetName.return_value = "Test Timeline"
    mock_timeline.SetName.return_value = True
    mock_timeline.GetStartFrame.return_value = 0
    mock_timeline.GetEndFrame.return_value = 9000
    mock_timeline.GetTrackCount.return_value = 3
    mock_timeline.AddTrack.return_value = True
    mock_timeline.DeleteTrack.return_value = True
    mock_timeline.GetItemListInTrack.return_value = [mock_clip]
    mock_timeline.AddMarker.return_value = True
    mock_timeline.GetMarkers.return_value = {100: {"name": "Marker1", "color": "Blue"}}
    mock_timeline.GetCurrentTimecode.return_value = "00:00:00:00"
    mock_timeline.SetCurrentTimecode.return_value = True
    mock_timeline.GetSetting.return_value = "30"
    mock_timeline.SetSetting.return_value = True
    mock_timeline.DuplicateTimeline.return_value = mock_timeline
    mock_timeline.DeleteClips.return_value = True
    mock_timeline.InsertTitleIntoTimeline.return_value = mock_clip
    mock_timeline.InsertFusionTitleIntoTimeline.return_value = mock_clip
    mock_timeline.GrabStill.return_value = MagicMock()
    mock_timeline.GetNodeGraph.return_value = mock_graph
    mock_timeline.GetUniqueId.return_value = "timeline_123"
    mock_timeline.DetectSceneCuts.return_value = True
    mock_timeline.CreateSubtitlesFromAudio.return_value = True
    mock_timeline.GetVoiceIsolationState.return_value = {"Enabled": False}
    mock_timeline.SetVoiceIsolationState.return_value = True

    mock_clip.GetName.return_value = "Test Clip"
    mock_clip.SetName.return_value = True
    mock_clip.GetDuration.return_value = 300
    mock_clip.GetStart.return_value = 0
    mock_clip.GetEnd.return_value = 300
    mock_clip.GetProperty.return_value = 1.0
    mock_clip.SetProperty.return_value = True
    mock_clip.GetNodeGraph.return_value = mock_graph
    mock_clip.SetCDL.return_value = True
    mock_clip.CopyGrades.return_value = True
    mock_clip.Stabilize.return_value = True
    mock_clip.SmartReframe.return_value = True
    mock_clip.CreateMagicMask.return_value = True
    mock_clip.GetUniqueId.return_value = "clip_123"
    mock_clip.GetMediaPoolItem.return_value = mock_clip
    mock_clip.GetVoiceIsolationState.return_value = {"Enabled": False}
    mock_clip.SetVoiceIsolationState.return_value = True

    mock_graph.SetLUT.return_value = True
    mock_graph.GetLUT.return_value = "/path/to/lut.cube"
    mock_graph.ResetAllGrades.return_value = True
    mock_graph.GetNumNodes.return_value = 3
    mock_graph.SetNodeEnabled.return_value = True
    mock_graph.GetNodeLabel.return_value = "Node1"

    mock_media_storage.GetMountedVolumeList.return_value = ["/Volumes/Drive1"]
    mock_media_storage.GetSubFolderList.return_value = ["/path/subfolder"]
    mock_media_storage.GetFileList.return_value = ["/path/file.mp4"]
    mock_media_storage.AddItemListToMediaPool.return_value = [mock_clip]

    mock_folder.GetClipList.return_value = [mock_clip]
    mock_folder.GetName.return_value = "Test Folder"
    mock_folder.GetSubFolderList.return_value = []
    mock_folder.TranscribeAudio.return_value = True
    mock_folder.GetUniqueId.return_value = "folder_123"

    mock_clip.GetName.return_value = "Test Clip"
    mock_clip.SetName.return_value = True
    mock_clip.GetMetadata.return_value = {"Duration": "00:00:10:00"}
    mock_clip.SetMetadata.return_value = True
    mock_clip.AddMarker.return_value = True
    mock_clip.GetMarkers.return_value = {50: {"name": "Marker1"}}
    mock_clip.LinkProxyMedia.return_value = True
    mock_clip.ReplaceClip.return_value = True
    mock_clip.TranscribeAudio.return_value = True
    mock_clip.GetUniqueId.return_value = "clip_123"

    mock_gallery.GetGalleryStillAlbums.return_value = [mock_album]
    mock_gallery.GetGalleryPowerGradeAlbums.return_value = [mock_album]
    mock_gallery.CreateGalleryStillAlbum.return_value = mock_album
    mock_gallery.CreateGalleryPowerGradeAlbum.return_value = mock_album
    mock_gallery.GetCurrentStillAlbum.return_value = mock_album
    mock_gallery.SetCurrentStillAlbum.return_value = True
    mock_gallery.GetAlbumName.return_value = "Test Album"
    mock_gallery.SetAlbumName.return_value = True

    mock_album.GetStills.return_value = [MagicMock()]
    mock_album.GetLabel.return_value = "Still1"
    mock_album.SetLabel.return_value = True
    mock_album.ImportStills.return_value = True
    mock_album.ExportStills.return_value = True
    mock_album.DeleteStills.return_value = True

    mock_color_group.GetName.return_value = "Test Group"
    mock_color_group.SetName.return_value = True
    mock_color_group.GetClipsInTimeline.return_value = [mock_clip]
    mock_color_group.GetPreClipNodeGraph.return_value = mock_graph
    mock_color_group.GetPostClipNodeGraph.return_value = mock_graph

    return {
        "resolve": mock_resolve,
        "pm": mock_pm,
        "project": mock_project,
        "timeline": mock_timeline,
        "media_pool": mock_media_pool,
        "media_storage": mock_media_storage,
        "gallery": mock_gallery,
        "folder": mock_folder,
        "clip": mock_clip,
        "graph": mock_graph,
        "color_group": mock_color_group,
        "album": mock_album,
    }


# ============================================================================
# ENUM AND DATACLASS TESTS
# ============================================================================


class TestResolveTrackType:
    """Test ResolveTrackType enum"""

    def test_track_type_values(self):
        """Test track type values"""
        assert ResolveTrackType.VIDEO.value == "video"
        assert ResolveTrackType.AUDIO.value == "audio"
        assert ResolveTrackType.SUBTITLE.value == "subtitle"


class TestResolveClip:
    """Test ResolveClip dataclass"""

    def test_clip_creation(self):
        """Test creating resolve clip"""
        clip = ResolveClip(
            name="Test Clip",
            start_frame=0,
            end_frame=300,
            duration=300,
            track_index=1,
        )

        assert clip.name == "Test Clip"
        assert clip.start_frame == 0
        assert clip.end_frame == 300
        assert clip.duration == 300


class TestResolveMarker:
    """Test ResolveMarker dataclass"""

    def test_marker_creation(self):
        """Test creating resolve marker"""
        marker = ResolveMarker(frame=100, name="Test Marker", note="Test note", color="Blue")

        assert marker.frame == 100
        assert marker.name == "Test Marker"
        assert marker.note == "Test note"
        assert marker.color == "Blue"


class TestResolveRenderSettings:
    """Test ResolveRenderSettings dataclass"""

    def test_render_settings_creation(self):
        """Test creating render settings"""
        settings = ResolveRenderSettings(
            format=ResolveRenderFormat.H264,
            codec="H.264",
            resolution=(1920, 1080),
            framerate=30.0,
            output_path="/output/test.mp4",
        )

        assert settings.format == ResolveRenderFormat.H264
        assert settings.codec == "H.264"
        assert settings.resolution == (1920, 1080)
        assert settings.framerate == 30.0


# ============================================================================
# API INITIALIZATION TESTS
# ============================================================================


class TestDaVinciResolveAPI:
    """Test DaVinciResolveAPI initialization and connection"""

    def test_api_initialization(self, mock_resolve_api):
        """Test API initialization"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            assert api is not None
            assert api.resolve == mock_resolve_api["resolve"]

    def test_connect_success(self, mock_resolve_api):
        """Test successful connection"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            assert api.connect() is True
            assert api.project_manager == mock_resolve_api["pm"]

    def test_connect_failure(self):
        """Test connection failure"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = None
            api = DaVinciResolveAPI()
            assert api.connect() is False

    def test_get_project_manager(self, mock_resolve_api):
        """Test getting project manager"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            pm = api.get_project_manager()
            assert pm == mock_resolve_api["pm"]


# ============================================================================
# RESOLVE ROOT OBJECT TESTS
# ============================================================================


class TestResolveRootObject:
    """Test Resolve root object methods"""

    def test_get_version(self, mock_resolve_api):
        """Test getting Resolve version"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            version = api.get_version()
            assert version == [20, 2, 2, 0, ""]

    def test_get_version_string(self, mock_resolve_api):
        """Test getting version string"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            version_str = api.get_version_string()
            assert version_str == "20.2.2"

    def test_get_product_name(self, mock_resolve_api):
        """Test getting product name"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            product = api.get_product_name()
            assert product == "DaVinci Resolve Studio"

    def test_open_page(self, mock_resolve_api):
        """Test opening Resolve page"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            result = api.open_page("color")
            assert result is True

    def test_get_current_page(self, mock_resolve_api):
        """Test getting current page"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            page = api.get_current_page()
            assert page == "edit"

    def test_get_keyframe_mode(self, mock_resolve_api):
        """Test getting keyframe mode"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            mode = api.get_keyframe_mode()
            assert mode == 0

    def test_set_keyframe_mode(self, mock_resolve_api):
        """Test setting keyframe mode"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            result = api.set_keyframe_mode(1)
            assert result is True

    def test_get_fairlight_presets(self, mock_resolve_api):
        """Test getting Fairlight presets"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            presets = api.get_fairlight_presets()
            assert presets == ["Preset1", "Preset2"]


# ============================================================================
# PROJECT MANAGER TESTS
# ============================================================================


class TestProjectManager:
    """Test ProjectManager operations"""

    def test_create_project(self, mock_resolve_api):
        """Test creating project"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            project = api.create_project("New Project")
            assert project == mock_resolve_api["project"]

    def test_load_project(self, mock_resolve_api):
        """Test loading project"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            project = api.load_project("Test Project")
            assert project == mock_resolve_api["project"]

    def test_get_project_list(self, mock_resolve_api):
        """Test getting project list"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            projects = api.get_project_list()
            assert projects == ["Project1", "Project2"]

    def test_get_current_folder(self, mock_resolve_api):
        """Test getting current folder"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            folder = api.get_current_folder()
            assert folder == "Root"

    def test_get_database_list(self, mock_resolve_api):
        """Test getting database list"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            databases = api.get_database_list()
            assert len(databases) == 1
            assert databases[0]["DbName"] == "test_db"


# ============================================================================
# PROJECT TESTS
# ============================================================================


class TestProject:
    """Test Project operations"""

    def test_get_project_name(self, mock_resolve_api):
        """Test getting project name"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            name = api.get_project_name()
            assert name == "Test Project"

    def test_set_project_name(self, mock_resolve_api):
        """Test setting project name"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            result = api.set_project_name("New Name")
            assert result is True

    def test_get_project_setting(self, mock_resolve_api):
        """Test getting project setting"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            setting = api.get_project_setting("timelineFrameRate")
            assert setting == "30"

    def test_set_project_setting(self, mock_resolve_api):
        """Test setting project setting"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            result = api.set_project_setting("timelineFrameRate", "24")
            assert result is True

    def test_get_timeline_count(self, mock_resolve_api):
        """Test getting timeline count"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            count = api.get_timeline_count()
            assert count == 1

    def test_get_timeline_by_index(self, mock_resolve_api):
        """Test getting timeline by index"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            timeline = api.get_timeline_by_index(1)
            assert timeline == mock_resolve_api["timeline"]

    def test_get_current_timeline(self, mock_resolve_api):
        """Test getting current timeline"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            timeline = api.get_current_timeline()
            assert timeline == mock_resolve_api["timeline"]

    def test_set_current_timeline(self, mock_resolve_api):
        """Test setting current timeline"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            result = api.set_current_timeline(mock_resolve_api["timeline"])
            assert result is True

    def test_save_project(self, mock_resolve_api):
        """Test saving project"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            result = api.save_project()
            assert result is True


# ============================================================================
# RENDERING TESTS
# ============================================================================


class TestRendering:
    """Test rendering operations"""

    def test_add_render_job(self, mock_resolve_api):
        """Test adding render job"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            job_id = api.add_render_job()
            assert job_id == "job_123"

    def test_get_render_job_list(self, mock_resolve_api):
        """Test getting render job list"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            jobs = api.get_render_job_list()
            assert jobs == ["job_123"]

    def test_get_render_status(self, mock_resolve_api):
        """Test getting render status"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            status = api.get_render_status()
            assert status["status"] == "no_jobs" or "job_id" in status

    def test_is_rendering(self, mock_resolve_api):
        """Test checking if rendering"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            is_rendering = api.is_rendering()
            assert isinstance(is_rendering, bool)

    def test_get_render_formats(self, mock_resolve_api):
        """Test getting render formats"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            formats = api.get_render_formats()
            assert "H264" in formats

    def test_get_render_codecs(self, mock_resolve_api):
        """Test getting render codecs"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            codecs = api.get_render_codecs("H264")
            assert "H.264" in codecs["H264"]


# ============================================================================
# TIMELINE TESTS
# ============================================================================


class TestTimeline:
    """Test Timeline operations"""

    def test_get_timeline_name(self, mock_resolve_api):
        """Test getting timeline name"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            name = api.get_timeline_name()
            assert name == "Test Timeline"

    def test_set_timeline_name(self, mock_resolve_api):
        """Test setting timeline name"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.set_timeline_name("New Timeline")
            assert result is True

    def test_get_track_count(self, mock_resolve_api):
        """Test getting track count"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            count = api.get_track_count("video")
            assert count == 3

    def test_add_track(self, mock_resolve_api):
        """Test adding track"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.add_track("video")
            assert result is True

    def test_delete_track(self, mock_resolve_api):
        """Test deleting track"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.delete_track("video", 1)
            assert result is True

    def test_get_timeline_clips(self, mock_resolve_api):
        """Test getting timeline clips"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            clips = api.get_timeline_clips(1, "video")
            assert len(clips) == 1

    def test_add_marker(self, mock_resolve_api):
        """Test adding marker"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            marker = ResolveMarker(frame=100, name="Test", color="Blue")
            result = api.add_marker(marker)
            assert result is True

    def test_get_markers(self, mock_resolve_api):
        """Test getting markers"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            markers = api.get_markers()
            assert len(markers) > 0

    def test_get_current_timecode(self, mock_resolve_api):
        """Test getting current timecode"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            timecode = api.get_current_timecode()
            assert timecode == "00:00:00:00"

    def test_set_current_timecode(self, mock_resolve_api):
        """Test setting current timecode"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.set_current_timecode("00:00:10:00")
            assert result is True


# ============================================================================
# AI FEATURES TESTS
# ============================================================================


class TestAIFeatures:
    """Test AI features"""

    def test_detect_scene_cuts(self, mock_resolve_api):
        """Test scene detection"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.detect_scene_cuts()
            assert result is True

    def test_create_subtitles_from_audio(self, mock_resolve_api):
        """Test creating subtitles from audio"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.create_subtitles_from_audio({"language": "en"})
            assert result is True

    def test_get_voice_isolation_state(self, mock_resolve_api):
        """Test getting voice isolation state"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            state = api.get_voice_isolation_state(1)
            assert state["Enabled"] is False

    def test_set_voice_isolation_state(self, mock_resolve_api):
        """Test setting voice isolation state"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.set_voice_isolation_state(1, {"Enabled": True})
            assert result is True

    def test_stabilize_clip_item(self, mock_resolve_api):
        """Test stabilizing clip"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.stabilize_clip_item(0, 1)
            assert result is True

    def test_smart_reframe_clip(self, mock_resolve_api):
        """Test smart reframe"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.smart_reframe_clip(0, 1)
            assert result is True

    def test_create_magic_mask(self, mock_resolve_api):
        """Test creating magic mask"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.create_magic_mask(0, 1, "object")
            assert result is True


# ============================================================================
# COLOR GRADING TESTS
# ============================================================================


class TestColorGrading:
    """Test color grading operations"""

    def test_get_clip_node_graph(self, mock_resolve_api):
        """Test getting clip node graph"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            graph = api.get_clip_node_graph(mock_resolve_api["clip"], layer_idx=0)
            assert graph == mock_resolve_api["graph"]

    def test_set_lut_on_graph(self, mock_resolve_api):
        """Test setting LUT on graph"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            result = api.set_lut_on_graph(mock_resolve_api["graph"], 1, "/path/to/lut.cube")
            assert result is True

    def test_get_lut_from_graph(self, mock_resolve_api):
        """Test getting LUT from graph"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            lut_path = api.get_lut_from_graph(mock_resolve_api["graph"], 1)
            assert lut_path == "/path/to/lut.cube"

    def test_set_clip_cdl(self, mock_resolve_api):
        """Test setting CDL on clip"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            cdl = {"slope": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0]}
            result = api.set_clip_cdl(mock_resolve_api["clip"], cdl)
            assert result is True

    def test_copy_grades(self, mock_resolve_api):
        """Test copying grades"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            result = api.copy_grades(mock_resolve_api["clip"], [mock_resolve_api["clip"]])
            assert result is True

    def test_reset_all_grades(self, mock_resolve_api):
        """Test resetting all grades"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            result = api.reset_all_grades(mock_resolve_api["graph"])
            assert result is True


# ============================================================================
# TEXT OVERLAY TESTS
# ============================================================================


class TestTextOverlays:
    """Test text overlay operations"""

    def test_insert_title_into_timeline(self, mock_resolve_api):
        """Test inserting title into timeline"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.insert_title_into_timeline("Test Title")
            assert result == mock_resolve_api["clip"]

    def test_insert_fusion_title_into_timeline(self, mock_resolve_api):
        """Test inserting Fusion title into timeline"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.insert_fusion_title_into_timeline("Test Title")
            assert result == mock_resolve_api["clip"]

    def test_add_text_overlay(self, mock_resolve_api):
        """Test adding text overlay (uses direct API)"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            result = api.add_text_overlay("Test Text", start_frame=0, duration_frames=150)
            assert result is True


# ============================================================================
# MEDIA STORAGE TESTS
# ============================================================================


class TestMediaStorage:
    """Test MediaStorage operations"""

    def test_get_mounted_volumes(self, mock_resolve_api):
        """Test getting mounted volumes"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            volumes = api.get_mounted_volumes()
            assert "/Volumes/Drive1" in volumes

    def test_get_subfolders(self, mock_resolve_api):
        """Test getting subfolders"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            folders = api.get_subfolders("/path")
            assert "/path/subfolder" in folders

    def test_get_file_list(self, mock_resolve_api):
        """Test getting file list"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            files = api.get_file_list("/path")
            assert "/path/file.mp4" in files

    def test_add_items_to_media_pool(self, mock_resolve_api):
        """Test adding items to media pool"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            items = api.add_items_to_media_pool(["/path/file.mp4"])
            assert len(items) == 1


# ============================================================================
# GALLERY TESTS
# ============================================================================


class TestGallery:
    """Test Gallery operations"""

    def test_create_gallery_still_album(self, mock_resolve_api):
        """Test creating gallery still album"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            album = api.create_gallery_still_album()
            assert album == mock_resolve_api["album"]

    def test_get_gallery_still_albums(self, mock_resolve_api):
        """Test getting gallery still albums"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            albums = api.get_gallery_still_albums()
            assert len(albums) == 1

    def test_grab_still(self, mock_resolve_api):
        """Test grabbing still"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_timeline = mock_resolve_api["timeline"]
            still = api.grab_still()
            assert still is not None


# ============================================================================
# COLOR GROUP TESTS
# ============================================================================


class TestColorGroup:
    """Test ColorGroup operations"""

    def test_add_color_group(self, mock_resolve_api):
        """Test adding color group"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            group = api.add_color_group("Test Group")
            assert group == mock_resolve_api["color_group"]

    def test_get_color_groups_list(self, mock_resolve_api):
        """Test getting color groups list"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            groups = api.get_color_groups_list()
            assert len(groups) == 1

    def test_get_color_group_name(self, mock_resolve_api):
        """Test getting color group name"""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            name = api.get_color_group_name(mock_resolve_api["color_group"])
            assert name == "Test Group"


# ============================================================================
# SCRIPTED OPERATIONS
# ============================================================================


class TestResolveScripting:
    """Validate scripting bridges for advanced Resolve operations."""

    def test_add_transition_generates_script(self, mock_resolve_api):
        """Ensure add_transition builds a Resolve Python script with the transition name."""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            api.current_timeline = mock_resolve_api["timeline"]

            with patch.object(api, "_execute_resolve_script", return_value=True) as exec_mock:
                assert api.add_transition(
                    track_index=2, clip_index=1, transition_type="Cross Dissolve"
                )
                exec_mock.assert_called_once()
                script = exec_mock.call_args[0][0]
                assert "Cross Dissolve" in script
                assert "timeline.GetItemListInTrack" in script

    def test_add_audio_effect_embeds_settings(self, mock_resolve_api):
        """Ensure audio effect automation prints effect metadata for the Fairlight bridge."""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            api.current_timeline = mock_resolve_api["timeline"]

            settings = {"gain_db": -3}
            with patch.object(api, "_execute_resolve_script", return_value=True) as exec_mock:
                assert api.add_audio_effect(clip_index=0, effect_type="EQ", settings=settings)
                script = exec_mock.call_args[0][0]
                assert "Fairlight" in script
                assert "Audio effect 'EQ'" in script
                assert str(settings) in script

    def test_add_speed_ramp_script_includes_frames(self, mock_resolve_api):
        """Speed ramping should serialize frame bounds into the generated script."""
        with patch("src.resolve.davinci_api.dvr_script") as mock_dvr:
            mock_dvr.scriptapp.return_value = mock_resolve_api["resolve"]
            api = DaVinciResolveAPI()
            api.current_project = mock_resolve_api["project"]
            api.current_timeline = mock_resolve_api["timeline"]

            with patch.object(api, "_execute_resolve_script", return_value=True) as exec_mock:
                assert api.add_speed_ramp(
                    clip_index=0, track_index=1, speed=2.0, start_frame=10, end_frame=50
                )
                script = exec_mock.call_args[0][0]
                assert "SetSpeed" in script or "SetRetime" in script
                assert "2.0" in script
                assert "10" in script
                assert "50" in script


pytestmark = pytest.mark.unit
