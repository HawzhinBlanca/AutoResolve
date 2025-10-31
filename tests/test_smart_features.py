"""
Comprehensive tests for all smart features (Features 3-6)
- Beat Sync
- Face Framing
- Chapter Generation
- Multi-Cam Sync
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch
from pathlib import Path

from src.audio.beat_detector import BeatDetector, Beat, BeatAnalysis, BeatDetectionError
from src.ai.face_framing import (
    FaceFramer,
    Face,
    FramingAnalysis,
    Transform,
    FaceFramingError,
)
from src.director.chapter_generator import (
    ChapterGenerator,
    Chapter,
    ChapterTimeline,
    ChapterGenerationError,
)
from src.ops.multicam_sync import (
    MultiCamSync,
    CameraClip,
    SyncResult,
    MultiCamSyncError,
)


# ============================================================================
# BEAT DETECTOR TESTS
# ============================================================================


class TestBeatDetector:
    """Test suite for BeatDetector"""

    @pytest.fixture
    def detector(self):
        """Create BeatDetector instance"""
        return BeatDetector()

    def test_init(self, detector):
        """Test initialization"""
        assert detector.config is not None

    def test_is_available(self, detector):
        """Test availability check"""
        # May be True or False depending on librosa installation
        result = detector.is_available()
        assert isinstance(result, bool)

    @patch("src.audio.beat_detector.BeatDetector.is_available")
    def test_detect_beats_unavailable(self, mock_available, detector):
        """Test beat detection when librosa unavailable"""
        mock_available.return_value = False

        with pytest.raises(BeatDetectionError):
            detector.detect_beats("test.mp3")

    def test_snap_cuts_to_beats(self, detector):
        """Test snapping cut points to beats"""
        # Create mock beat analysis
        beats = [
            Beat(time=1.0, strength=0.8),
            Beat(time=2.0, strength=0.9),
            Beat(time=3.0, strength=0.7),
            Beat(time=4.0, strength=0.85),
        ]
        analysis = BeatAnalysis(
            beats=beats, tempo=120.0, tempo_confidence=0.9, total_beats=4, duration=5.0
        )

        # Test snapping
        cut_times = [1.05, 2.5, 3.8]
        snapped = detector.snap_cuts_to_beats(cut_times, analysis)

        assert len(snapped) == len(cut_times)
        # First cut should snap to 1.0 (within tolerance)
        assert snapped[0][1] == 1.0

    def test_snap_cuts_no_beats(self, detector):
        """Test snapping when no beats available"""
        analysis = BeatAnalysis(
            beats=[], tempo=0.0, tempo_confidence=0.0, total_beats=0, duration=0.0
        )

        cut_times = [1.0, 2.0]
        snapped = detector.snap_cuts_to_beats(cut_times, analysis)

        # Should return original times
        assert snapped == [(1.0, 1.0), (2.0, 2.0)]

    def test_get_beat_markers(self, detector):
        """Test generating beat markers"""
        beats = [Beat(time=i * 0.5, strength=0.8, bar_position=(i % 4) + 1) for i in range(16)]
        analysis = BeatAnalysis(
            beats=beats, tempo=120.0, tempo_confidence=0.9, total_beats=16, duration=8.0
        )

        markers = detector.get_beat_markers(analysis, every_n_beats=4)

        assert len(markers) == 4  # 16 beats / 4 = 4 markers
        assert all("time" in m for m in markers)
        assert all("color" in m for m in markers)

    def test_suggest_cut_points(self, detector):
        """Test suggesting cut points"""
        beats = [Beat(time=i * 0.5, strength=0.8, bar_position=(i % 4) + 1) for i in range(20)]
        analysis = BeatAnalysis(
            beats=beats, tempo=120.0, tempo_confidence=0.9, total_beats=20, duration=10.0
        )

        cuts = detector.suggest_cut_points(analysis, segment_length=2.0)

        assert len(cuts) > 0
        # All cuts should be within duration
        assert all(0 <= cut <= analysis.duration for cut in cuts)


# ============================================================================
# FACE FRAMING TESTS
# ============================================================================


class TestFaceFramer:
    """Test suite for FaceFramer"""

    @pytest.fixture
    def framer(self):
        """Create FaceFramer instance"""
        return FaceFramer()

    def test_init(self, framer):
        """Test initialization"""
        assert framer.config is not None

    def test_is_available(self, framer):
        """Test availability check"""
        result = framer.is_available()
        assert isinstance(result, bool)

    def test_analyze_framing_no_faces(self, framer):
        """Test framing analysis with no faces"""
        # Create mock frame
        with patch.object(framer, "detect_faces", return_value=[]):
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            analysis = framer.analyze_framing(frame)

            assert analysis.is_optimal is True
            assert len(analysis.faces) == 0

    def test_suggest_transform_optimal_framing(self, framer):
        """Test transform suggestion for optimal framing"""
        analysis = FramingAnalysis(
            faces=[],
            is_optimal=True,
            needs_zoom=False,
            needs_reposition=False,
            recommended_zoom=1.0,
            recommended_position=(0.5, 0.5),
            quality_score=1.0,
        )

        transform = framer.suggest_transform(analysis)

        assert transform.zoom_x == 1.0
        assert transform.zoom_y == 1.0
        assert transform.position_x == 0.0
        assert transform.position_y == 0.0

    def test_suggest_transform_needs_zoom(self, framer):
        """Test transform suggestion when zoom needed"""
        analysis = FramingAnalysis(
            faces=[],
            is_optimal=False,
            needs_zoom=True,
            needs_reposition=False,
            recommended_zoom=1.5,
            recommended_position=(0.5, 0.4),
            quality_score=0.6,
        )

        transform = framer.suggest_transform(analysis)

        assert transform.zoom_x == 1.5
        assert transform.zoom_y == 1.5


class TestFaceDataclass:
    """Test Face dataclass"""

    def test_create_face(self):
        """Test creating Face object"""
        face = Face(
            x=100,
            y=200,
            width=300,
            height=400,
            confidence=0.95,
            center_x=0.5,
            center_y=0.6,
            size_ratio=0.2,
        )

        assert face.x == 100
        assert face.confidence == 0.95


class TestTransform:
    """Test Transform dataclass"""

    def test_create_transform(self):
        """Test creating Transform object"""
        transform = Transform(zoom_x=1.5, zoom_y=1.5, position_x=0.1, position_y=-0.2)

        assert transform.zoom_x == 1.5
        assert transform.position_x == 0.1


# ============================================================================
# CHAPTER GENERATOR TESTS
# ============================================================================


class TestChapterGenerator:
    """Test suite for ChapterGenerator"""

    @pytest.fixture
    def generator(self):
        """Create ChapterGenerator instance"""
        return ChapterGenerator()

    @pytest.fixture
    def sample_transcript(self):
        """Sample transcript for testing"""
        return {
            "segments": [
                {"text": "Welcome to the tutorial.", "t0": 0.0, "t1": 2.0},
                {"text": "First, let's talk about basics.", "t0": 2.0, "t1": 5.0},
                {"text": "Now let's move on to advanced topics.", "t0": 35.0, "t1": 38.0},
                {"text": "Finally, let's conclude.", "t0": 75.0, "t1": 78.0},
            ]
        }

    def test_init(self, generator):
        """Test initialization"""
        assert generator.config is not None

    def test_is_available(self, generator):
        """Test availability check"""
        result = generator.is_available()
        assert isinstance(result, bool)

    def test_generate_chapters_invalid(self, generator):
        """Test with invalid transcript"""
        with pytest.raises(ChapterGenerationError):
            generator.generate_chapters(None)

        with pytest.raises(ChapterGenerationError):
            generator.generate_chapters({})

        with pytest.raises(ChapterGenerationError):
            generator.generate_chapters({"segments": []})

    def test_generate_chapters_simple(self, generator, sample_transcript):
        """Test chapter generation"""
        timeline = generator.generate_chapters(sample_transcript, video_duration=80.0)

        assert isinstance(timeline, ChapterTimeline)
        assert len(timeline.chapters) > 0
        assert timeline.total_duration == 80.0

    def test_chapter_timeline_format_youtube(self):
        """Test YouTube formatting"""
        chapters = [
            Chapter(start_time=0.0, end_time=30.0, title="Introduction"),
            Chapter(start_time=30.0, end_time=60.0, title="Main Content"),
            Chapter(start_time=60.0, end_time=90.0, title="Conclusion"),
        ]

        timeline = ChapterTimeline(
            chapters=chapters, total_duration=90.0, video_title="Test Video"
        )

        formatted = timeline.format_youtube()

        assert "Test Video" in formatted
        assert "Chapters:" in formatted
        assert "00:00 - Introduction" in formatted
        assert "01:00 - Main Content" in formatted

    def test_chapter_duration(self):
        """Test chapter duration property"""
        chapter = Chapter(start_time=10.0, end_time=20.0, title="Test")

        assert chapter.duration == 10.0

    def test_extract_keywords(self, generator):
        """Test keyword extraction"""
        text = "This tutorial explains machine learning algorithms and neural networks"

        keywords = generator._extract_keywords(text, max_keywords=3)

        assert len(keywords) <= 3
        assert all(isinstance(kw, str) for kw in keywords)

    def test_clean_title(self, generator):
        """Test title cleaning"""
        title = "um  like  you know  test  title"

        cleaned = generator._clean_title(title)

        assert "um" not in cleaned.lower()
        assert "like" not in cleaned.lower()
        # Should have proper capitalization
        assert cleaned[0].isupper()


# ============================================================================
# MULTI-CAM SYNC TESTS
# ============================================================================


class TestMultiCamSync:
    """Test suite for MultiCamSync"""

    @pytest.fixture
    def syncer(self):
        """Create MultiCamSync instance"""
        return MultiCamSync()

    def test_init(self, syncer):
        """Test initialization"""
        assert syncer.config is not None

    def test_is_available(self, syncer):
        """Test availability check"""
        result = syncer.is_available()
        assert isinstance(result, bool)

    @patch("src.ops.multicam_sync.MultiCamSync.is_available")
    def test_extract_audio_unavailable(self, mock_available, syncer):
        """Test audio extraction when unavailable"""
        mock_available.return_value = False

        with pytest.raises(MultiCamSyncError):
            syncer.extract_audio_fingerprint("test.mp4")

    def test_calculate_offset_mock(self, syncer):
        """Test offset calculation with mock data"""
        if not syncer.is_available():
            pytest.skip("scipy not available")

        # Create mock audio data
        sample_rate = 48000
        duration = 1.0
        samples = int(sample_rate * duration)

        # Reference audio: simple sine wave
        reference = np.sin(2 * np.pi * 440 * np.linspace(0, duration, samples))

        # Target audio: same wave but offset
        target = np.sin(2 * np.pi * 440 * np.linspace(0.1, duration + 0.1, samples))

        offset, confidence = syncer.calculate_offset(reference, target, sample_rate)

        # Should detect some offset
        assert isinstance(offset, float)
        assert 0.0 <= confidence <= 1.0

    def test_sync_clips_empty(self, syncer):
        """Test syncing with no clips"""
        with pytest.raises(MultiCamSyncError):
            syncer.sync_clips([])

    def test_sync_clips_invalid_reference(self, syncer):
        """Test syncing with invalid reference index"""
        clips = [CameraClip("test1.mp4", "Camera 1"), CameraClip("test2.mp4", "Camera 2")]

        with pytest.raises(MultiCamSyncError):
            syncer.sync_clips(clips, reference_index=5)

    def test_camera_clip_creation(self):
        """Test CameraClip creation"""
        clip = CameraClip(file_path="/path/to/cam1.mp4", camera_name="Camera 1")

        assert clip.file_path == "/path/to/cam1.mp4"
        assert clip.camera_name == "Camera 1"
        assert clip.offset == 0.0

    def test_sync_result_creation(self):
        """Test SyncResult creation"""
        clips = [
            CameraClip("cam1.mp4", "Camera 1", offset=0.0),
            CameraClip("cam2.mp4", "Camera 2", offset=0.5),
        ]

        result = SyncResult(
            clips=clips,
            reference_clip=clips[0],
            sync_confidence=0.95,
            total_duration=60.0,
            sample_rate=48000,
        )

        assert len(result.clips) == 2
        assert result.sync_confidence == 0.95

    def test_export_import_sync_data(self, syncer):
        """Test exporting and importing sync data"""
        clips = [
            CameraClip("cam1.mp4", "Camera 1", offset=0.0, duration=60.0),
            CameraClip("cam2.mp4", "Camera 2", offset=0.5, duration=60.5),
        ]

        result = SyncResult(
            clips=clips,
            reference_clip=clips[0],
            sync_confidence=0.95,
            total_duration=61.0,
            sample_rate=48000,
        )

        # Export
        exported = syncer.export_sync_data(result)

        assert "reference_camera" in exported
        assert "cameras" in exported
        assert len(exported["cameras"]) == 2

        # Import
        imported = syncer.import_sync_data(exported)

        assert len(imported.clips) == 2
        assert imported.sync_confidence == 0.95


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


class TestSmartFeaturesIntegration:
    """Integration tests for all smart features"""

    def test_beat_detector_and_chapter_generator(self):
        """Test combining beat sync with chapter generation"""
        detector = BeatDetector()
        generator = ChapterGenerator()

        # Both should initialize without errors
        assert detector is not None
        assert generator is not None

    def test_face_framing_and_multicam(self):
        """Test combining face framing with multi-cam"""
        framer = FaceFramer()
        syncer = MultiCamSync()

        # Both should initialize without errors
        assert framer is not None
        assert syncer is not None

    def test_all_features_repr(self):
        """Test string representation of all features"""
        detector = BeatDetector()
        framer = FaceFramer()
        generator = ChapterGenerator()
        syncer = MultiCamSync()

        assert "BeatDetector" in str(detector)
        assert "FaceFramer" in str(framer)
        assert "ChapterGenerator" in str(generator)
        assert "MultiCamSync" in str(syncer)
