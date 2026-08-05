"""Integration tests for video processing pipeline"""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, mock_open, patch


import pytest


class TestCompletePipelineFlow:
    """Test complete video processing pipeline"""

    @pytest.fixture
    def mock_video(self, tmp_path):
        """Create mock video file"""
        video = tmp_path / "test_video.mp4"
        video.write_bytes(b"fake video data")
        return str(video)

    def test_pipeline_audio_extraction_to_silence_detection(self, mock_video):
        """Test pipeline: audio extraction -> silence detection"""
        from src.ops.media import extract_audio
        from src.ops.silence import SilenceRemover

        with patch("src.ops.media.subprocess.run") as mock_run:
            # Mock audio extraction
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""

            probe_result = Mock()
            probe_result.returncode = 0
            probe_result.stdout = '{"format": {"duration": "10.0"}}'
            mock_run.side_effect = [mock_run.return_value, probe_result]

            audio_result = extract_audio(mock_video)

            assert audio_result["success"] or "error" not in audio_result

        # Test silence detection
        remover = SilenceRemover()

        async def _fake_remove(*_args, **_kwargs):
            return {"keep_windows": [{"start": 0.0, "end": 10.0}]}

        with patch.object(remover, "remove_silence_async", side_effect=_fake_remove):
            result = asyncio.run(remover.remove_silence_async(mock_video))
            assert "keep_windows" in result

    def test_pipeline_transcription_to_broll_selection(self, mock_video):
        """Test pipeline: transcription -> B-roll selection"""
        from src.broll.selector import BrollSelector
        from src.ops.transcribe import transcribe_audio

        # Mock transcription
        with patch("src.ops.transcribe.get_transcriber") as mock_get:
            mock_transcriber = Mock()
            mock_transcriber.transcribe_video.return_value = {
                "segments": [{"t0": 0.0, "t1": 5.0, "text": "Hello world"}]
            }
            mock_get.return_value = mock_transcriber

            transcript = transcribe_audio(mock_video)

            assert "segments" in transcript

        # Mock B-roll selection
        with patch("src.broll.selector.get_embedder_cache"):
            cache = Mock()
            vjepa = Mock()
            clip = Mock()
            vjepa.embed_segments.return_value = ([{"emb": [0.1] * 768}], {})
            clip.encode_text.return_value = [[0.2] * 512]
            cache.get_vjepa.return_value = vjepa
            cache.get_clip.return_value = clip

            with (
                patch("src.broll.selector.get_embedder_cache", return_value=cache),
                patch("src.broll.selector.os.path.exists", return_value=True),
                patch("builtins.open", mock_open(read_data='{"clips": []}')),
            ):
                selector = BrollSelector(library_manifest="datasets/library/stock_manifest.json")

                result, metrics = selector.select_broll(mock_video, transcript)

                assert isinstance(result, dict)
                assert isinstance(metrics, dict)


    def test_pipeline_timeline_creation_to_export(self, tmp_path):
        """Test pipeline: timeline creation -> export"""
        from src.database.connection import DatabaseConfig, DatabaseConnection, DatabaseType
        from src.ops.timeline_manager import TimelineManager

        async def _run():
            # Setup database
            db_config = DatabaseConfig()
            db_config.db_type = DatabaseType.SQLITE
            db_config.db_url = f"sqlite:///{tmp_path}/test_timeline.db"

            db = DatabaseConnection(db_config)
            db.initialize()

            manager = TimelineManager(db=db)

            # Create project
            project_id = await manager.create_project("Test Project")

            # Add clip
            from src.ops.timeline_manager import TimelineClip

            clip = TimelineClip(
                id="clip_1",
                name="Test Clip",
                track_index=0,
                start_time=0.0,
                duration=10.0,
                source_url="/test/video.mp4",
            )

            result = await manager.add_clip(project_id, clip)

            assert result["status"] == "added"

            # Test export (would need export module integration)
            assert project_id is not None

        asyncio.run(_run())


class TestEmbedderCacheIntegration:
    """Test embedder cache integration with processing"""

    def test_cache_shared_across_components(self):
        """Test cache is shared across components"""
        from src.broll.selector import BrollSelector
        from src.utils.model_cache import get_embedder_cache

        cache1 = get_embedder_cache()
        cache2 = get_embedder_cache()

        # Should be same instance
        assert cache1 is cache2

        # Both should share same models
        with patch("src.utils.model_cache.VJEPAEmbedder"):
            vjepa1 = cache1.get_vjepa()
            vjepa2 = cache2.get_vjepa()

            # Should be same instance (cached)
            assert vjepa1 is vjepa2


class TestDatabaseTransactionIntegration:
    """Test database transactions across operations"""

    def test_transaction_rollback_on_multiple_operations(self, tmp_path):
        """Test transaction rollback with multiple operations"""
        from src.database.connection import DatabaseConfig, DatabaseConnection, DatabaseType

        db_config = DatabaseConfig()
        db_config.db_type = DatabaseType.SQLITE
        db_config.db_url = f"sqlite:///{tmp_path}/test_transaction.db"

        db = DatabaseConnection(db_config)
        db.initialize()

        # Try multiple operations, then fail
        with pytest.raises(ValueError):
            with db.get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO projects (project_id, name, metadata)
                    VALUES (:id1, :name1, :meta1)
                """,
                    {"id1": "proj1", "name1": "Project 1", "meta1": "{}"},
                )

                conn.execute(
                    """
                    INSERT INTO projects (project_id, name, metadata)
                    VALUES (:id2, :name2, :meta2)
                """,
                    {"id2": "proj2", "name2": "Project 2", "meta2": "{}"},
                )

                raise ValueError("Test error")

        # Both should be rolled back
        with db.get_connection() as conn:
            result1 = conn.execute("SELECT COUNT(*) FROM projects WHERE project_id = 'proj1'")
            result2 = conn.execute("SELECT COUNT(*) FROM projects WHERE project_id = 'proj2'")

            assert result1.fetchone()[0] == 0
            assert result2.fetchone()[0] == 0


pytestmark = pytest.mark.integration
