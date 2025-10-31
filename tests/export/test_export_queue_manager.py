"""Tests for export/export_queue_manager.py"""
import pytest
from unittest.mock import Mock, patch
from src.export.export_queue_manager import (
    ExportStatus, ExportPreset, ExportJob, ExportQueueManager
)


class TestExportStatus:
    """Test ExportStatus enum"""
    
    def test_export_status_values(self):
        """Test export status values"""
        assert ExportStatus.PENDING.value == "pending"
        assert ExportStatus.PROCESSING.value == "processing"
        assert ExportStatus.COMPLETED.value == "completed"
        assert ExportStatus.FAILED.value == "failed"


class TestExportPreset:
    """Test ExportPreset"""
    
    def test_preset_creation(self):
        """Test creating preset"""
        preset = ExportPreset(
            name="test",
            resolution="1920x1080",
            fps=30,
            codec="h264"
        )
        
        assert preset.name == "test"
        assert preset.resolution == "1920x1080"
        assert preset.fps == 30


class TestExportJob:
    """Test ExportJob"""
    
    def test_job_creation(self):
        """Test creating job"""
        from pathlib import Path
        preset = ExportPreset(
            name="test",
            platform="youtube",
            format="mp4",
            codec="h264",
            resolution="1920x1080",
            framerate=30.0,
            bitrate="5M",
            audio_codec="aac",
            audio_bitrate="192k"
        )
        
        job = ExportJob(
            job_id="test_123",
            timeline_name="test_timeline",
            preset=preset,
            output_path=Path("/output/test.mp4"),
            status=ExportStatus.QUEUED
        )
        
        assert job.job_id == "test_123"
        assert job.timeline_name == "test_timeline"
        assert job.status == ExportStatus.QUEUED


class TestExportQueueManager:
    """Test ExportQueueManager"""
    
    def test_manager_initialization(self):
        """Test manager initialization"""
        manager = ExportQueueManager()
        
        assert manager is not None
    
    def test_add_job(self):
        """Test adding job to queue"""
        manager = ExportQueueManager()
        
        job = ExportJob(
            job_id="test_123",
            project_id="project_1",
            output_path="/output/test.mp4"
        )
        
        manager.add_job(job)
        
        # Job should be in queue
        retrieved = manager.get_job("test_123")
        assert retrieved is not None
        assert retrieved.job_id == "test_123"
    
    def test_get_job_nonexistent(self):
        """Test getting nonexistent job"""
        manager = ExportQueueManager()
        
        job = manager.get_job("nonexistent")
        
        assert job is None


pytestmark = pytest.mark.unit

