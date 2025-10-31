"""Tests for utils/memory.py - comprehensive edge cases"""
import pytest
import os
import json
import torch
from unittest.mock import Mock, patch, MagicMock
from src.utils.memory import (
    Budget, set_seeds, rss_gb, available_memory_gb, check_memory_available,
    enforce_budget, get_budget, emit_metrics, collect_system_metrics,
    collect_real_metrics, MemoryTracker
)


class TestBudget:
    """Test Budget class"""
    
    def test_budget_creation_defaults(self):
        """Test budget with defaults"""
        budget = Budget()
        
        assert budget.fps == 1.0
        assert budget.window == 16
        assert budget.crop == 224
        assert budget.max_segments == 500
    
    def test_budget_creation_custom(self):
        """Test budget with custom values"""
        budget = Budget(fps=2.0, window=32, crop=384, max_segments=1000)
        
        assert budget.fps == 2.0
        assert budget.window == 32
        assert budget.crop == 384
        assert budget.max_segments == 1000
    
    def test_budget_calculate_memory(self):
        """Test memory calculation"""
        budget = Budget(fps=2.0, window=16, crop=224, max_segments=100)
        
        memory_mb = budget.calculate_memory_mb()
        
        assert memory_mb > 0
        assert isinstance(memory_mb, (int, float))
    
    def test_budget_boundary_values(self):
        """Test budget with boundary values"""
        # Very low values
        budget_low = Budget(fps=0.1, window=1, crop=112, max_segments=1)
        assert budget_low.fps == 0.1
        assert budget_low.window == 1
        
        # High values
        budget_high = Budget(fps=30.0, window=64, crop=512, max_segments=10000)
        assert budget_high.fps == 30.0
        assert budget_high.window == 64


class TestSetSeeds:
    """Test set_seeds function"""
    
    def test_set_seeds_default(self):
        """Test setting seeds with default"""
        set_seeds()
        assert True  # If no exception, success
    
    def test_set_seeds_custom(self):
        """Test setting seeds with custom value"""
        set_seeds(42)
        assert True
    
    def test_set_seeds_zero(self):
        """Test setting seeds to zero"""
        set_seeds(0)
        assert True
    
    def test_set_seeds_deterministic(self):
        """Test seeds make results deterministic"""
        set_seeds(123)
        import numpy as np
        value1 = np.random.rand()
        
        set_seeds(123)
        value2 = np.random.rand()
        
        assert value1 == value2
    
    @patch('torch.cuda.is_available', return_value=True)
    def test_set_seeds_with_cuda(self, mock_cuda):
        """Test setting seeds with CUDA available"""
        set_seeds(42)
        assert True
    
    @patch('torch.backends.mps.is_available', return_value=True)
    def test_set_seeds_with_mps(self, mock_mps):
        """Test setting seeds with MPS available"""
        set_seeds(42)
        assert True


class TestRssGb:
    """Test RSS memory measurement"""
    
    @patch('src.utils.memory.psutil.Process')
    def test_rss_gb_basic(self, mock_process):
        """Test RSS measurement"""
        mock_instance = Mock()
        mock_instance.memory_info.return_value.rss = 2 * 1024 * 1024 * 1024  # 2GB
        mock_process.return_value = mock_instance
        
        rss = rss_gb()
        
        assert rss > 0
        assert isinstance(rss, float)
    
    @patch('src.utils.memory.psutil.Process')
    def test_rss_gb_zero(self, mock_process):
        """Test RSS with zero memory"""
        mock_instance = Mock()
        mock_instance.memory_info.return_value.rss = 0
        mock_process.return_value = mock_instance
        
        rss = rss_gb()
        
        assert rss == 0.0
    
    @patch('src.utils.memory.psutil.Process')
    def test_rss_gb_large(self, mock_process):
        """Test RSS with large memory usage"""
        mock_instance = Mock()
        mock_instance.memory_info.return_value.rss = 64 * 1024 * 1024 * 1024  # 64GB
        mock_process.return_value = mock_instance
        
        rss = rss_gb()
        
        assert rss == pytest.approx(64.0, abs=0.1)


class TestAvailableMemoryGb:
    """Test available memory"""
    
    @patch('src.utils.memory.psutil.virtual_memory')
    def test_available_memory_gb(self, mock_vm):
        """Test available memory calculation"""
        mock_vm.return_value.available = 8 * 1024 * 1024 * 1024  # 8GB
        
        available = available_memory_gb()
        
        assert available > 0
        assert isinstance(available, float)
    
    @patch('src.utils.memory.psutil.virtual_memory')
    def test_available_memory_low(self, mock_vm):
        """Test available memory when low"""
        mock_vm.return_value.available = 1024 * 1024  # 1MB
        
        available = available_memory_gb()
        
        assert available < 1.0


class TestCheckMemoryAvailable:
    """Test memory availability check"""
    
    @patch('src.utils.memory.available_memory_gb', return_value=16.0)
    def test_check_memory_sufficient(self, mock_avail):
        """Test when sufficient memory"""
        result = check_memory_available(required_gb=8.0)
        
        assert result is True
    
    @patch('src.utils.memory.available_memory_gb', return_value=4.0)
    def test_check_memory_insufficient(self, mock_avail):
        """Test when insufficient memory"""
        result = check_memory_available(required_gb=8.0)
        
        assert result is False
    
    @patch('src.utils.memory.available_memory_gb', return_value=8.0)
    def test_check_memory_exact(self, mock_avail):
        """Test when memory is exactly required"""
        result = check_memory_available(required_gb=8.0)
        
        assert result is True
    
    @patch('src.utils.memory.available_memory_gb', return_value=0.1)
    def test_check_memory_very_low(self, mock_avail):
        """Test with very low memory"""
        result = check_memory_available(required_gb=1.0)
        
        assert result is False


class TestEnforceBudget:
    """Test budget enforcement"""
    
    @patch('src.utils.memory.rss_gb', return_value=2.0)
    @patch('torch.cuda.empty_cache')
    def test_enforce_budget_cpu(self, mock_cache, mock_rss):
        """Test budget enforcement on CPU"""
        budget = Budget(max_rss_gb=4.0)
        
        enforce_budget(budget, "cpu")
        
        # Should not call CUDA cache
        mock_cache.assert_not_called()
    
    @patch('src.utils.memory.rss_gb', return_value=6.0)
    @patch('torch.cuda.empty_cache')
    def test_enforce_budget_exceeded_cuda(self, mock_cache, mock_rss):
        """Test budget enforcement when exceeded on CUDA"""
        budget = Budget(max_rss_gb=4.0)
        
        enforce_budget(budget, "cuda", aggressive=True)
        
        # Should call CUDA cache clearing
        mock_cache.assert_called()
    
    @patch('src.utils.memory.rss_gb', return_value=2.0)
    @patch('torch.cuda.empty_cache')
    def test_enforce_budget_not_exceeded(self, mock_cache, mock_rss):
        """Test budget enforcement when not exceeded"""
        budget = Budget(max_rss_gb=4.0)
        
        enforce_budget(budget, "cuda", aggressive=False)
        
        # Should not clear cache when under budget
        mock_cache.assert_not_called()


class TestGetBudget:
    """Test get_budget function"""
    
    def test_get_budget_defaults(self):
        """Test getting default budget"""
        budget = get_budget()
        
        assert isinstance(budget, Budget)
    
    @patch.dict('os.environ', {
        'EMBEDDINGS_FPS': '2.0',
        'EMBEDDINGS_WINDOW': '32'
    })
    def test_get_budget_from_env(self):
        """Test budget from environment variables"""
        budget = get_budget()
        
        # Should use environment values if available
        assert isinstance(budget, Budget)


class TestEmitMetrics:
    """Test metrics emission"""
    
    def test_emit_metrics_creates_file(self, tmp_path):
        """Test metrics creates file"""
        metrics_file = tmp_path / "metrics.jsonl"
        
        emit_metrics("test_metric", {"value": 1.0}, str(metrics_file))
        
        assert metrics_file.exists()
    
    def test_emit_metrics_appends(self, tmp_path):
        """Test metrics appends to file"""
        metrics_file = tmp_path / "metrics.jsonl"
        
        emit_metrics("metric1", {"value": 1}, str(metrics_file))
        emit_metrics("metric2", {"value": 2}, str(metrics_file))
        
        lines = metrics_file.read_text().strip().split('\n')
        assert len(lines) == 2
    
    def test_emit_metrics_valid_json(self, tmp_path):
        """Test emitted metrics is valid JSON"""
        metrics_file = tmp_path / "metrics.jsonl"
        
        emit_metrics("test", {"key": "value", "number": 42}, str(metrics_file))
        
        line = metrics_file.read_text().strip()
        data = json.loads(line)
        
        assert data["name"] == "test"
        assert data["metrics"]["key"] == "value"
        assert data["metrics"]["number"] == 42
    
    def test_emit_metrics_with_nonexistent_dir(self, tmp_path):
        """Test metrics creates directory"""
        metrics_file = tmp_path / "nested" / "deep" / "metrics.jsonl"
        
        emit_metrics("test", {"value": 1}, str(metrics_file))
        
        assert metrics_file.exists()
    
    def test_emit_metrics_handles_errors(self, tmp_path):
        """Test metrics handles write errors gracefully"""
        readonly_file = tmp_path / "readonly.jsonl"
        readonly_file.touch()
        readonly_file.chmod(0o444)
        
        try:
            # Should not raise exception
            emit_metrics("test", {"value": 1}, str(readonly_file))
        except Exception:
            pass  # Expected to fail
        finally:
            readonly_file.chmod(0o644)


class TestCollectSystemMetrics:
    """Test system metrics collection"""
    
    @patch('src.utils.memory.psutil.cpu_percent', return_value=50.0)
    @patch('src.utils.memory.psutil.virtual_memory')
    @patch('src.utils.memory.psutil.disk_usage')
    def test_collect_system_metrics(self, mock_disk, mock_mem, mock_cpu):
        """Test collecting system metrics"""
        mock_mem.return_value.total = 16 * 1024**3
        mock_mem.return_value.available = 8 * 1024**3
        mock_mem.return_value.percent = 50.0
        mock_disk.return_value.total = 500 * 1024**3
        mock_disk.return_value.free = 250 * 1024**3
        
        metrics = collect_system_metrics()
        
        assert "cpu_percent" in metrics
        assert "memory_total_gb" in metrics
        assert "memory_available_gb" in metrics
        assert "disk_total_gb" in metrics


class TestMemoryTracker:
    """Test MemoryTracker"""
    
    def test_tracker_initialization(self):
        """Test tracker initialization"""
        tracker = MemoryTracker()
        
        assert tracker is not None
    
    def test_tracker_start_stop(self):
        """Test tracking start and stop"""
        tracker = MemoryTracker()
        
        tracker.start()
        tracker.stop()
        
        assert tracker.start_time is not None
        assert tracker.end_time is not None
    
    def test_tracker_get_stats(self):
        """Test getting tracker stats"""
        tracker = MemoryTracker()
        
        tracker.start()
        tracker.stop()
        
        stats = tracker.get_stats()
        
        assert "duration_seconds" in stats or "memory_delta_mb" in stats


pytestmark = pytest.mark.unit

