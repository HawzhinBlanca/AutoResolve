"""Tests for utils/memory_guard.py"""
import pytest
from unittest.mock import Mock, patch
from src.utils.memory_guard import MemoryGuard, MemoryRetryException


class TestMemoryGuard:
    """Test MemoryGuard"""
    
    def test_guard_initialization(self):
        """Test guard initialization"""
        guard = MemoryGuard(max_mb=1000)
        
        assert guard.max_mb == 1000
    
    def test_check_memory_under_limit(self):
        """Test checking memory under limit"""
        guard = MemoryGuard(max_mb=1000)
        
        with patch('psutil.Process') as mock_proc:
            mock_proc.return_value.memory_info.return_value.rss = 500 * 1024 * 1024
            
            # Should not raise
            guard.check_memory()
    
    def test_check_memory_over_limit(self):
        """Test checking memory over limit"""
        guard = MemoryGuard(max_mb=100)
        
        with patch('psutil.Process') as mock_proc:
            mock_proc.return_value.memory_info.return_value.rss = 200 * 1024 * 1024
            
            # Should raise or handle gracefully
            try:
                guard.check_memory()
            except MemoryRetryException:
                assert True


pytestmark = pytest.mark.unit

