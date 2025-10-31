"""Tests for utils/memory_manager.py"""
import pytest
from unittest.mock import Mock, patch
from src.utils.memory_manager import (
    MemoryError, MemoryManager, get_memory_manager, check_memory, enforce_memory_limit
)


class TestMemoryManager:
    """Test MemoryManager"""
    
    def test_manager_initialization(self):
        """Test manager initialization"""
        manager = MemoryManager(max_mb=1000)
        
        assert manager.max_mb == 1000
    
    def test_check_memory_available(self):
        """Test checking available memory"""
        manager = MemoryManager(max_mb=1000)
        
        available = manager.check_available()
        
        assert available > 0
    
    def test_allocate_memory(self):
        """Test allocating memory"""
        manager = MemoryManager(max_mb=1000)
        
        allocated = manager.allocate(100)
        
        assert allocated >= 0
    
    def test_enforce_limit(self):
        """Test enforcing memory limit"""
        manager = MemoryManager(max_mb=100)
        
        with patch('psutil.Process') as mock_proc:
            mock_proc.return_value.memory_info.return_value.rss = 50 * 1024 * 1024
            
            # Should not raise if under limit
            manager.enforce_limit()


class TestGlobalFunctions:
    """Test global functions"""
    
    def test_get_memory_manager(self):
        """Test getting memory manager"""
        manager = get_memory_manager(max_mb=2000)
        
        assert isinstance(manager, MemoryManager)
        assert manager.max_mb == 2000
    
    def test_check_memory(self):
        """Test checking memory"""
        memory = check_memory()
        
        assert isinstance(memory, dict)
        assert "used_mb" in memory or "total_mb" in memory


pytestmark = pytest.mark.unit

