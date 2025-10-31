"""
Comprehensive test suite for utils/model_cache.py
Tests singleton pattern, lazy loading, thread safety, and model caching

COVERAGE TARGETS:
- EmbedderCache: singleton pattern, initialization
- Lazy loading: V-JEPA and CLIP models
- Thread safety: concurrent access, double-check locking
- Cache management: warmup, clear, stats
- Edge cases: memory management, error handling
"""

import pytest
import threading
import time
from unittest.mock import Mock, patch, MagicMock, call

# Import module under test
from src.utils.model_cache import (
    EmbedderCache,
    get_embedder_cache
)


class TestEmbedderCacheSingleton:
    """Test singleton pattern implementation"""
    
    def test_singleton_returns_same_instance(self):
        """Test multiple calls return same instance"""
        cache1 = EmbedderCache()
        cache2 = EmbedderCache()
        
        assert cache1 is cache2
    
    def test_get_embedder_cache_returns_singleton(self):
        """Test get_embedder_cache returns singleton"""
        cache1 = get_embedder_cache()
        cache2 = get_embedder_cache()
        
        assert cache1 is cache2
        assert isinstance(cache1, EmbedderCache)
    
    def test_singleton_thread_safety(self):
        """Test singleton is thread-safe"""
        instances = []
        
        def create_instance():
            cache = EmbedderCache()
            instances.append(id(cache))
        
        # Create 20 instances concurrently
        threads = [
            threading.Thread(target=create_instance)
            for _ in range(20)
        ]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        # All instances should have same ID
        assert len(set(instances)) == 1


class TestEmbedderCacheInitialization:
    """Test cache initialization"""
    
    def test_init_only_runs_once(self):
        """Test __init__ only runs once despite multiple calls"""
        cache1 = EmbedderCache()
        cache2 = EmbedderCache()
        
        # Should be same instance (singleton)
        assert cache1 is cache2
    
    def test_initial_state(self):
        """Test initial cache state"""
        cache = EmbedderCache()
        
        # Models not loaded yet
        assert cache._vjepa is None
        assert cache._clip is None
    
    def test_locks_exist(self):
        """Test locks are created for thread safety"""
        cache = EmbedderCache()
        
        assert hasattr(cache, '_vjepa_lock')
        assert hasattr(cache, '_clip_lock')
        assert isinstance(cache._vjepa_lock, threading.Lock)
        assert isinstance(cache._clip_lock, threading.Lock)


class TestEmbedderCacheLazyLoading:
    """Test lazy loading of models"""
    
    @pytest.fixture
    def mock_vjepa(self):
        """Mock V-JEPA embedder"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock:
            mock_instance = MagicMock()
            mock.return_value = mock_instance
            yield mock, mock_instance
    
    @pytest.fixture
    def mock_clip(self):
        """Mock CLIP embedder"""
        with patch('src.utils.model_cache.CLIPEmbedder') as mock:
            mock_instance = MagicMock()
            mock.return_value = mock_instance
            yield mock, mock_instance
    
    def test_vjepa_lazy_load(self, mock_vjepa):
        """Test V-JEPA is loaded on first access"""
        mock_class, mock_instance = mock_vjepa
        
        # Create fresh cache
        cache = EmbedderCache()
        cache._vjepa = None  # Reset for test
        
        # Should be None initially
        assert cache._vjepa is None
        
        # First access loads model
        result = cache.get_vjepa()
        
        assert result is mock_instance
        assert cache._vjepa is mock_instance
        
        # Verify model was initialized correctly
        mock_class.assert_called_once_with(
            use_real_vjepa2=True,
            memory_safe_mode=True
        )
    
    def test_vjepa_cached_on_second_access(self, mock_vjepa):
        """Test V-JEPA is cached and not reloaded"""
        mock_class, mock_instance = mock_vjepa
        
        cache = EmbedderCache()
        cache._vjepa = None  # Reset for test
        
        # First access
        result1 = cache.get_vjepa()
        
        # Second access
        result2 = cache.get_vjepa()
        
        assert result1 is result2
        assert result1 is mock_instance
        
        # Should only be called once
        assert mock_class.call_count == 1
    
    def test_clip_lazy_load(self, mock_clip):
        """Test CLIP is loaded on first access"""
        mock_class, mock_instance = mock_clip
        
        cache = EmbedderCache()
        cache._clip = None  # Reset for test
        
        # Should be None initially
        assert cache._clip is None
        
        # First access loads model
        result = cache.get_clip()
        
        assert result is mock_instance
        assert cache._clip is mock_instance
        
        # Verify model was initialized
        mock_class.assert_called_once()
    
    def test_clip_cached_on_second_access(self, mock_clip):
        """Test CLIP is cached and not reloaded"""
        mock_class, mock_instance = mock_clip
        
        cache = EmbedderCache()
        cache._clip = None  # Reset for test
        
        # First access
        result1 = cache.get_clip()
        
        # Second access
        result2 = cache.get_clip()
        
        assert result1 is result2
        assert result1 is mock_instance
        
        # Should only be called once
        assert mock_class.call_count == 1
    
    def test_models_loaded_independently(self, mock_vjepa, mock_clip):
        """Test V-JEPA and CLIP can be loaded independently"""
        mock_vjepa_class, mock_vjepa_instance = mock_vjepa
        mock_clip_class, mock_clip_instance = mock_clip
        
        cache = EmbedderCache()
        cache._vjepa = None
        cache._clip = None
        
        # Load only V-JEPA
        vjepa = cache.get_vjepa()
        
        assert vjepa is mock_vjepa_instance
        assert cache._clip is None
        mock_vjepa_class.assert_called_once()
        mock_clip_class.assert_not_called()
        
        # Load CLIP
        clip = cache.get_clip()
        
        assert clip is mock_clip_instance
        assert cache._vjepa is mock_vjepa_instance
        mock_clip_class.assert_called_once()


class TestEmbedderCacheThreadSafety:
    """Test thread safety of model loading"""
    
    def test_concurrent_vjepa_access(self):
        """Test concurrent access to V-JEPA is thread-safe"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock_class:
            # Simulate slow model loading
            def slow_init(*args, **kwargs):
                time.sleep(0.1)
                return MagicMock()
            
            mock_class.side_effect = slow_init
            
            cache = EmbedderCache()
            cache._vjepa = None
            
            results = []
            
            def get_vjepa():
                result = cache.get_vjepa()
                results.append(id(result))
            
            # 10 threads try to load V-JEPA simultaneously
            threads = [
                threading.Thread(target=get_vjepa)
                for _ in range(10)
            ]
            
            for t in threads:
                t.start()
            
            for t in threads:
                t.join()
            
            # Model should only be loaded once (all threads get same instance)
            assert len(set(results)) == 1
            assert mock_class.call_count == 1
    
    def test_concurrent_clip_access(self):
        """Test concurrent access to CLIP is thread-safe"""
        with patch('src.utils.model_cache.CLIPEmbedder') as mock_class:
            # Simulate slow model loading
            def slow_init(*args, **kwargs):
                time.sleep(0.1)
                return MagicMock()
            
            mock_class.side_effect = slow_init
            
            cache = EmbedderCache()
            cache._clip = None
            
            results = []
            
            def get_clip():
                result = cache.get_clip()
                results.append(id(result))
            
            # 10 threads try to load CLIP simultaneously
            threads = [
                threading.Thread(target=get_clip)
                for _ in range(10)
            ]
            
            for t in threads:
                t.start()
            
            for t in threads:
                t.join()
            
            # Model should only be loaded once
            assert len(set(results)) == 1
            assert mock_class.call_count == 1
    
    def test_concurrent_mixed_access(self):
        """Test concurrent access to both models"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock_vjepa, \
             patch('src.utils.model_cache.CLIPEmbedder') as mock_clip:
            
            mock_vjepa.return_value = MagicMock()
            mock_clip.return_value = MagicMock()
            
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            errors = []
            
            def access_models(model_type):
                try:
                    if model_type == "vjepa":
                        cache.get_vjepa()
                    else:
                        cache.get_clip()
                except Exception as e:
                    errors.append(e)
            
            # Mix of threads accessing different models
            threads = []
            for i in range(20):
                model = "vjepa" if i % 2 == 0 else "clip"
                threads.append(threading.Thread(target=access_models, args=(model,)))
            
            for t in threads:
                t.start()
            
            for t in threads:
                t.join()
            
            # No errors should occur
            assert len(errors) == 0
            
            # Each model loaded exactly once
            assert mock_vjepa.call_count == 1
            assert mock_clip.call_count == 1


class TestEmbedderCacheWarmup:
    """Test cache warmup functionality"""
    
    def test_warmup_loads_all_models(self):
        """Test warmup preloads all models"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock_vjepa, \
             patch('src.utils.model_cache.CLIPEmbedder') as mock_clip:
            
            mock_vjepa.return_value = MagicMock()
            mock_clip.return_value = MagicMock()
            
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            # Warmup cache
            cache.warmup()
            
            # Both models should be loaded
            assert cache._vjepa is not None
            assert cache._clip is not None
            
            mock_vjepa.assert_called_once()
            mock_clip.assert_called_once()
    
    def test_warmup_idempotent(self):
        """Test warmup can be called multiple times safely"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock_vjepa, \
             patch('src.utils.model_cache.CLIPEmbedder') as mock_clip:
            
            mock_vjepa.return_value = MagicMock()
            mock_clip.return_value = MagicMock()
            
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            # Warmup twice
            cache.warmup()
            cache.warmup()
            
            # Models should only be loaded once
            assert mock_vjepa.call_count == 1
            assert mock_clip.call_count == 1


class TestEmbedderCacheClear:
    """Test cache clearing"""
    
    def test_clear_removes_models(self):
        """Test clear removes cached models"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock_vjepa, \
             patch('src.utils.model_cache.CLIPEmbedder') as mock_clip:
            
            mock_vjepa.return_value = MagicMock()
            mock_clip.return_value = MagicMock()
            
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            # Load models
            cache.get_vjepa()
            cache.get_clip()
            
            assert cache._vjepa is not None
            assert cache._clip is not None
            
            # Clear cache
            cache.clear()
            
            assert cache._vjepa is None
            assert cache._clip is None
    
    def test_clear_then_reload(self):
        """Test models can be reloaded after clear"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock_vjepa, \
             patch('src.utils.model_cache.CLIPEmbedder') as mock_clip:
            
            mock_vjepa_instance1 = MagicMock()
            mock_vjepa_instance2 = MagicMock()
            mock_vjepa.side_effect = [mock_vjepa_instance1, mock_vjepa_instance2]
            
            mock_clip.return_value = MagicMock()
            
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            # Load V-JEPA
            vjepa1 = cache.get_vjepa()
            assert vjepa1 is mock_vjepa_instance1
            
            # Clear
            cache.clear()
            
            # Reload V-JEPA (should be different instance)
            vjepa2 = cache.get_vjepa()
            assert vjepa2 is mock_vjepa_instance2
            assert vjepa2 is not vjepa1
            
            # Should have been called twice
            assert mock_vjepa.call_count == 2
    
    def test_clear_thread_safety(self):
        """Test clear is thread-safe"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock_vjepa, \
             patch('src.utils.model_cache.CLIPEmbedder') as mock_clip:
            
            mock_vjepa.return_value = MagicMock()
            mock_clip.return_value = MagicMock()
            
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            # Load models
            cache.get_vjepa()
            cache.get_clip()
            
            errors = []
            
            def clear_cache():
                try:
                    cache.clear()
                except Exception as e:
                    errors.append(e)
            
            # Multiple threads clearing simultaneously
            threads = [
                threading.Thread(target=clear_cache)
                for _ in range(10)
            ]
            
            for t in threads:
                t.start()
            
            for t in threads:
                t.join()
            
            # No errors should occur
            assert len(errors) == 0
            assert cache._vjepa is None
            assert cache._clip is None


class TestEmbedderCacheStats:
    """Test statistics methods"""
    
    def test_get_stats_empty_cache(self):
        """Test get_stats on empty cache"""
        cache = EmbedderCache()
        cache._vjepa = None
        cache._clip = None
        
        stats = cache.get_stats()
        
        assert stats['vjepa_loaded'] is False
        assert stats['clip_loaded'] is False
        assert stats['total_models_loaded'] == 0
    
    def test_get_stats_vjepa_only(self):
        """Test get_stats with V-JEPA loaded"""
        with patch('src.utils.model_cache.VJEPAEmbedder'):
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            cache.get_vjepa()
            
            stats = cache.get_stats()
            
            assert stats['vjepa_loaded'] is True
            assert stats['clip_loaded'] is False
            assert stats['total_models_loaded'] == 1
    
    def test_get_stats_clip_only(self):
        """Test get_stats with CLIP loaded"""
        with patch('src.utils.model_cache.CLIPEmbedder'):
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            cache.get_clip()
            
            stats = cache.get_stats()
            
            assert stats['vjepa_loaded'] is False
            assert stats['clip_loaded'] is True
            assert stats['total_models_loaded'] == 1
    
    def test_get_stats_all_loaded(self):
        """Test get_stats with all models loaded"""
        with patch('src.utils.model_cache.VJEPAEmbedder'), \
             patch('src.utils.model_cache.CLIPEmbedder'):
            
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            cache.get_vjepa()
            cache.get_clip()
            
            stats = cache.get_stats()
            
            assert stats['vjepa_loaded'] is True
            assert stats['clip_loaded'] is True
            assert stats['total_models_loaded'] == 2


class TestEmbedderCacheEdgeCases:
    """Test edge cases and error handling"""
    
    def test_model_loading_error_vjepa(self):
        """Test error handling when V-JEPA fails to load"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock:
            mock.side_effect = Exception("Model loading failed")
            
            cache = EmbedderCache()
            cache._vjepa = None
            
            with pytest.raises(Exception) as exc_info:
                cache.get_vjepa()
            
            assert "Model loading failed" in str(exc_info.value)
            assert cache._vjepa is None
    
    def test_model_loading_error_clip(self):
        """Test error handling when CLIP fails to load"""
        with patch('src.utils.model_cache.CLIPEmbedder') as mock:
            mock.side_effect = Exception("Model loading failed")
            
            cache = EmbedderCache()
            cache._clip = None
            
            with pytest.raises(Exception) as exc_info:
                cache.get_clip()
            
            assert "Model loading failed" in str(exc_info.value)
            assert cache._clip is None
    
    def test_model_loading_memory_error(self):
        """Test handling of memory errors during loading"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock:
            mock.side_effect = MemoryError("Out of memory")
            
            cache = EmbedderCache()
            cache._vjepa = None
            
            with pytest.raises(MemoryError):
                cache.get_vjepa()
            
            assert cache._vjepa is None
    
    def test_clear_partial_cache(self):
        """Test clearing cache with only one model loaded"""
        with patch('src.utils.model_cache.VJEPAEmbedder'):
            cache = EmbedderCache()
            cache._vjepa = None
            cache._clip = None
            
            # Load only V-JEPA
            cache.get_vjepa()
            
            assert cache._vjepa is not None
            assert cache._clip is None
            
            # Clear should handle partial state
            cache.clear()
            
            assert cache._vjepa is None
            assert cache._clip is None


class TestEmbedderCachePerformance:
    """Test performance characteristics"""
    
    def test_cache_access_performance(self):
        """Test cached access is fast"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock:
            mock.return_value = MagicMock()
            
            cache = EmbedderCache()
            cache._vjepa = None
            
            # First access (loads model)
            start = time.time()
            cache.get_vjepa()
            first_access_time = time.time() - start
            
            # Subsequent accesses (should be instant from cache)
            start = time.time()
            for _ in range(100):
                cache.get_vjepa()
            cached_access_time = time.time() - start
            
            # Cached access should be much faster
            assert cached_access_time < first_access_time * 0.1
            
            # Model should only be loaded once
            assert mock.call_count == 1
    
    def test_concurrent_access_no_duplicate_loading(self):
        """Test concurrent access doesn't cause duplicate loading"""
        with patch('src.utils.model_cache.VJEPAEmbedder') as mock:
            load_count = [0]
            
            def slow_load(*args, **kwargs):
                load_count[0] += 1
                time.sleep(0.2)  # Simulate slow load
                return MagicMock()
            
            mock.side_effect = slow_load
            
            cache = EmbedderCache()
            cache._vjepa = None
            
            def access_vjepa():
                cache.get_vjepa()
            
            # 10 threads access simultaneously
            threads = [
                threading.Thread(target=access_vjepa)
                for _ in range(10)
            ]
            
            for t in threads:
                t.start()
            
            for t in threads:
                t.join()
            
            # Model should only be loaded once despite 10 concurrent accesses
            assert load_count[0] == 1
            assert mock.call_count == 1


# Pytest configuration
pytestmark = pytest.mark.unit

