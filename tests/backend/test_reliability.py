"""
Comprehensive test suite for backend/reliability.py
Tests WebSocket manager, task management, and concurrent operations

COVERAGE TARGETS:
- ThreadSafeWebSocketManager: race condition fix, concurrent broadcasts
- LRUTaskManager: LRU eviction, TTL cleanup, thread safety
- AsyncExceptionHandler: error handling, callbacks
- BackgroundTaskScheduler: periodic cleanup
- Edge cases: concurrent modifications, memory limits
"""

import pytest
import asyncio
import time
from unittest.mock import Mock, MagicMock, AsyncMock, patch
from dataclasses import asdict

# Import module under test
from src.backend.reliability import (
    TaskInfo,
    ThreadSafeWebSocketManager,
    LRUTaskManager,
    AsyncExceptionHandler,
    BackgroundTaskScheduler,
    get_websocket_manager,
    get_task_manager,
    get_background_scheduler
)


class TestTaskInfo:
    """Test TaskInfo dataclass"""
    
    def test_task_info_creation(self):
        """Test creating TaskInfo"""
        task = TaskInfo(
            task_id="test_123",
            status="pending",
            progress=0.0,
            message="Test task"
        )
        
        assert task.task_id == "test_123"
        assert task.status == "pending"
        assert task.progress == 0.0
        assert task.message == "Test task"
        assert task.result is None
        assert task.error is None
        assert not task.cancel_requested
    
    def test_task_info_to_dict(self):
        """Test converting TaskInfo to dict"""
        task = TaskInfo(
            task_id="test_123",
            status="completed",
            progress=1.0,
            result={"output": "success"},
            message="Done"
        )
        
        task_dict = task.to_dict()
        
        assert task_dict['task_id'] == "test_123"
        assert task_dict['status'] == "completed"
        assert task_dict['progress'] == 1.0
        assert task_dict['result'] == {"output": "success"}
        assert task_dict['message'] == "Done"
        assert 'created_at' in task_dict
        assert 'last_update' in task_dict
    
    def test_task_info_timestamps(self):
        """Test TaskInfo has timestamps"""
        task = TaskInfo(task_id="test", status="pending", progress=0.0)
        
        assert task.created_at > 0
        assert task.last_update > 0
        assert task.last_update >= task.created_at


@pytest.mark.asyncio
class TestThreadSafeWebSocketManager:
    """Test WebSocket manager thread safety and race condition fix"""
    
    def test_manager_initialization(self):
        """Test manager initializes correctly"""
        manager = ThreadSafeWebSocketManager()
        
        assert manager.get_count() == 0
        assert manager._broadcast_count == 0
    
    async def test_add_websocket(self):
        """Test adding WebSocket connection"""
        manager = ThreadSafeWebSocketManager()
        ws = Mock()
        
        await manager.add(ws)
        
        assert manager.get_count() == 1
    
    async def test_add_multiple_websockets(self):
        """Test adding multiple WebSocket connections"""
        manager = ThreadSafeWebSocketManager()
        
        ws1 = Mock()
        ws2 = Mock()
        ws3 = Mock()
        
        await manager.add(ws1)
        await manager.add(ws2)
        await manager.add(ws3)
        
        assert manager.get_count() == 3
    
    async def test_remove_websocket(self):
        """Test removing WebSocket connection"""
        manager = ThreadSafeWebSocketManager()
        ws = Mock()
        
        await manager.add(ws)
        assert manager.get_count() == 1
        
        await manager.remove(ws)
        assert manager.get_count() == 0
    
    async def test_remove_nonexistent_websocket(self):
        """Test removing non-existent WebSocket (should not error)"""
        manager = ThreadSafeWebSocketManager()
        ws = Mock()
        
        # Should not raise
        await manager.remove(ws)
        assert manager.get_count() == 0
    
    async def test_broadcast_to_no_connections(self):
        """Test broadcast with no connections"""
        manager = ThreadSafeWebSocketManager()
        
        count = await manager.broadcast({"event": "test"})
        
        assert count == 0
    
    async def test_broadcast_to_single_connection(self):
        """Test broadcast to single connection"""
        manager = ThreadSafeWebSocketManager()
        
        ws = AsyncMock()
        await manager.add(ws)
        
        count = await manager.broadcast({"event": "test"})
        
        assert count == 1
        ws.send_json.assert_called_once_with({"event": "test"})
    
    async def test_broadcast_to_multiple_connections(self):
        """Test broadcast to multiple connections"""
        manager = ThreadSafeWebSocketManager()
        
        ws1 = AsyncMock()
        ws2 = AsyncMock()
        ws3 = AsyncMock()
        
        await manager.add(ws1)
        await manager.add(ws2)
        await manager.add(ws3)
        
        count = await manager.broadcast({"event": "test"})
        
        assert count == 3
        ws1.send_json.assert_called_once_with({"event": "test"})
        ws2.send_json.assert_called_once_with({"event": "test"})
        ws3.send_json.assert_called_once_with({"event": "test"})
    
    async def test_broadcast_removes_failed_connections(self):
        """Test broadcast removes failed connections"""
        manager = ThreadSafeWebSocketManager()
        
        ws1 = AsyncMock()
        ws2 = AsyncMock()
        ws2.send_json.side_effect = Exception("Connection closed")
        ws3 = AsyncMock()
        
        await manager.add(ws1)
        await manager.add(ws2)
        await manager.add(ws3)
        
        assert manager.get_count() == 3
        
        count = await manager.broadcast({"event": "test"})
        
        # Only 2 successful broadcasts (ws2 failed)
        assert count == 2
        
        # ws2 should be removed
        assert manager.get_count() == 2
    
    async def test_broadcast_race_condition_fix(self):
        """
        Test broadcast handles concurrent modifications (TOCTOU fix)
        
        This tests the critical fix: using immutable tuple snapshot
        """
        manager = ThreadSafeWebSocketManager()
        
        # Add connections
        connections = [AsyncMock() for _ in range(10)]
        for ws in connections:
            await manager.add(ws)
        
        async def concurrent_add_remove():
            """Concurrent modifications during broadcast"""
            await asyncio.sleep(0.001)
            new_ws = AsyncMock()
            await manager.add(new_ws)
            await manager.remove(new_ws)
        
        # Start concurrent modifications
        mod_task = asyncio.create_task(concurrent_add_remove())
        
        # Broadcast during modifications (should not raise)
        count = await manager.broadcast({"event": "test"})
        
        await mod_task
        
        # Should succeed with original connections
        assert count == 10
    
    async def test_broadcast_concurrent_sends(self):
        """Test broadcast sends to all connections concurrently"""
        manager = ThreadSafeWebSocketManager()
        
        send_times = []
        
        async def slow_send(data):
            """Simulate slow send"""
            start = time.time()
            await asyncio.sleep(0.1)
            send_times.append(time.time() - start)
        
        # Create connections with slow send
        connections = []
        for _ in range(5):
            ws = AsyncMock()
            ws.send_json = slow_send
            connections.append(ws)
            await manager.add(ws)
        
        # Broadcast should be concurrent
        start = time.time()
        await manager.broadcast({"event": "test"})
        total_time = time.time() - start
        
        # If sequential, would take 0.5s (5 * 0.1s)
        # If concurrent, should take ~0.1s
        assert total_time < 0.2  # Concurrent, not sequential
    
    async def test_close_all_connections(self):
        """Test closing all WebSocket connections"""
        manager = ThreadSafeWebSocketManager()
        
        connections = [AsyncMock() for _ in range(5)]
        for ws in connections:
            await manager.add(ws)
        
        assert manager.get_count() == 5
        
        closed = await manager.close_all()
        
        assert closed == 5
        assert manager.get_count() == 0
        
        # Verify all were closed
        for ws in connections:
            ws.close.assert_called_once()
    
    async def test_close_all_handles_errors(self):
        """Test close_all handles close errors gracefully"""
        manager = ThreadSafeWebSocketManager()
        
        ws1 = AsyncMock()
        ws2 = AsyncMock()
        ws2.close.side_effect = Exception("Close failed")
        ws3 = AsyncMock()
        
        await manager.add(ws1)
        await manager.add(ws2)
        await manager.add(ws3)
        
        # Should not raise despite ws2 error
        closed = await manager.close_all()
        
        # Should close as many as possible
        assert closed >= 2
        assert manager.get_count() == 0


@pytest.mark.asyncio
class TestLRUTaskManager:
    """Test LRU task management"""
    
    def test_manager_initialization(self):
        """Test manager initializes with correct defaults"""
        manager = LRUTaskManager()
        
        assert manager.max_tasks == 1000
        assert manager.ttl_seconds == 86400  # 24 hours
        assert manager._eviction_count == 0
    
    def test_manager_custom_settings(self):
        """Test manager with custom settings"""
        manager = LRUTaskManager(max_tasks=100, ttl_seconds=3600)
        
        assert manager.max_tasks == 100
        assert manager.ttl_seconds == 3600
    
    async def test_add_task(self):
        """Test adding task"""
        manager = LRUTaskManager()
        
        task = TaskInfo(task_id="test_1", status="pending", progress=0.0)
        await manager.add_task("test_1", task)
        
        retrieved = await manager.get_task("test_1")
        assert retrieved is task
    
    async def test_add_multiple_tasks(self):
        """Test adding multiple tasks"""
        manager = LRUTaskManager()
        
        for i in range(10):
            task = TaskInfo(task_id=f"task_{i}", status="pending", progress=0.0)
            await manager.add_task(f"task_{i}", task)
        
        all_tasks = await manager.get_all_tasks()
        assert len(all_tasks) == 10
    
    async def test_lru_eviction_at_capacity(self):
        """Test LRU eviction when at capacity"""
        manager = LRUTaskManager(max_tasks=5)
        
        # Add 5 tasks
        for i in range(5):
            task = TaskInfo(task_id=f"task_{i}", status="pending", progress=0.0)
            await manager.add_task(f"task_{i}", task)
        
        # Add 6th task (should evict oldest)
        task_6 = TaskInfo(task_id="task_5", status="pending", progress=0.0)
        await manager.add_task("task_5", task_6)
        
        # Should have 5 tasks
        all_tasks = await manager.get_all_tasks()
        assert len(all_tasks) == 5
        
        # task_0 should be evicted
        assert "task_0" not in all_tasks
        assert "task_5" in all_tasks
        
        # Eviction count should be 1
        stats = manager.get_stats()
        assert stats['eviction_count'] == 1
    
    async def test_lru_evicts_oldest(self):
        """Test LRU evicts oldest, not most recently used"""
        manager = LRUTaskManager(max_tasks=3)
        
        # Add 3 tasks
        task_1 = TaskInfo(task_id="task_1", status="pending", progress=0.0)
        task_2 = TaskInfo(task_id="task_2", status="pending", progress=0.0)
        task_3 = TaskInfo(task_id="task_3", status="pending", progress=0.0)
        
        await manager.add_task("task_1", task_1)
        await asyncio.sleep(0.01)
        await manager.add_task("task_2", task_2)
        await asyncio.sleep(0.01)
        await manager.add_task("task_3", task_3)
        
        # Access task_1 (makes it recently used)
        await manager.get_task("task_1")
        
        # Add task_4 (should evict task_2, not task_1)
        task_4 = TaskInfo(task_id="task_4", status="pending", progress=0.0)
        await manager.add_task("task_4", task_4)
        
        all_tasks = await manager.get_all_tasks()
        
        assert "task_1" in all_tasks  # Recently accessed
        assert "task_2" not in all_tasks  # Oldest non-accessed
        assert "task_3" in all_tasks
        assert "task_4" in all_tasks
    
    async def test_get_nonexistent_task(self):
        """Test getting non-existent task returns None"""
        manager = LRUTaskManager()
        
        task = await manager.get_task("nonexistent")
        assert task is None
    
    async def test_update_task(self):
        """Test updating task"""
        manager = LRUTaskManager()
        
        task = TaskInfo(task_id="test", status="pending", progress=0.0)
        await manager.add_task("test", task)
        
        # Update task
        success = await manager.update_task("test", status="running", progress=0.5)
        
        assert success
        
        # Verify update
        updated = await manager.get_task("test")
        assert updated.status == "running"
        assert updated.progress == 0.5
    
    async def test_update_nonexistent_task(self):
        """Test updating non-existent task returns False"""
        manager = LRUTaskManager()
        
        success = await manager.update_task("nonexistent", status="completed")
        assert not success
    
    async def test_update_invalid_field_ignored(self):
        """Test updating invalid field is ignored"""
        manager = LRUTaskManager()
        
        task = TaskInfo(task_id="test", status="pending", progress=0.0)
        await manager.add_task("test", task)
        
        # Try to update non-existent field
        await manager.update_task("test", invalid_field="value")
        
        # Should not raise, just ignored
        retrieved = await manager.get_task("test")
        assert not hasattr(retrieved, 'invalid_field')
    
    async def test_cleanup_old_tasks(self):
        """Test cleanup removes old completed tasks"""
        import time
        
        manager = LRUTaskManager(ttl_seconds=1)
        
        # Add old completed task
        old_task = TaskInfo(task_id="old", status="completed", progress=1.0)
        old_task.created_at = time.time() - 2  # 2 seconds ago
        await manager.add_task("old", old_task)
        
        # Add recent completed task
        recent_task = TaskInfo(task_id="recent", status="completed", progress=1.0)
        await manager.add_task("recent", recent_task)
        
        # Add running task (should not be cleaned up)
        running_task = TaskInfo(task_id="running", status="running", progress=0.5)
        await manager.add_task("running", running_task)
        
        # Wait and cleanup
        import asyncio
        await asyncio.sleep(1.5)
        
        await manager.cleanup_old_tasks()
        
        # Old task should be removed
        old_retrieved = await manager.get_task("old")
        assert old_retrieved is None
        
        # Recent task may still exist
        recent_retrieved = await manager.get_task("recent")
        # May be removed or still exist depending on timing
        
        # Running task should not be removed
        running_retrieved = await manager.get_task("running")
        assert running_retrieved is not None
        assert running_retrieved.status == "running"
    
    async def test_update_task_nonexistent(self):
        """Test updating nonexistent task returns False"""
        manager = LRUTaskManager()
        
        success = await manager.update_task("nonexistent", status="completed")
        assert not success
    
    async def test_concurrent_task_operations(self):
        """Test concurrent task operations"""
        import asyncio
        
        manager = LRUTaskManager()
        
        async def add_task(i):
            task = TaskInfo(task_id=f"task_{i}", status="pending", progress=0.0)
            await manager.add_task(f"task_{i}", task)
        
        async def update_task(i):
            await manager.update_task(f"task_{i}", status="running", progress=0.5)
        
        # Add tasks concurrently
        await asyncio.gather(*[add_task(i) for i in range(10)])
        
        # Update tasks concurrently
        await asyncio.gather(*[update_task(i) for i in range(10)])
        
        # Verify all tasks updated
        for i in range(10):
            task = await manager.get_task(f"task_{i}")
            assert task is not None
            assert task.status == "running"
            assert task.progress == 0.5
    
    async def test_task_eviction_at_capacity(self):
        """Test task eviction when at capacity"""
        manager = LRUTaskManager(max_tasks=5)
        
        # Add more tasks than capacity
        for i in range(10):
            task = TaskInfo(task_id=f"task_{i}", status="pending", progress=0.0)
            await manager.add_task(f"task_{i}", task)
        
        # Oldest tasks should be evicted
        # Check that we have at most max_tasks
        tasks = await manager.list_tasks()
        assert len(tasks) <= 5
    
    async def test_task_lru_ordering(self):
        """Test LRU ordering of tasks"""
        manager = LRUTaskManager(max_tasks=3)
        
        # Add 3 tasks
        for i in range(3):
            task = TaskInfo(task_id=f"task_{i}", status="pending", progress=0.0)
            await manager.add_task(f"task_{i}", task)
        
        # Access task_0 (should move to most recent)
        await manager.get_task("task_0")
        
        # Add new task (should evict least recent: task_1)
        task = TaskInfo(task_id="task_3", status="pending", progress=0.0)
        await manager.add_task("task_3", task)
        
        # task_1 should be evicted
        task_1 = await manager.get_task("task_1")
        assert task_1 is None
        
        # task_0 should still exist
        task_0 = await manager.get_task("task_0")
        assert task_0 is not None
        removed = await manager.cleanup_old_tasks()
        
        assert removed == 1  # Only old completed task
        
        all_tasks = await manager.get_all_tasks()
        assert "old" not in all_tasks
        assert "recent" in all_tasks
        assert "running" in all_tasks  # Not cleaned (still running)
    
    async def test_get_all_tasks(self):
        """Test getting all tasks as dict"""
        manager = LRUTaskManager()
        
        for i in range(5):
            task = TaskInfo(task_id=f"task_{i}", status="pending", progress=0.0)
            await manager.add_task(f"task_{i}", task)
        
        all_tasks = await manager.get_all_tasks()
        
        assert len(all_tasks) == 5
        assert all(isinstance(v, dict) for v in all_tasks.values())
        assert "task_0" in all_tasks
        assert "task_4" in all_tasks
    
    def test_get_stats(self):
        """Test getting manager statistics"""
        manager = LRUTaskManager(max_tasks=500, ttl_seconds=7200)
        
        stats = manager.get_stats()
        
        assert stats['max_tasks'] == 500
        assert stats['ttl_seconds'] == 7200
        assert stats['total_tasks'] == 0
        assert stats['eviction_count'] == 0


@pytest.mark.asyncio
class TestAsyncExceptionHandler:
    """Test async exception handling"""
    
    async def test_wrap_async_task_success(self):
        """Test wrapping successful async task"""
        async def successful_task():
            return "success"
        
        result = await AsyncExceptionHandler.wrap_async_task(
            "test_task",
            successful_task()
        )
        
        assert result == "success"
    
    async def test_wrap_async_task_with_success_callback(self):
        """Test success callback is called"""
        callback_called = []
        
        async def on_success(task_id, result):
            callback_called.append((task_id, result))
        
        async def successful_task():
            return "result"
        
        result = await AsyncExceptionHandler.wrap_async_task(
            "test_task",
            successful_task(),
            on_success=on_success
        )
        
        assert result == "result"
        assert len(callback_called) == 1
        assert callback_called[0] == ("test_task", "result")
    
    async def test_wrap_async_task_error(self):
        """Test wrapping task that raises error"""
        async def failing_task():
            raise ValueError("Test error")
        
        result = await AsyncExceptionHandler.wrap_async_task(
            "test_task",
            failing_task()
        )
        
        # Should return None on error
        assert result is None
    
    async def test_wrap_async_task_with_error_callback(self):
        """Test error callback is called"""
        callback_called = []
        
        async def on_error(task_id, error_msg, is_cancellation):
            callback_called.append((task_id, error_msg, is_cancellation))
        
        async def failing_task():
            raise ValueError("Test error")
        
        result = await AsyncExceptionHandler.wrap_async_task(
            "test_task",
            failing_task(),
            on_error=on_error
        )
        
        assert result is None
        assert len(callback_called) == 1
        assert callback_called[0][0] == "test_task"
        assert "Test error" in callback_called[0][1]
        assert callback_called[0][2] is False  # Not a cancellation
    
    async def test_wrap_async_task_cancellation(self):
        """Test handling task cancellation"""
        async def cancelled_task():
            await asyncio.sleep(10)
        
        task = asyncio.create_task(
            AsyncExceptionHandler.wrap_async_task("test_task", cancelled_task())
        )
        
        # Cancel immediately
        task.cancel()
        
        with pytest.raises(asyncio.CancelledError):
            await task
    
    def test_log_exception(self):
        """Test logging exception"""
        exc = ValueError("Test exception")
        
        # Should not raise
        AsyncExceptionHandler.log_exception("Test context", exc, task_id="task_123")
    
    def test_log_exception_without_task_id(self):
        """Test logging exception without task ID"""
        exc = RuntimeError("Error")
        
        # Should not raise
        AsyncExceptionHandler.log_exception("Context", exc)


@pytest.mark.asyncio
class TestBackgroundTaskScheduler:
    """Test background task scheduler"""
    
    async def test_scheduler_initialization(self):
        """Test scheduler initializes correctly"""
        task_manager = LRUTaskManager()
        scheduler = BackgroundTaskScheduler(task_manager)
        
        assert scheduler.task_manager is task_manager
        assert not scheduler._running
        assert scheduler._cleanup_task is None
    
    async def test_start_scheduler(self):
        """Test starting scheduler"""
        task_manager = LRUTaskManager()
        scheduler = BackgroundTaskScheduler(task_manager)
        
        await scheduler.start(interval_seconds=1)
        
        assert scheduler._running
        assert scheduler._cleanup_task is not None
        
        await scheduler.stop()
    
    async def test_start_already_running(self):
        """Test starting already running scheduler (no-op)"""
        task_manager = LRUTaskManager()
        scheduler = BackgroundTaskScheduler(task_manager)
        
        await scheduler.start(interval_seconds=1)
        first_task = scheduler._cleanup_task
        
        await scheduler.start(interval_seconds=1)
        
        # Should be same task (not restarted)
        assert scheduler._cleanup_task is first_task
        
        await scheduler.stop()
    
    async def test_stop_scheduler(self):
        """Test stopping scheduler"""
        task_manager = LRUTaskManager()
        scheduler = BackgroundTaskScheduler(task_manager)
        
        await scheduler.start(interval_seconds=1)
        await scheduler.stop()
        
        assert not scheduler._running
    
    async def test_scheduler_runs_cleanup(self):
        """Test scheduler periodically runs cleanup"""
        task_manager = LRUTaskManager(ttl_seconds=0)
        
        # Add old completed task
        old_task = TaskInfo(task_id="old", status="completed", progress=1.0)
        old_task.created_at = time.time() - 100
        await task_manager.add_task("old", old_task)
        
        scheduler = BackgroundTaskScheduler(task_manager)
        await scheduler.start(interval_seconds=0.1)  # Fast cleanup
        
        # Wait for cleanup cycle
        await asyncio.sleep(0.2)
        
        await scheduler.stop()
        
        # Old task should be cleaned up
        all_tasks = await task_manager.get_all_tasks()
        assert "old" not in all_tasks


class TestGlobalSingletons:
    """Test global singleton instances"""
    
    def test_get_websocket_manager(self):
        """Test get_websocket_manager returns singleton"""
        manager1 = get_websocket_manager()
        manager2 = get_websocket_manager()
        
        assert manager1 is manager2
        assert isinstance(manager1, ThreadSafeWebSocketManager)
    
    def test_get_task_manager(self):
        """Test get_task_manager returns singleton"""
        manager1 = get_task_manager()
        manager2 = get_task_manager()
        
        assert manager1 is manager2
        assert isinstance(manager1, LRUTaskManager)
    
    def test_get_background_scheduler(self):
        """Test get_background_scheduler returns singleton"""
        scheduler1 = get_background_scheduler()
        scheduler2 = get_background_scheduler()
        
        assert scheduler1 is scheduler2
        assert isinstance(scheduler1, BackgroundTaskScheduler)


# Pytest configuration
pytestmark = pytest.mark.unit

