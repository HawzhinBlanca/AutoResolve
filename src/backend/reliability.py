"""
Backend Reliability - AutoResolve V5.0
APPLE-GRADE: Thread-safe operations and resource management

Fixes:
- WebSocket race conditions
- Memory leaks in task management
- Exception handling

Architecture:
- Thread-safe patterns
- LRU caching for memory management
- Comprehensive error handling
"""

import asyncio
import logging
import time
from typing import Dict, Set, Any, Optional
from collections import OrderedDict
from datetime import datetime, timedelta
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TaskInfo:
    """Task information with metadata"""
    task_id: str
    status: str
    progress: float
    result: Optional[Dict] = None
    error: Optional[str] = None
    message: str = ""
    created_at: float = field(default_factory=time.time)
    last_update: float = field(default_factory=time.time)
    cancel_requested: bool = False
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "task_id": self.task_id,
            "status": self.status,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
            "message": self.message,
            "created_at": self.created_at,
            "last_update": self.last_update,
            "cancel_requested": self.cancel_requested
        }


class ThreadSafeWebSocketManager:
    """
    Thread-safe WebSocket connection manager
    FIXES: Race condition in broadcast
    
    Uses asyncio.Lock for thread-safety
    """
    
    def __init__(self):
        self._connections: Set = set()
        self._lock = asyncio.Lock()
        self._broadcast_count = 0
    
    async def add(self, websocket) -> None:
        """Add WebSocket connection (thread-safe)"""
        async with self._lock:
            self._connections.add(websocket)
            logger.info(f"WebSocket added (total: {len(self._connections)})")
    
    async def remove(self, websocket) -> None:
        """Remove WebSocket connection (thread-safe)"""
        async with self._lock:
            self._connections.discard(websocket)
            logger.info(f"WebSocket removed (total: {len(self._connections)})")
    
    async def broadcast(self, data: Dict) -> int:
        """
        Broadcast message to all connections (thread-safe with concurrent sends)
        
        PRODUCTION FIX:
        - Uses immutable tuple to prevent iteration issues
        - Concurrent sends with asyncio.gather
        - Proper error handling per connection
        
        Returns: Number of successful broadcasts
        """
        # Get immutable snapshot of connections
        async with self._lock:
            connections_snapshot = tuple(self._connections)  # Immutable!
        
        if not connections_snapshot:
            return 0
        
        # Broadcast to all connections concurrently
        tasks = [
            self._send_to_websocket(ws, data)
            for ws in connections_snapshot
        ]
        
        # Gather results with exception handling
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Identify failed connections
        failed_connections = [
            ws for ws, result in zip(connections_snapshot, results)
            if isinstance(result, Exception)
        ]
        
        # Remove failed connections
        if failed_connections:
            async with self._lock:
                for ws in failed_connections:
                    self._connections.discard(ws)
            logger.info(f"Removed {len(failed_connections)} disconnected WebSockets")
        
        successful = len([r for r in results if not isinstance(r, Exception)])
        self._broadcast_count += 1
        
        return successful
    
    async def _send_to_websocket(self, websocket, data: Dict) -> None:
        """
        Send to single websocket with error handling
        
        Raises exception on failure for gather() to catch
        """
        try:
            await websocket.send_json(data)
        except Exception as e:
            logger.debug(f"WebSocket send failed: {e}")
            raise  # Re-raise for gather() to handle
    
    def get_count(self) -> int:
        """Get number of active connections"""
        return len(self._connections)
    
    async def close_all(self) -> int:
        """Close all WebSocket connections"""
        async with self._lock:
            connections_snapshot = self._connections.copy()
            self._connections.clear()
        
        closed = 0
        for websocket in connections_snapshot:
            try:
                await websocket.close()
                closed += 1
            except Exception:
                pass
        
        logger.info(f"Closed {closed} WebSocket connections")
        return closed


class LRUTaskManager:
    """
    LRU (Least Recently Used) task manager
    FIXES: Memory leak in task management
    
    Automatically evicts old tasks to prevent unbounded growth
    """
    
    def __init__(self, max_tasks: int = 1000, ttl_seconds: int = 86400):
        """
        Initialize LRU task manager
        
        Args:
            max_tasks: Maximum number of tasks to keep
            ttl_seconds: Time to live for completed tasks (default: 24 hours)
        """
        self.max_tasks = max_tasks
        self.ttl_seconds = ttl_seconds
        self._tasks: OrderedDict[str, TaskInfo] = OrderedDict()
        self._lock = asyncio.Lock()
        self._eviction_count = 0
    
    async def add_task(self, task_id: str, task_info: TaskInfo) -> None:
        """Add task (thread-safe with LRU eviction)"""
        async with self._lock:
            # Remove oldest if at capacity
            if len(self._tasks) >= self.max_tasks:
                oldest_id = next(iter(self._tasks))
                evicted = self._tasks.pop(oldest_id)
                self._eviction_count += 1
                logger.info(f"Evicted task {oldest_id} (status: {evicted.status})")
            
            self._tasks[task_id] = task_info
            self._tasks.move_to_end(task_id)  # Mark as most recently used
    
    async def get_task(self, task_id: str) -> Optional[TaskInfo]:
        """Get task and mark as recently used"""
        async with self._lock:
            if task_id in self._tasks:
                self._tasks.move_to_end(task_id)  # Mark as recently used
                return self._tasks[task_id]
        return None
    
    async def update_task(self, task_id: str, **kwargs) -> bool:
        """Update task fields (thread-safe)"""
        async with self._lock:
            if task_id not in self._tasks:
                return False
            
            task = self._tasks[task_id]
            for key, value in kwargs.items():
                if hasattr(task, key):
                    setattr(task, key, value)
            
            task.last_update = time.time()
            self._tasks.move_to_end(task_id)  # Mark as recently used
            return True
    
    async def cleanup_old_tasks(self) -> int:
        """Remove tasks older than TTL"""
        async with self._lock:
            now = time.time()
            to_remove = []
            
            for task_id, task in self._tasks.items():
                age_seconds = now - task.created_at
                
                # Remove if completed/failed and older than TTL
                if task.status in {"completed", "failed", "cancelled"}:
                    if age_seconds > self.ttl_seconds:
                        to_remove.append(task_id)
            
            for task_id in to_remove:
                self._tasks.pop(task_id)
            
            if to_remove:
                logger.info(f"Cleaned up {len(to_remove)} old tasks")
            
            return len(to_remove)
    
    async def get_all_tasks(self) -> Dict[str, Dict]:
        """Get all tasks as dict"""
        async with self._lock:
            return {tid: task.to_dict() for tid, task in self._tasks.items()}
    
    def get_stats(self) -> Dict:
        """Get manager statistics"""
        return {
            "total_tasks": len(self._tasks),
            "max_tasks": self.max_tasks,
            "eviction_count": self._eviction_count,
            "ttl_seconds": self.ttl_seconds
        }


class AsyncExceptionHandler:
    """
    Centralized async exception handling
    FIXES: Unhandled exceptions in async pipeline
    
    Provides consistent error handling and logging
    """
    
    @staticmethod
    async def wrap_async_task(
        task_id: str,
        coro,
        on_success=None,
        on_error=None
    ) -> Optional[Any]:
        """
        Wrap async coroutine with comprehensive error handling
        
        Args:
            task_id: Task identifier for logging
            coro: Coroutine to execute
            on_success: Optional callback for success
            on_error: Optional callback for error
        
        Returns: Result or None on error
        """
        try:
            result = await coro
            
            if on_success:
                await on_success(task_id, result)
            
            return result
        
        except asyncio.CancelledError:
            logger.info(f"Task {task_id} was cancelled")
            if on_error:
                await on_error(task_id, "cancelled", is_cancellation=True)
            raise  # Re-raise cancellation
        
        except Exception as e:
            logger.error(f"Task {task_id} failed: {e}", exc_info=True)
            
            if on_error:
                await on_error(task_id, str(e), is_cancellation=False)
            
            return None
    
    @staticmethod
    def log_exception(context: str, exception: Exception, task_id: Optional[str] = None) -> None:
        """Log exception with context"""
        prefix = f"[Task {task_id}] " if task_id else ""
        logger.error(f"{prefix}{context}: {type(exception).__name__}: {exception}", exc_info=True)


class BackgroundTaskScheduler:
    """
    Manages background task cleanup and maintenance
    Prevents resource exhaustion
    """
    
    def __init__(self, task_manager: LRUTaskManager):
        self.task_manager = task_manager
        self._cleanup_task = None
        self._running = False
    
    async def start(self, interval_seconds: int = 3600) -> None:
        """Start periodic cleanup"""
        if self._running:
            return
        
        self._running = True
        self._cleanup_task = asyncio.create_task(
            self._cleanup_loop(interval_seconds)
        )
        logger.info(f"Started background cleanup (interval: {interval_seconds}s)")
    
    async def stop(self) -> None:
        """Stop periodic cleanup"""
        self._running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        logger.info("Stopped background cleanup")
    
    async def _cleanup_loop(self, interval_seconds: int) -> None:
        """Periodic cleanup loop"""
        while self._running:
            try:
                await asyncio.sleep(interval_seconds)
                
                if not self._running:
                    break
                
                # Cleanup old tasks
                removed = await self.task_manager.cleanup_old_tasks()
                
                # Log stats
                stats = self.task_manager.get_stats()
                logger.info(f"Cleanup cycle: removed {removed} tasks, current: {stats['total_tasks']}")
            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup loop error: {e}")
                await asyncio.sleep(60)  # Wait before retry


# Global instances (singletons)
_websocket_manager = ThreadSafeWebSocketManager()
_task_manager = LRUTaskManager(max_tasks=1000, ttl_seconds=86400)  # 24 hours
_background_scheduler = BackgroundTaskScheduler(_task_manager)


def get_websocket_manager() -> ThreadSafeWebSocketManager:
    """Get WebSocket manager singleton"""
    return _websocket_manager


def get_task_manager() -> LRUTaskManager:
    """Get task manager singleton"""
    return _task_manager


def get_background_scheduler() -> BackgroundTaskScheduler:
    """Get background scheduler singleton"""
    return _background_scheduler

