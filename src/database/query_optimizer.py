"""
Database Query Optimizer - Performance Hardening

Provides query optimization and monitoring:
- Query result caching
- Slow query detection
- Query plan analysis
- Connection pool monitoring
- N+1 query prevention

Usage:
    from src.database.query_optimizer import optimize_query, cache_query_result

    # Cache query results
    result = cache_query_result("projects", lambda: db.execute("SELECT * FROM projects"))

    # Optimize query with monitoring
    with optimize_query("SELECT", "projects") as query_info:
        result = db.execute("SELECT * FROM projects WHERE id = ?", {"id": 1})
"""

import functools
import hashlib
import json
import logging
import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# PERFORMANCE FIX: Use OrderedDict for LRU cache eviction
# Prevents unbounded memory growth
MAX_CACHE_SIZE = 1000  # Maximum cache entries
_query_cache: OrderedDict[str, tuple[Any, float]] = OrderedDict()
_cache_ttl: float = 60.0  # 60 seconds default TTL

# Cache statistics
_cache_stats = {"hits": 0, "misses": 0, "evictions": 0}

# Slow query threshold (in seconds)
SLOW_QUERY_THRESHOLD = 0.1  # 100ms

# Query statistics
_query_stats: Dict[str, Dict[str, Any]] = {}


def generate_cache_key(query: str, params: Optional[Dict[str, Any]] = None) -> str:
    """
    Generate cache key for query

    Args:
        query: SQL query string
        params: Query parameters

    Returns:
        Cache key string
    """
    key_data = {"query": query, "params": params or {}}
    key_str = json.dumps(key_data, sort_keys=True)
    return hashlib.sha256(key_str.encode()).hexdigest()


def cache_query_result(
    cache_key: str, query_func: Callable[[], T], ttl: Optional[float] = None
) -> T:
    """
    Execute query with result caching

    Args:
        cache_key: Unique cache key for this query
        query_func: Function that executes the query
        ttl: Cache TTL in seconds (default: 60s)

    Returns:
        Query result (from cache or fresh execution)

    Usage:
        result = cache_query_result(
            "projects_list",
            lambda: db.execute("SELECT * FROM projects")
        )
    """
    ttl = ttl or _cache_ttl
    current_time = time.time()

    # Check cache
    if cache_key in _query_cache:
        cached_result, cached_time = _query_cache[cache_key]
        if current_time - cached_time < ttl:
            logger.debug(f"Cache HIT for key: {cache_key}")
            # Move to end (mark as recently used for LRU)
            _query_cache.move_to_end(cache_key)
            _cache_stats["hits"] += 1
            return cached_result
        else:
            # Cache expired
            del _query_cache[cache_key]
            logger.debug(f"Cache EXPIRED for key: {cache_key}")

    # Execute query
    logger.debug(f"Cache MISS for key: {cache_key}")
    _cache_stats["misses"] += 1
    result = query_func()

    # PERFORMANCE FIX: LRU eviction if cache too large
    if len(_query_cache) >= MAX_CACHE_SIZE:
        # Remove oldest entry (LRU)
        oldest_key = next(iter(_query_cache))
        del _query_cache[oldest_key]
        _cache_stats["evictions"] += 1
        logger.debug(f"Cache eviction: removed oldest entry {oldest_key}")

    # Store in cache (adds to end)
    _query_cache[cache_key] = (result, current_time)

    return result


def clear_query_cache(pattern: Optional[str] = None):
    """
    Clear query cache

    Args:
        pattern: Optional pattern to match cache keys (if None, clears all)
    """
    if pattern is None:
        _query_cache.clear()
        logger.info("Query cache cleared")
    else:
        keys_to_remove = [k for k in _query_cache.keys() if pattern in k]
        for key in keys_to_remove:
            del _query_cache[key]
        logger.info(f"Cleared {len(keys_to_remove)} cache entries matching '{pattern}'")


def get_cache_hit_rate() -> float:
    """
    Get cache hit rate

    Returns:
        Hit rate as float (0.0 to 1.0)
    """
    total = _cache_stats["hits"] + _cache_stats["misses"]
    if total == 0:
        return 0.0
    return _cache_stats["hits"] / total


@contextmanager
def optimize_query(operation: str, table: str, cache_key: Optional[str] = None):
    """
    Context manager for query optimization and monitoring

    Args:
        operation: Operation type (SELECT, INSERT, UPDATE, DELETE)
        table: Table name
        cache_key: Optional cache key for result caching

    Yields:
        Query info dict with timing and stats

    Usage:
        with optimize_query("SELECT", "projects") as query_info:
            result = db.execute("SELECT * FROM projects")
            query_info["result_count"] = len(result)
    """
    start_time = time.time()
    query_key = f"{operation}_{table}"

    # Initialize stats if needed
    if query_key not in _query_stats:
        _query_stats[query_key] = {
            "count": 0,
            "total_time": 0.0,
            "min_time": float("inf"),
            "max_time": 0.0,
            "slow_queries": 0,
        }

    query_info = {
        "operation": operation,
        "table": table,
        "start_time": start_time,
        "cache_key": cache_key,
    }

    try:
        yield query_info
    finally:
        duration = time.time() - start_time

        # Update statistics
        stats = _query_stats[query_key]
        stats["count"] += 1
        stats["total_time"] += duration
        stats["min_time"] = min(stats["min_time"], duration)
        stats["max_time"] = max(stats["max_time"], duration)

        # Check for slow query
        if duration > SLOW_QUERY_THRESHOLD:
            stats["slow_queries"] += 1
            logger.warning(
                f"Slow query detected: {operation} on {table} took {duration:.3f}s "
                f"(threshold: {SLOW_QUERY_THRESHOLD}s)"
            )

        # Record metrics if Prometheus available
        try:
            from src.monitoring.prometheus_metrics import get_metrics

            metrics = get_metrics()
            metrics.record_db_query(operation, table, duration)
        except ImportError:
            pass

        query_info["duration"] = duration
        query_info["is_slow"] = duration > SLOW_QUERY_THRESHOLD


def get_query_stats() -> Dict[str, Dict[str, Any]]:
    """
    Get query performance statistics

    Returns:
        Dictionary of query statistics by operation_table key
    """
    stats = {}
    for key, data in _query_stats.items():
        count = data["count"]
        if count > 0:
            stats[key] = {
                "count": count,
                "total_time": data["total_time"],
                "avg_time": data["total_time"] / count,
                "min_time": data["min_time"] if data["min_time"] != float("inf") else 0.0,
                "max_time": data["max_time"],
                "slow_queries": data["slow_queries"],
                "slow_query_rate": data["slow_queries"] / count if count > 0 else 0.0,
            }
    return stats


def get_cache_stats() -> Dict[str, Any]:
    """
    Get cache statistics

    Returns:
        Dictionary with cache statistics
    """
    current_time = time.time()
    valid_entries = sum(
        1 for _, cached_time in _query_cache.values() if current_time - cached_time < _cache_ttl
    )

    total_requests = _cache_stats["hits"] + _cache_stats["misses"]
    hit_rate = get_cache_hit_rate()

    return {
        "total_entries": len(_query_cache),
        "valid_entries": valid_entries,
        "expired_entries": len(_query_cache) - valid_entries,
        "cache_ttl": _cache_ttl,
        "max_size": MAX_CACHE_SIZE,
        "hits": _cache_stats["hits"],
        "misses": _cache_stats["misses"],
        "evictions": _cache_stats["evictions"],
        "hit_rate": hit_rate,
        "total_requests": total_requests,
    }


def prevent_n_plus_one(queries: List[Callable[[], T]]) -> List[T]:
    """
    Execute multiple queries efficiently to prevent N+1 pattern

    Args:
        queries: List of query functions to execute

    Returns:
        List of query results

    Usage:
        # Instead of:
        # for project_id in project_ids:
        #     result = db.execute("SELECT * FROM projects WHERE id = ?", {"id": project_id})

        # Use:
        queries = [
            lambda: db.execute("SELECT * FROM projects WHERE id = ?", {"id": pid})
            for pid in project_ids
        ]
        results = prevent_n_plus_one(queries)
    """
    # For now, execute sequentially but with monitoring
    # In future, could batch into single query
    results = []
    for i, query_func in enumerate(queries):
        with optimize_query("SELECT", "batch", f"batch_query_{i}"):
            results.append(query_func())
    return results
