"""
Database Module - AutoResolve V5.0
Production-grade database abstraction
"""

from .connection import (
    DatabaseConfig,
    DatabaseConnection,
    DatabaseType,
    close_database,
    get_database,
)

__all__ = [
    "DatabaseConnection",
    "DatabaseConfig",
    "DatabaseType",
    "get_database",
    "close_database",
]
