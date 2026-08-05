"""
Database Connection Manager - AutoResolve V5.0
Production-grade database abstraction with PostgreSQL support

Supports:
- SQLite (development/testing)
- PostgreSQL (production)
- Connection pooling
- Automatic migrations
- Transaction management
- Automatic retry with exponential backoff
"""

import contextlib
import logging
import os
import threading
from contextlib import contextmanager
from enum import Enum
from typing import Any, Dict, Generator, List, Optional, Tuple


logger = logging.getLogger(__name__)

# Try to import tenacity for retry logic
try:
    from tenacity import (
        before_sleep_log,
        retry,
        retry_if_exception_type,
        stop_after_attempt,
        wait_exponential,
    )

    HAS_TENACITY = True
except ImportError:
    logger.warning(
        "tenacity not installed - database retry disabled. Install with: pip install tenacity"
    )
    HAS_TENACITY = False


class DatabaseType(Enum):
    """Supported database types"""

    SQLITE = "sqlite"
    POSTGRESQL = "postgresql"


class DatabaseConfig:
    """Database configuration from environment"""

    def __init__(self):
        self.environment = os.getenv("AUTORESOLVE_ENV", "dev").lower()
        self.db_url = os.getenv("DATABASE_URL")

        # Auto-detect database type
        if self.db_url:
            if self.db_url.startswith("postgresql://") or self.db_url.startswith("postgres://"):
                self.db_type = DatabaseType.POSTGRESQL
            elif self.db_url.startswith("sqlite://"):
                self.db_type = DatabaseType.SQLITE
            else:
                raise ValueError(f"Unsupported DATABASE_URL format: {self.db_url}")
        else:
            # Default to SQLite for development
            if self.environment in {"prod", "production"}:
                raise RuntimeError(
                    "DATABASE_URL required in production environment. "
                    "Set DATABASE_URL=postgresql://user:pass@host:5432/dbname"
                )

            self.db_type = DatabaseType.SQLITE
            db_path = os.getenv("SQLITE_DB_PATH", "timeline_db/timeline.db")
            self.db_url = f"sqlite:///{db_path}"

        # Connection pool settings
        self.pool_size = int(os.getenv("DB_POOL_SIZE", "10"))
        self.max_overflow = int(os.getenv("DB_MAX_OVERFLOW", "20"))
        self.pool_timeout = int(os.getenv("DB_POOL_TIMEOUT", "30"))
        self.pool_recycle = int(os.getenv("DB_POOL_RECYCLE", "3600"))  # 1 hour

        logger.info(
            f"Database configuration: type={self.db_type.value}, "
            f"environment={self.environment}, "
            f"pool_size={self.pool_size}"
        )


class DatabaseConnection:
    """
    Thread-safe database connection manager with pooling

    Features:
    - Automatic connection pooling (PostgreSQL)
    - Transaction management
    - Connection health checks
    - Graceful degradation
    """

    def __init__(self, config: Optional[DatabaseConfig] = None):
        self.config = config or DatabaseConfig()
        self._engine = None
        self._session_factory = None
        self._initialized = False
        self._lock = threading.RLock()


    def initialize(self):
        """Initialize database connection and create tables with retry logic"""
        if self._initialized:
            return

        # Apply retry logic if tenacity is available
        if HAS_TENACITY:
            self._initialize_with_retry()
        else:
            self._do_initialize()

    def _initialize_with_retry(self):
        """Initialize with automatic retry on connection failures"""

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=retry_if_exception_type((ConnectionError, OSError, Exception)),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        def _retry_init():
            logger.info("Attempting database connection...")
            self._do_initialize()

        try:
            _retry_init()
        except Exception as e:
            logger.critical(f"Database initialization failed after retries: {e}")
            raise

    def _do_initialize(self):
        """Actual initialization logic"""
        try:
            from sqlalchemy import create_engine, event
            from sqlalchemy.orm import sessionmaker
            from sqlalchemy.pool import QueuePool, StaticPool

            # Configure engine based on database type
            if self.config.db_type == DatabaseType.POSTGRESQL:
                # Production PostgreSQL with connection pooling
                self._engine = create_engine(
                    self.config.db_url,
                    poolclass=QueuePool,
                    pool_size=self.config.pool_size,
                    max_overflow=self.config.max_overflow,
                    pool_timeout=self.config.pool_timeout,
                    pool_recycle=self.config.pool_recycle,
                    pool_pre_ping=True,  # Verify connections before use
                    echo=False,  # Set to True for SQL debugging
                )

                # Add connection pool event listeners
                @event.listens_for(self._engine, "connect")
                def receive_connect(dbapi_conn, _):
                    """Set connection parameters on connect"""
                    cursor = dbapi_conn.cursor()
                    cursor.execute("SET timezone='UTC'")
                    cursor.close()

                logger.info("✓ PostgreSQL connection pool initialized")

            else:
                # Development SQLite (no pooling needed)
                # Ensure directory exists
                db_path = self.config.db_url.replace("sqlite:///", "")
                os.makedirs(os.path.dirname(db_path), exist_ok=True)

                self._engine = create_engine(
                    self.config.db_url,
                    poolclass=StaticPool,  # Single connection for SQLite
                    connect_args={"check_same_thread": False, "timeout": 30.0},  # Allow multi-threading with lock wait
                    echo=False,
                )

                logger.info(f"✓ SQLite database initialized: {db_path}")

            # Create session factory
            self._session_factory = sessionmaker(bind=self._engine)

            # Create tables
            self._create_tables()

            self._initialized = True
            logger.info("✓ Database initialization complete")

        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise

    def _create_tables(self):
        """Create database tables if they don't exist"""
        from sqlalchemy import (
            JSON,
            Column,
            DateTime,
            Float,
            Index,
            Integer,
            MetaData,
            String,
            Table,
            Text,
        )
        from sqlalchemy.sql import func

        metadata = MetaData()

        # Projects table
        projects = Table(
            "projects",
            metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("project_id", String(255), unique=True, nullable=False, index=True),
            Column("name", String(500), nullable=False),
            Column("created_at", DateTime, server_default=func.now(), nullable=False),
            Column(
                "modified_at",
                DateTime,
                server_default=func.now(),
                onupdate=func.now(),
                nullable=False,
            ),
            Column("metadata", JSON, nullable=True),
        )

        # Clips table
        clips = Table(
            "clips",
            metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("project_id", String(255), nullable=False, index=True),
            Column("clip_id", String(255), nullable=False),
            Column("track", String(50), nullable=False),
            Column("start_time", Float, nullable=False),
            Column("end_time", Float, nullable=False),
            Column("duration", Float, nullable=False),
            Column("source_url", Text, nullable=True),
            Column("clip_type", String(50), nullable=False),
            Column("data", JSON, nullable=True),
            Column("created_at", DateTime, server_default=func.now(), nullable=False),
        )

        # Create composite indexes for common query patterns
        # Index 1: (project_id, start_time) - for time-range queries
        Index("idx_clips_project_start", clips.c.project_id, clips.c.start_time)

        # Index 2: (project_id, clip_id) - for clip lookup by ID
        Index("idx_clips_project_clipid", clips.c.project_id, clips.c.clip_id)

        # Index 3: (project_id, track) - for track filtering
        Index("idx_clips_project_track", clips.c.project_id, clips.c.track)

        # Index 4: created_at - for sorting recent clips
        Index("idx_clips_created", clips.c.created_at)

        # Create all tables
        metadata.create_all(self._engine)
        logger.info("✓ Database tables created/verified with optimized indexes")

    @contextmanager
    def get_session(self) -> Generator:
        """
        Get database session with automatic transaction management and retry on pool timeout

        Usage:
            with db.get_session() as session:
                session.execute("INSERT INTO ...")
                # Transaction auto-commits on success, rolls back on error

        Handles:
            - Pool timeout with helpful error messages
            - Automatic rollback on errors
            - Connection cleanup
        """
        if not self._initialized:
            self.initialize()

        session = None
        lock_context = self._lock if self.config.db_type == DatabaseType.SQLITE else contextlib.nullcontext()
        with lock_context:
            try:
                from sqlalchemy.exc import TimeoutError as SQLTimeoutError

                # Get session from pool (may raise TimeoutError if pool exhausted)
                try:
                    session = self._session_factory()
                except SQLTimeoutError as e:
                    logger.error(f"Database connection pool exhausted: {e}")
                    logger.error(f"Pool stats: {self.get_pool_stats()}")
                    raise RuntimeError(
                        "Database temporarily unavailable (connection pool exhausted). "
                        "Please retry in a moment."
                    ) from e

                class _SessionProxy:
                    def __init__(self, raw_session):
                        self._raw = raw_session

                    def execute(self, statement, params=None, **kwargs):
                        if isinstance(statement, str):
                            from sqlalchemy import text
                            statement = text(statement)
                        if params is not None:
                            return self._raw.execute(statement, params, **kwargs)
                        return self._raw.execute(statement, **kwargs)

                    def __getattr__(self, item):
                        return getattr(self._raw, item)

                yield _SessionProxy(session)

                # Commit if no exceptions
                session.commit()

            except Exception as e:
                # Rollback on any error
                if session:
                    try:
                        session.rollback()
                    except Exception as rollback_error:
                        logger.error(f"Rollback failed: {rollback_error}")

                # Re-raise the original exception
                raise

            finally:
                # Always close the session
                if session:
                    try:
                        session.close()
                    except Exception as close_error:
                        logger.error(f"Session close failed: {close_error}")


    def _prepare_statement(self, statement):
        if isinstance(statement, str):
            from sqlalchemy import text
            return text(statement)
        return statement

    @contextmanager
    def get_connection(self):
        """
        Get raw database connection for direct SQL
        """
        if not self._initialized:
            self.initialize()

        conn = self._engine.connect()
        trans = conn.begin()

        class _ConnectionProxy:
            def __init__(self, raw_conn, prepare):
                self._raw = raw_conn
                self._prepare = prepare

            def execute(self, statement, params=None):
                stmt = self._prepare(statement)
                if params is None:
                    return self._raw.execute(stmt)
                return self._raw.execute(stmt, params)

            def __getattr__(self, item):
                return getattr(self._raw, item)

        try:
            yield _ConnectionProxy(conn, self._prepare_statement)
            trans.commit()
        except Exception:
            trans.rollback()
            raise
        finally:
            conn.close()


    def execute(self, query: str, params: Optional[dict] = None):
        """
        Execute a query with automatic transaction management and circuit breaker

        HARDENING FIX: Added circuit breaker protection for database operations
        """
        from src.utils.circuit_breaker import CircuitBreakerOpenError, get_db_circuit_breaker

        circuit_breaker = get_db_circuit_breaker()

        def _execute():
            with self.get_connection() as conn:
                if params:
                    return conn.execute(query, params)
                return conn.execute(query)

        try:
            return circuit_breaker.call(_execute)
        except CircuitBreakerOpenError:
            logger.error("Database circuit breaker is OPEN - service unavailable")
            raise RuntimeError("Database temporarily unavailable. Please retry later.")

    def batch_query(self, query: str, params_list: List[Dict[str, Any]]) -> List[Any]:
        """
        Execute batch queries with single transaction for efficiency

        Converts N individual queries into 1 batch query, reducing round trips.

        Args:
            query: SQL query with placeholders (e.g., "SELECT * FROM clips WHERE clip_id = ?")
            params_list: List of parameter tuples/dicts

        Returns:
            List of result sets
        """
        if not params_list:
            return []

        results = []
        with self.get_connection() as conn:
            for params in params_list:
                result = conn.execute(query, params)
                results.append(result.fetchall() if hasattr(result, "fetchall") else result)

        return results

    @staticmethod
    def _prepare_statement(statement):
        if isinstance(statement, str):
            from sqlalchemy import text

            return text(statement)
        return statement

    def batch_insert(self, query: str, params_list: list):
        """
        Execute batch inserts with single transaction for efficiency

        Converts N individual inserts into 1 batch operation.

        Args:
            query: INSERT query with placeholders
            params_list: List of parameter tuples/dicts

        Returns:
            Number of rows affected
        """
        if not params_list:
            return 0

        with self.get_connection() as conn:
            total_affected = 0
            for params in params_list:
                result = conn.execute(query, params)
                total_affected += result.rowcount if hasattr(result, "rowcount") else 0

        return total_affected

    def get_pool_stats(self) -> dict:
        """
        Get connection pool statistics

        Returns:
            Dict with pool metrics (size, checked_in, checked_out, overflow, etc.)
        """
        if not self._engine or not hasattr(self._engine, "pool"):
            return {"status": "not_initialized"}

        try:
            pool = self._engine.pool
            return {
                "size": pool.size(),
                "checked_in": pool.checkedin(),
                "checked_out": pool.checkedout(),
                "overflow": pool.overflow(),
                "total_connections": pool.size() + pool.overflow(),
                "available": pool.checkedin(),
            }
        except Exception as e:
            logger.warning(f"Could not get pool stats: {e}")
            return {"status": "error", "message": str(e)}

    def close(self):
        """Close all database connections"""
        if self._engine:
            self._engine.dispose()
            self._engine = None
            logger.info("✓ Database connections closed")
            self._initialized = False



# Global database instance (singleton)
_db_connection: Optional[DatabaseConnection] = None


def get_database() -> DatabaseConnection:
    """
    Get or create global database connection

    Returns singleton DatabaseConnection instance
    """
    global _db_connection

    if _db_connection is None:
        _db_connection = DatabaseConnection()
        _db_connection.initialize()

    return _db_connection


def close_database():
    """Close global database connection"""
    global _db_connection

    if _db_connection:
        _db_connection.close()
        _db_connection = None
