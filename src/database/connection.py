"""
Database Connection Manager - AutoResolve V5.0
Production-grade database abstraction with PostgreSQL support

Supports:
- SQLite (development/testing)
- PostgreSQL (production)
- Connection pooling
- Automatic migrations
- Transaction management
"""

import os
import logging
from contextlib import contextmanager
from typing import Optional, Generator
from enum import Enum

logger = logging.getLogger(__name__)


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
    
    def initialize(self):
        """Initialize database connection and create tables"""
        if self._initialized:
            return
        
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
                def receive_connect(dbapi_conn, connection_record):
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
                    connect_args={"check_same_thread": False},  # Allow multi-threading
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
        from sqlalchemy import MetaData, Table, Column, Integer, String, Float, JSON, DateTime, Text
        from sqlalchemy.sql import func
        
        metadata = MetaData()
        
        # Projects table
        projects = Table(
            'projects',
            metadata,
            Column('id', Integer, primary_key=True, autoincrement=True),
            Column('project_id', String(255), unique=True, nullable=False, index=True),
            Column('name', String(500), nullable=False),
            Column('created_at', DateTime, server_default=func.now(), nullable=False),
            Column('modified_at', DateTime, server_default=func.now(), onupdate=func.now(), nullable=False),
            Column('metadata', JSON, nullable=True),
        )
        
        # Clips table
        clips = Table(
            'clips',
            metadata,
            Column('id', Integer, primary_key=True, autoincrement=True),
            Column('project_id', String(255), nullable=False, index=True),
            Column('clip_id', String(255), nullable=False),
            Column('track', String(50), nullable=False),
            Column('start_time', Float, nullable=False),
            Column('end_time', Float, nullable=False),
            Column('duration', Float, nullable=False),
            Column('source_url', Text, nullable=True),
            Column('clip_type', String(50), nullable=False),
            Column('data', JSON, nullable=True),
            Column('created_at', DateTime, server_default=func.now(), nullable=False),
        )
        
        # Create all tables
        metadata.create_all(self._engine)
        logger.info("✓ Database tables created/verified")
    
    @contextmanager
    def get_session(self) -> Generator:
        """
        Get database session with automatic transaction management
        
        Usage:
            with db.get_session() as session:
                session.execute("INSERT INTO ...")
                # Transaction auto-commits on success, rolls back on error
        """
        if not self._initialized:
            self.initialize()
        
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    
    @contextmanager
    def get_connection(self):
        """
        Get raw database connection for direct SQL
        
        Usage:
            with db.get_connection() as conn:
                conn.execute("INSERT INTO ...")
        """
        if not self._initialized:
            self.initialize()
        
        conn = self._engine.connect()
        trans = conn.begin()
        try:
            yield conn
            trans.commit()
        except Exception:
            trans.rollback()
            raise
        finally:
            conn.close()
    
    def execute(self, query: str, params: Optional[dict] = None):
        """Execute a query with automatic transaction management"""
        with self.get_connection() as conn:
            if params:
                return conn.execute(query, params)
            return conn.execute(query)
    
    def close(self):
        """Close all database connections"""
        if self._engine:
            self._engine.dispose()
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

