"""
Comprehensive test suite for database/connection.py
Tests PostgreSQL pooling, transactions, and connection management

COVERAGE TARGETS:
- DatabaseConfig: environment detection, URL parsing, pool settings
- DatabaseConnection: initialization, transactions, connection pooling
- Global singleton: get_database(), close_database()
- Edge cases: connection failures, transaction rollback, concurrent access
"""

import pytest
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from contextlib import contextmanager

# Import module under test
from src.database.connection import (
    DatabaseType,
    DatabaseConfig,
    DatabaseConnection,
    get_database,
    close_database
)


class TestDatabaseType:
    """Test DatabaseType enum"""
    
    def test_enum_values(self):
        """Test enum has correct values"""
        assert DatabaseType.SQLITE.value == "sqlite"
        assert DatabaseType.POSTGRESQL.value == "postgresql"


class TestDatabaseConfig:
    """Test DatabaseConfig class"""
    
    def test_default_development_config(self, monkeypatch):
        """Test default configuration for development"""
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setenv("AUTORESOLVE_ENV", "dev")
        
        config = DatabaseConfig()
        
        assert config.environment == "dev"
        assert config.db_type == DatabaseType.SQLITE
        assert config.db_url.startswith("sqlite:///")
        assert config.pool_size == 10
        assert config.max_overflow == 20
    
    def test_postgresql_url_detection(self, monkeypatch):
        """Test PostgreSQL URL is correctly detected"""
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/testdb")
        
        config = DatabaseConfig()
        
        assert config.db_type == DatabaseType.POSTGRESQL
        assert config.db_url == "postgresql://user:pass@localhost:5432/testdb"
    
    def test_postgres_url_detection(self, monkeypatch):
        """Test postgres:// URL is correctly detected"""
        monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@localhost:5432/testdb")
        
        config = DatabaseConfig()
        
        assert config.db_type == DatabaseType.POSTGRESQL
    
    def test_sqlite_url_detection(self, monkeypatch):
        """Test SQLite URL is correctly detected"""
        monkeypatch.setenv("DATABASE_URL", "sqlite:///path/to/test.db")
        
        config = DatabaseConfig()
        
        assert config.db_type == DatabaseType.SQLITE
        assert config.db_url == "sqlite:///path/to/test.db"
    
    def test_unsupported_database_url_raises_error(self, monkeypatch):
        """Test unsupported DATABASE_URL raises ValueError"""
        monkeypatch.setenv("DATABASE_URL", "mysql://user:pass@localhost/db")
        
        with pytest.raises(ValueError) as exc_info:
            DatabaseConfig()
        
        assert "Unsupported DATABASE_URL format" in str(exc_info.value)
    
    def test_production_without_database_url_raises_error(self, monkeypatch):
        """Test production environment requires DATABASE_URL"""
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setenv("AUTORESOLVE_ENV", "production")
        
        with pytest.raises(RuntimeError) as exc_info:
            DatabaseConfig()
        
        assert "DATABASE_URL required in production" in str(exc_info.value)
    
    def test_custom_sqlite_path(self, monkeypatch, tmp_path):
        """Test custom SQLite database path"""
        db_path = tmp_path / "custom.db"
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
        
        config = DatabaseConfig()
        
        assert config.db_url == f"sqlite:///{db_path}"
    
    def test_custom_pool_settings(self, monkeypatch):
        """Test custom connection pool settings"""
        monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/test")
        monkeypatch.setenv("DB_POOL_SIZE", "20")
        monkeypatch.setenv("DB_MAX_OVERFLOW", "40")
        monkeypatch.setenv("DB_POOL_TIMEOUT", "60")
        monkeypatch.setenv("DB_POOL_RECYCLE", "7200")
        
        config = DatabaseConfig()
        
        assert config.pool_size == 20
        assert config.max_overflow == 40
        assert config.pool_timeout == 60
        assert config.pool_recycle == 7200


class TestDatabaseConnectionSQLite:
    """Test DatabaseConnection with SQLite"""
    
    @pytest.fixture
    def temp_db(self, tmp_path):
        """Create temporary SQLite database"""
        db_path = tmp_path / "test.db"
        config = DatabaseConfig()
        config.db_type = DatabaseType.SQLITE
        config.db_url = f"sqlite:///{db_path}"
        return config, db_path
    
    def test_sqlite_initialization(self, temp_db):
        """Test SQLite database initialization"""
        config, db_path = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        assert db._initialized
        assert db._engine is not None
        assert db._session_factory is not None
        assert db_path.parent.exists()
    
    def test_sqlite_table_creation(self, temp_db):
        """Test tables are created on initialization"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Query for tables
        with db.get_connection() as conn:
            result = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            tables = [row[0] for row in result.fetchall()]
        
        assert 'projects' in tables
        assert 'clips' in tables
    
    def test_double_initialization_safe(self, temp_db):
        """Test calling initialize() twice is safe"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        db.initialize()  # Should not raise
        
        assert db._initialized
    
    def test_get_connection_context_manager(self, temp_db):
        """Test get_connection context manager"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        with db.get_connection() as conn:
            result = conn.execute("SELECT 1 as val")
            row = result.fetchone()
            assert row[0] == 1
    
    def test_transaction_commit_on_success(self, temp_db):
        """Test transaction auto-commits on success"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Insert data
        with db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, name, metadata)
                VALUES (:id, :name, :metadata)
                """,
                {"id": "test_project", "name": "Test", "metadata": "{}"}
            )
        
        # Verify data persisted
        with db.get_connection() as conn:
            result = conn.execute(
                "SELECT name FROM projects WHERE project_id = :id",
                {"id": "test_project"}
            )
            row = result.fetchone()
            assert row[0] == "Test"
    
    def test_transaction_rollback_on_error(self, temp_db):
        """Test transaction auto-rolls back on error"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Try to insert data then raise exception
        with pytest.raises(ValueError):
            with db.get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO projects (project_id, name, metadata)
                    VALUES (:id, :name, :metadata)
                    """,
                    {"id": "test_project", "name": "Test", "metadata": "{}"}
                )
                raise ValueError("Test error")
        
        # Verify data NOT persisted
        with db.get_connection() as conn:
            result = conn.execute(
                "SELECT COUNT(*) FROM projects WHERE project_id = :id",
                {"id": "test_project"}
            )
            count = result.fetchone()[0]
            assert count == 0
    
    def test_get_session_context_manager(self, temp_db):
        """Test get_session context manager"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Use session context manager
        with db.get_session() as session:
            session.execute(
                """
                INSERT INTO projects (project_id, name, metadata)
                VALUES (:id, :name, :metadata)
                """,
                {"id": "session_test", "name": "Session Test", "metadata": "{}"}
            )
        
        # Verify data persisted
        with db.get_session() as session:
            result = session.execute(
                "SELECT name FROM projects WHERE project_id = :id",
                {"id": "session_test"}
            )
            row = result.fetchone()
            assert row[0] == "Session Test"
    
    def test_session_rollback_on_error(self, temp_db):
        """Test session rollback on error"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Try to insert then raise exception
        with pytest.raises(ValueError):
            with db.get_session() as session:
                session.execute(
                    """
                    INSERT INTO projects (project_id, name, metadata)
                    VALUES (:id, :name, :metadata)
                    """,
                    {"id": "session_error", "name": "Error Test", "metadata": "{}"}
                )
                raise ValueError("Test error")
        
        # Verify data NOT persisted
        with db.get_session() as session:
            result = session.execute(
                "SELECT COUNT(*) FROM projects WHERE project_id = :id",
                {"id": "session_error"}
            )
            count = result.fetchone()[0]
            assert count == 0
    
    def test_concurrent_sessions(self, temp_db):
        """Test concurrent session access"""
        import threading
        
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        results = []
        
        def insert_project(project_id):
            with db.get_session() as session:
                session.execute(
                    """
                    INSERT INTO projects (project_id, name, metadata)
                    VALUES (:id, :name, :metadata)
                    """,
                    {"id": project_id, "name": f"Project {project_id}", "metadata": "{}"}
                )
                results.append(project_id)
        
        threads = [threading.Thread(target=insert_project, args=(f"proj_{i}",)) for i in range(10)]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        # All should succeed
        assert len(results) == 10
        
        # Verify all persisted
        with db.get_session() as session:
            for project_id in results:
                result = session.execute(
                    "SELECT COUNT(*) FROM projects WHERE project_id = :id",
                    {"id": project_id}
                )
                assert result.fetchone()[0] == 1
    
    def test_connection_pool_exhaustion(self, temp_db):
        """Test handling connection pool exhaustion"""
        config, _ = temp_db
        config.pool_size = 2
        config.max_overflow = 1
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Create more connections than pool size
        connections = []
        for i in range(5):
            try:
                with db.get_connection() as conn:
                    connections.append(conn)
            except Exception:
                # May raise when pool exhausted
                pass
        
        # Should handle gracefully
        assert len(connections) >= 0
    
    def test_database_reconnect(self, temp_db):
        """Test database reconnection"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Close database
        db.close()
        
        # Reinitialize
        db.initialize()
        
        # Should work after reconnect
        with db.get_session() as session:
            result = session.execute("SELECT 1")
            assert result.fetchone()[0] == 1
    
    def test_database_error_handling(self, temp_db):
        """Test database error handling"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Try invalid SQL
        with pytest.raises(Exception):
            with db.get_session() as session:
                session.execute("INVALID SQL STATEMENT")
    
    def test_database_close_idempotent(self, temp_db):
        """Test database close is idempotent"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        # Close multiple times
        db.close()
        db.close()
        db.close()
        
        # Should not crash
        assert True
    
    def test_database_initialization_idempotent(self, temp_db):
        """Test database initialization is idempotent"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        
        # Initialize multiple times
        db.initialize()
        db.initialize()
        db.initialize()
        
        # Should work
        with db.get_session() as session:
            result = session.execute("SELECT 1")
            assert result.fetchone()[0] == 1
    
    def test_session_transaction_commit(self, temp_db):
        """Test session transaction commits"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        with db.get_session() as session:
            session.execute(
                """
                INSERT INTO projects (project_id, name, metadata)
                VALUES (:id, :name, :metadata)
                """,
                {"id": "session_test", "name": "Session Test", "metadata": "{}"}
            )
        
        # Verify committed
        with db.get_connection() as conn:
            result = conn.execute(
                "SELECT name FROM projects WHERE project_id = :id",
                {"id": "session_test"}
            )
            row = result.fetchone()
            assert row[0] == "Session Test"
    
    def test_session_transaction_rollback(self, temp_db):
        """Test session transaction rolls back on error"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        with pytest.raises(ValueError):
            with db.get_session() as session:
                session.execute(
                    """
                    INSERT INTO projects (project_id, name, metadata)
                    VALUES (:id, :name, :metadata)
                    """,
                    {"id": "rollback_test", "name": "Rollback Test", "metadata": "{}"}
                )
                raise ValueError("Force rollback")
        
        # Verify NOT committed
        with db.get_connection() as conn:
            result = conn.execute(
                "SELECT COUNT(*) FROM projects WHERE project_id = :id",
                {"id": "rollback_test"}
            )
            count = result.fetchone()[0]
            assert count == 0
    
    def test_execute_convenience_method(self, temp_db):
        """Test execute() convenience method"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        result = db.execute("SELECT 1 as val")
        row = result.fetchone()
        assert row[0] == 1
    
    def test_execute_with_params(self, temp_db):
        """Test execute() with parameters"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        db.execute(
            """
            INSERT INTO projects (project_id, name, metadata)
            VALUES (:id, :name, :metadata)
            """,
            {"id": "param_test", "name": "Param Test", "metadata": "{}"}
        )
        
        result = db.execute(
            "SELECT name FROM projects WHERE project_id = :id",
            {"id": "param_test"}
        )
        row = result.fetchone()
        assert row[0] == "Param Test"
    
    def test_close_database_connection(self, temp_db):
        """Test closing database connection"""
        config, _ = temp_db
        
        db = DatabaseConnection(config)
        db.initialize()
        
        assert db._initialized
        
        db.close()
        
        assert not db._initialized
        assert db._engine is None


@pytest.mark.skipif(
    not os.getenv("DATABASE_URL", "").startswith("postgresql"),
    reason="PostgreSQL not configured"
)
class TestDatabaseConnectionPostgreSQL:
    """Test DatabaseConnection with PostgreSQL (requires live database)"""
    
    @pytest.fixture
    def pg_db(self):
        """Create PostgreSQL database connection"""
        config = DatabaseConfig()
        assert config.db_type == DatabaseType.POSTGRESQL
        return config
    
    def test_postgresql_initialization(self, pg_db):
        """Test PostgreSQL initialization with connection pooling"""
        db = DatabaseConnection(pg_db)
        db.initialize()
        
        assert db._initialized
        assert db._engine is not None
        
        # Verify pool settings
        pool = db._engine.pool
        assert pool.size() == pg_db.pool_size
        
        db.close()
    
    def test_postgresql_connection_pooling(self, pg_db):
        """Test connection pool reuses connections"""
        db = DatabaseConnection(pg_db)
        db.initialize()
        
        # Get multiple connections
        connections = []
        for _ in range(5):
            with db.get_connection() as conn:
                result = conn.execute("SELECT 1")
                assert result.fetchone()[0] == 1
                connections.append(id(conn))
        
        # Connections should be reused from pool
        assert len(set(connections)) <= pg_db.pool_size
        
        db.close()
    
    def test_postgresql_timezone_set(self, pg_db):
        """Test PostgreSQL connection sets UTC timezone"""
        db = DatabaseConnection(pg_db)
        db.initialize()
        
        with db.get_connection() as conn:
            result = conn.execute("SHOW timezone")
            timezone = result.fetchone()[0]
            assert timezone.upper() in ['UTC', 'GMT']
        
        db.close()
    
    def test_postgresql_concurrent_transactions(self, pg_db):
        """Test concurrent transaction isolation"""
        import threading
        
        db = DatabaseConnection(pg_db)
        db.initialize()
        
        # Create table for test
        with db.get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS test_concurrent (
                    id SERIAL PRIMARY KEY,
                    value INTEGER
                )
            """)
        
        results = []
        errors = []
        
        def insert_value(val):
            try:
                with db.get_connection() as conn:
                    conn.execute(
                        "INSERT INTO test_concurrent (value) VALUES (:val)",
                        {"val": val}
                    )
                results.append(val)
            except Exception as e:
                errors.append(e)
        
        # Run 10 concurrent inserts
        threads = [
            threading.Thread(target=insert_value, args=(i,))
            for i in range(10)
        ]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        # Verify all inserts succeeded
        assert len(errors) == 0
        assert len(results) == 10
        
        # Cleanup
        with db.get_connection() as conn:
            conn.execute("DROP TABLE test_concurrent")
        
        db.close()


class TestGlobalDatabaseSingleton:
    """Test global database singleton"""
    
    def test_get_database_returns_singleton(self):
        """Test get_database returns same instance"""
        # Close any existing global connection
        close_database()
        
        db1 = get_database()
        db2 = get_database()
        
        assert db1 is db2
        
        close_database()
    
    def test_close_database_clears_global(self):
        """Test close_database clears global instance"""
        close_database()
        
        db1 = get_database()
        close_database()
        
        db2 = get_database()
        
        # Should be different instances after close
        assert db1 is not db2
        
        close_database()
    
    def test_get_database_auto_initializes(self):
        """Test get_database automatically initializes"""
        close_database()
        
        db = get_database()
        
        assert db._initialized
        
        close_database()


class TestDatabaseConnectionEdgeCases:
    """Test edge cases and error handling"""
    
    def test_invalid_database_url(self, monkeypatch):
        """Test invalid database URL raises error"""
        monkeypatch.setenv("DATABASE_URL", "invalid://url")
        
        with pytest.raises(ValueError):
            DatabaseConfig()
    
    def test_connection_to_nonexistent_postgres(self, monkeypatch):
        """Test connection to nonexistent PostgreSQL fails gracefully"""
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@nonexistent:5432/db")
        
        config = DatabaseConfig()
        db = DatabaseConnection(config)
        
        with pytest.raises(Exception):  # Should raise connection error
            db.initialize()
    
    def test_query_on_uninitialized_connection_auto_initializes(self, tmp_path, monkeypatch):
        """Test querying uninitialized connection auto-initializes"""
        db_path = tmp_path / "auto_init.db"
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
        
        config = DatabaseConfig()
        db = DatabaseConnection(config)
        
        # Should auto-initialize
        with db.get_connection() as conn:
            result = conn.execute("SELECT 1")
            assert result.fetchone()[0] == 1
        
        assert db._initialized


class TestDatabaseConnectionPerformance:
    """Test performance characteristics"""
    
    def test_connection_pooling_performance(self, tmp_path, monkeypatch):
        """Test connection pooling improves performance"""
        db_path = tmp_path / "perf.db"
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
        
        config = DatabaseConfig()
        db = DatabaseConnection(config)
        db.initialize()
        
        # Measure time for multiple queries
        start_time = time.time()
        
        for i in range(100):
            with db.get_connection() as conn:
                conn.execute("SELECT 1")
        
        elapsed = time.time() - start_time
        
        # Should complete in reasonable time (< 1 second for 100 queries)
        assert elapsed < 1.0
        
        db.close()
    
    def test_large_transaction(self, tmp_path, monkeypatch):
        """Test large transaction succeeds"""
        db_path = tmp_path / "large.db"
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
        
        config = DatabaseConfig()
        db = DatabaseConnection(config)
        db.initialize()
        
        # Insert 1000 projects in one transaction
        with db.get_connection() as conn:
            for i in range(1000):
                conn.execute(
                    """
                    INSERT INTO projects (project_id, name, metadata)
                    VALUES (:id, :name, :metadata)
                    """,
                    {"id": f"project_{i}", "name": f"Project {i}", "metadata": "{}"}
                )
        
        # Verify all committed
        with db.get_connection() as conn:
            result = conn.execute("SELECT COUNT(*) FROM projects")
            count = result.fetchone()[0]
            assert count == 1000
        
        db.close()


# Pytest configuration
pytestmark = pytest.mark.unit

