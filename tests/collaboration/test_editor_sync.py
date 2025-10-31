"""Tests for collaboration/editor_sync.py"""
import pytest
from unittest.mock import Mock, patch
from src.collaboration.editor_sync import (
    EditOperationType, ConflictResolution, UserRole, User,
    EditOperation, TimelineVersion, CollaborativeSession
)


class TestEditOperationType:
    """Test EditOperationType enum"""
    
    def test_operation_type_values(self):
        """Test operation type values"""
        assert EditOperationType.INSERT.value == "insert"
        assert EditOperationType.DELETE.value == "delete"
        assert EditOperationType.UPDATE.value == "update"


class TestUser:
    """Test User class"""
    
    def test_user_creation(self):
        """Test creating user"""
        user = User(
            user_id="user_123",
            username="test_user",
            role=UserRole.EDITOR
        )
        
        assert user.user_id == "user_123"
        assert user.role == UserRole.EDITOR


class TestEditOperation:
    """Test EditOperation"""
    
    def test_operation_creation(self):
        """Test creating edit operation"""
        operation = EditOperation(
            operation_id="op_1",
            operation_type=EditOperationType.INSERT,
            user_id="user_123",
            timestamp=1234567890.0
        )
        
        assert operation.operation_type == EditOperationType.INSERT
        assert operation.user_id == "user_123"


class TestCollaborativeSession:
    """Test CollaborativeSession"""
    
    def test_session_creation(self):
        """Test creating session"""
        session = CollaborativeSession(
            session_id="session_1",
            project_id="project_1",
            owner_id="user_123"
        )
        
        assert session.session_id == "session_1"
        assert session.project_id == "project_1"


pytestmark = pytest.mark.unit

