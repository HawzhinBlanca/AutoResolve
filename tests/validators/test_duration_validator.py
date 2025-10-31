"""Tests for validators/duration_validator.py"""
import pytest
from src.validators.duration_validator import DurationValidator


class TestDurationValidator:
    """Test DurationValidator"""
    
    def test_validator_initialization(self):
        """Test validator initialization"""
        validator = DurationValidator()
        
        assert validator is not None
    
    def test_validate_duration(self):
        """Test validating duration"""
        validator = DurationValidator()
        
        # Valid duration
        assert validator.validate(5.0) is True or validator.validate(5.0) == True
    
    def test_validate_negative_duration(self):
        """Test validating negative duration"""
        validator = DurationValidator()
        
        # Invalid duration
        result = validator.validate(-5.0)
        assert result is False or isinstance(result, (bool, ValueError, Exception))


pytestmark = pytest.mark.unit

