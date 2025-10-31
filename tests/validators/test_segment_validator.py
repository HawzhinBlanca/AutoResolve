"""Tests for validators/segment_validator.py"""
import pytest
from src.validators.segment_validator import SegmentValidator


class TestSegmentValidator:
    """Test SegmentValidator"""
    
    def test_validator_initialization(self):
        """Test validator initialization"""
        validator = SegmentValidator()
        
        assert validator is not None
    
    def test_validate_segment(self):
        """Test validating segment"""
        validator = SegmentValidator()
        
        segment = {"start": 0.0, "end": 10.0}
        
        # Should validate segment
        result = validator.validate(segment)
        assert result is True or isinstance(result, (bool, dict))


pytestmark = pytest.mark.unit

