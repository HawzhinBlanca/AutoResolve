"""Tests for config/schema_validator.py"""
import pytest
import tempfile
from pathlib import Path
from src.config.schema_validator import ConfigValidator


class TestConfigValidator:
    """Test ConfigValidator"""
    
    @pytest.fixture
    def config_file(self, tmp_path):
        """Create test config file"""
        config = tmp_path / "test.ini"
        config.write_text("""
[embeddings]
default_model = clip
backend = mps
fps = 1.0
""")
        return str(config)
    
    def test_validate_config(self, config_file):
        """Test validating config"""
        result = ConfigValidator.validate_config(config_file)
        
        assert "embeddings" in result
        assert result["embeddings"]["default_model"] == "clip"
    
    def test_validate_config_with_defaults(self, tmp_path):
        """Test config with defaults applied"""
        config = tmp_path / "test.ini"
        config.write_text("""
[embeddings]
default_model = clip
backend = mps
""")
        
        result = ConfigValidator.validate_config(str(config))
        
        assert "embeddings" in result
        # Should have defaults
        assert result["embeddings"]["fps"] == 1.0
    
    def test_validate_config_invalid_value(self, tmp_path):
        """Test invalid config value"""
        config = tmp_path / "test.ini"
        config.write_text("""
[embeddings]
fps = 100.0
""")
        
        with pytest.raises(ValueError):
            ConfigValidator.validate_config(str(config))
    
    def test_convert_type(self):
        """Test type conversion"""
        assert ConfigValidator._convert_type("1", int) == 1
        assert ConfigValidator._convert_type("1.5", float) == 1.5
        assert ConfigValidator._convert_type("true", bool) is True
    
    def test_validate_value_choices(self):
        """Test validating choices"""
        constraints = {"type": str, "choices": ["clip", "vjepa"]}
        
        # Valid choice
        ConfigValidator._validate_value("model", "clip", constraints)
        
        # Invalid choice
        with pytest.raises(ValueError):
            ConfigValidator._validate_value("model", "invalid", constraints)
    
    def test_generate_default_config(self):
        """Test generating default config"""
        config = ConfigValidator.generate_default_config("embeddings")
        
        assert "[embeddings]" in config
        assert "fps" in config  # Has default


pytestmark = pytest.mark.unit

