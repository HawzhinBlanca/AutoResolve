"""Tests for project/project_manager.py"""
import pytest
from src.project.project_manager import (
    ProjectTemplate,
    TemplateRepository,
    BinStructureCreator,
    ProjectSettingsApplicator
)


class TestProjectTemplate:
    """Test ProjectTemplate"""
    
    def test_template_creation(self):
        """Test creating template"""
        template = ProjectTemplate(
            name="test",
            description="Test template",
            timeline_settings={},
            bin_structure=[],
            color_presets=[],
            default_settings={}
        )
        
        assert template.name == "test"
        assert template.description == "Test template"


class TestTemplateRepository:
    """Test TemplateRepository"""
    
    def test_get_existing_template(self):
        """Test getting existing template"""
        template = TemplateRepository.get("youtube")
        
        assert template is not None
        assert template.name == "YouTube Video"
    
    def test_get_nonexistent_template(self):
        """Test getting nonexistent template"""
        template = TemplateRepository.get("nonexistent")
        assert template is None
    
    def test_exists(self):
        """Test checking template existence"""
        assert TemplateRepository.exists("youtube")
        assert not TemplateRepository.exists("nonexistent")


class TestBinStructureCreator:
    """Test BinStructureCreator"""
    
    def test_create_bin_structure(self):
        """Test creating bin structure"""
        from unittest.mock import Mock
        mock_media_pool = Mock()
        mock_root = Mock()
        
        BinStructureCreator.create(mock_media_pool, mock_root, ["Bin1", "Bin2"])
        
        assert mock_media_pool.AddSubFolder.call_count == 2


pytestmark = pytest.mark.unit

