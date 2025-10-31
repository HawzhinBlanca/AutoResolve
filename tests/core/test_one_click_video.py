"""Tests for core/one_click_video.py"""
import pytest
from unittest.mock import Mock, patch
from src.core.one_click_video import (
    OneClickConfig, ProcessingResult, ProcessingContext, OneClickVideo
)


class TestOneClickConfig:
    """Test OneClickConfig"""
    
    def test_config_creation(self):
        """Test creating config"""
        config = OneClickConfig(
            script_path=None,
            footage_dir=None,
            enable_auto_caption=True,
            enable_color_grading=True
        )
        
        assert config.enable_auto_caption is True
        assert config.enable_color_grading is True


class TestOneClickVideo:
    """Test OneClickVideo"""
    
    def test_initialization(self):
        """Test orchestrator initialization"""
        mock_resolve = Mock()
        
        with patch('src.core.one_click_video.AutoCaptionGenerator'), \
             patch('src.core.one_click_video.FairlightAutomation'), \
             patch('src.core.one_click_video.SmartReframe'), \
             patch('src.core.one_click_video.TextBasedEditor'), \
             patch('src.core.one_click_video.ColorGradingAssistant'), \
             patch('src.core.one_click_video.ShotClassifier'), \
             patch('src.core.one_click_video.EnhancedBrollSelector'), \
             patch('src.core.one_click_video.EnhancedAutoDucking'), \
             patch('src.core.one_click_video.ExportQueueManager'), \
             patch('src.core.one_click_video.QualityAnalyzer'), \
             patch('src.core.one_click_video.ProjectManager'), \
             patch('src.core.one_click_video.MulticamSmartSwitch'), \
             patch('src.core.one_click_video.MagicMaskAutomation'), \
             patch('src.core.one_click_video.VoiceProcessor'):
            
            orchestrator = OneClickVideo(mock_resolve)
            
            assert orchestrator is not None
            assert orchestrator.resolve is mock_resolve
    
    def test_process_complete_video(self):
        """Test processing complete video"""
        mock_resolve = Mock()
        
        with patch('src.core.one_click_video.AutoCaptionGenerator'), \
             patch('src.core.one_click_video.FairlightAutomation'), \
             patch('src.core.one_click_video.SmartReframe'), \
             patch('src.core.one_click_video.TextBasedEditor'), \
             patch('src.core.one_click_video.ColorGradingAssistant'), \
             patch('src.core.one_click_video.ShotClassifier'), \
             patch('src.core.one_click_video.EnhancedBrollSelector'), \
             patch('src.core.one_click_video.EnhancedAutoDucking'), \
             patch('src.core.one_click_video.ExportQueueManager'), \
             patch('src.core.one_click_video.QualityAnalyzer'), \
             patch('src.core.one_click_video.ProjectManager'), \
             patch('src.core.one_click_video.MulticamSmartSwitch'), \
             patch('src.core.one_click_video.MagicMaskAutomation'), \
             patch('src.core.one_click_video.VoiceProcessor'):
            
            orchestrator = OneClickVideo(mock_resolve)
            
            config = OneClickConfig()
            
            # Mock all stages to succeed
            orchestrator._stage1_input_processing = Mock(return_value=True)
            orchestrator._stage2_intelligent_assembly = Mock()
            orchestrator._stage3_enhancement = Mock()
            orchestrator._stage4_polish = Mock()
            orchestrator._stage5_quality_control = Mock()
            orchestrator._stage6_delivery = Mock()
            orchestrator._stage7_completion = Mock()
            orchestrator._build_success_result = Mock(return_value=ProcessingResult(
                success=True, project_name="test", timelines_created=[],
                exports={}, quality_score=90.0, processing_time=1.0,
                stages_completed=[], warnings=[], errors=[]
            ))
            
            result = orchestrator.process_complete_video(config)
            
            assert isinstance(result, ProcessingResult)
            assert result.success is True


pytestmark = pytest.mark.unit

