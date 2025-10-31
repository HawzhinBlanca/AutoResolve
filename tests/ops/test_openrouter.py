"""Tests for ops/openrouter.py"""
import pytest
from unittest.mock import Mock, patch
from src.ops.openrouter import OpenRouterClient, get_client


class TestOpenRouterClient:
    """Test OpenRouterClient"""
    
    def test_client_initialization(self):
        """Test client initialization"""
        client = OpenRouterClient(
            api_key="test_key",
            base_url="https://openrouter.ai/api/v1"
        )
        
        assert client.api_key == "test_key"
        assert client.base_url == "https://openrouter.ai/api/v1"
    
    def test_complete(self):
        """Test completion"""
        client = OpenRouterClient(api_key="test_key")
        
        with patch('requests.post') as mock_post:
            mock_response = Mock()
            mock_response.json.return_value = {
                "choices": [{"message": {"content": "Hello"}}]
            }
            mock_post.return_value = mock_response
            
            result = client.complete("Hello", model="gpt-3.5-turbo")
            
            assert isinstance(result, str) or isinstance(result, dict)


class TestGetClient:
    """Test get_client function"""
    
    def test_get_client(self):
        """Test getting client"""
        with patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test_key'}):
            client = get_client({})
            
            assert isinstance(client, OpenRouterClient)


pytestmark = pytest.mark.unit

