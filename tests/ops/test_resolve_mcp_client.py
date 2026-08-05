"""Tests for ResolveMCPClient."""
import json
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from src.ops.resolve_mcp_client import (
    ResolveMCPClient,
    ResolveMCPError,
    get_resolve_mcp_client,
    shutdown_resolve_mcp,
)


class TestResolveMCPClient:
    """Test the MCP client wrapper."""

    def test_init_defaults(self):
        client = ResolveMCPClient()
        assert client._timeout == 30.0
        assert not client._running
        assert client._process is None

    def test_init_custom(self):
        client = ResolveMCPClient(
            mcp_dir="/tmp/test",
            python_path="/usr/bin/python3",
            server_script="/tmp/test/src/server.py",
            timeout=10.0,
        )
        assert client._timeout == 10.0
        assert client._mcp_dir == "/tmp/test"

    def test_start_missing_server(self):
        client = ResolveMCPClient(server_script="/nonexistent/server.py")
        with pytest.raises(FileNotFoundError, match="davinci-resolve-mcp not found"):
            client.start()

    def test_is_running_false_when_not_started(self):
        client = ResolveMCPClient()
        assert not client.is_running

    @patch("src.ops.resolve_mcp_client.subprocess.Popen")
    @patch("pathlib.Path.exists", return_value=True)
    def test_start_spawns_process(self, mock_exists, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 12345
        # Simulate initialize response
        init_response = json.dumps({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "serverInfo": {"name": "DaVinciResolveMCP", "version": "2.75.0"},
                "protocolVersion": "2024-11-05",
            },
        })
        mock_proc.stdout.readline.return_value = init_response + "\n"
        mock_popen.return_value = mock_proc

        client = ResolveMCPClient()
        client.start()

        assert client._running
        mock_popen.assert_called_once()

        client.stop()

    @patch("src.ops.resolve_mcp_client.subprocess.Popen")
    @patch("pathlib.Path.exists", return_value=True)
    def test_stop_terminates_process(self, mock_exists, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 12345
        init_response = json.dumps({
            "jsonrpc": "2.0", "id": 1,
            "result": {"serverInfo": {"name": "test", "version": "1.0"}},
        })
        mock_proc.stdout.readline.return_value = init_response + "\n"
        mock_popen.return_value = mock_proc

        client = ResolveMCPClient()
        client.start()
        client.stop()

        assert not client._running

    @patch("src.ops.resolve_mcp_client.subprocess.Popen")
    @patch("pathlib.Path.exists", return_value=True)
    def test_call_tool_sends_jsonrpc(self, mock_exists, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 12345

        # First readline = initialize response, second = tool response
        responses = [
            json.dumps({
                "jsonrpc": "2.0", "id": 1,
                "result": {"serverInfo": {"name": "test", "version": "1.0"}},
            }) + "\n",
            json.dumps({
                "jsonrpc": "2.0", "id": 2,
                "result": {
                    "content": [{"type": "text", "text": '"edit"'}],
                },
            }) + "\n",
        ]
        mock_proc.stdout.readline.side_effect = responses
        mock_popen.return_value = mock_proc

        client = ResolveMCPClient()
        client.start()

        result = client.call_tool("resolve_control", {"action": "get_current_page"})
        assert result == "edit"

        client.stop()

    @patch("src.ops.resolve_mcp_client.subprocess.Popen")
    @patch("pathlib.Path.exists", return_value=True)
    def test_call_tool_handles_error(self, mock_exists, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 12345

        responses = [
            json.dumps({
                "jsonrpc": "2.0", "id": 1,
                "result": {"serverInfo": {"name": "test", "version": "1.0"}},
            }) + "\n",
            json.dumps({
                "jsonrpc": "2.0", "id": 2,
                "error": {"code": -32600, "message": "Invalid request"},
            }) + "\n",
        ]
        mock_proc.stdout.readline.side_effect = responses
        mock_popen.return_value = mock_proc

        client = ResolveMCPClient()
        client.start()

        with pytest.raises(ResolveMCPError, match="MCP error -32600"):
            client.call_tool("bad_tool", {})

        client.stop()

    def test_call_tool_when_not_running(self):
        client = ResolveMCPClient()
        with pytest.raises(ResolveMCPError, match="not running"):
            client.call_tool("resolve_control", {})

    @patch("src.ops.resolve_mcp_client.subprocess.Popen")
    @patch("pathlib.Path.exists", return_value=True)
    def test_context_manager(self, mock_exists, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 12345
        init_response = json.dumps({
            "jsonrpc": "2.0", "id": 1,
            "result": {"serverInfo": {"name": "test", "version": "1.0"}},
        })
        mock_proc.stdout.readline.return_value = init_response + "\n"
        mock_popen.return_value = mock_proc

        with ResolveMCPClient() as client:
            assert client._running

    @patch("src.ops.resolve_mcp_client.subprocess.Popen")
    @patch("pathlib.Path.exists", return_value=True)
    def test_convenience_is_resolve_running(self, mock_exists, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 12345
        responses = [
            json.dumps({
                "jsonrpc": "2.0", "id": 1,
                "result": {"serverInfo": {"name": "test", "version": "1.0"}},
            }) + "\n",
            json.dumps({
                "jsonrpc": "2.0", "id": 2,
                "result": {"content": [{"type": "text", "text": '"edit"'}]},
            }) + "\n",
        ]
        mock_proc.stdout.readline.side_effect = responses
        mock_popen.return_value = mock_proc

        client = ResolveMCPClient()
        client.start()
        assert client.is_resolve_running()
        client.stop()


class TestSingleton:
    """Test the singleton accessor."""

    def teardown_method(self):
        shutdown_resolve_mcp()

    @patch("src.ops.resolve_mcp_client.ResolveMCPClient")
    def test_get_creates_client(self, mock_cls):
        mock_instance = MagicMock()
        mock_instance.is_running = True
        mock_cls.return_value = mock_instance

        client = get_resolve_mcp_client()
        assert client is mock_instance
        mock_instance.start.assert_called_once()

    def test_shutdown_clears_singleton(self):
        import src.ops.resolve_mcp_client as mod
        mod._client = MagicMock()
        shutdown_resolve_mcp()
        assert mod._client is None
