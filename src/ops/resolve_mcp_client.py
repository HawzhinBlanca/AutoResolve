"""
Thin MCP client for davinci-resolve-mcp.

Spawns the MCP server as a subprocess and communicates via JSON-RPC over stdio.
This replaces AutoResolve's homegrown Resolve scripting layer with the battle-tested
davinci-resolve-mcp project (https://github.com/samuelgursky/davinci-resolve-mcp).

MIT licensed, no pro tier gates.
"""

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Where davinci-resolve-mcp is installed
_DEFAULT_MCP_DIR = os.getenv(
    "RESOLVE_MCP_DIR",
    os.path.expanduser("~/davinci-resolve-mcp"),
)

_DEFAULT_VENV_PYTHON = os.path.join(_DEFAULT_MCP_DIR, "venv", "bin", "python")
_DEFAULT_SERVER_SCRIPT = os.path.join(_DEFAULT_MCP_DIR, "src", "server.py")


class ResolveMCPError(Exception):
    """Raised when an MCP tool call fails."""


class ResolveMCPClient:
    """
    Manages a davinci-resolve-mcp server subprocess and sends JSON-RPC calls.

    Usage:
        client = ResolveMCPClient()
        client.start()
        result = client.call_tool("resolve_control", {"action": "get_current_page"})
        client.stop()

    Or as a context manager:
        with ResolveMCPClient() as client:
            result = client.call_tool("resolve_control", {"action": "get_current_page"})
    """

    def __init__(
        self,
        mcp_dir: Optional[str] = None,
        python_path: Optional[str] = None,
        server_script: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self._mcp_dir = mcp_dir or _DEFAULT_MCP_DIR
        self._python = python_path or _DEFAULT_VENV_PYTHON
        self._server_script = server_script or _DEFAULT_SERVER_SCRIPT
        self._timeout = timeout
        self._process: Optional[subprocess.Popen] = None
        self._request_id = 0
        self._lock = threading.Lock()
        self._running = False

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def start(self) -> None:
        """Spawn the MCP server subprocess."""
        if self._running:
            return

        if not Path(self._server_script).exists():
            raise FileNotFoundError(
                f"davinci-resolve-mcp not found at {self._server_script}. "
                f"Install it: git clone https://github.com/samuelgursky/davinci-resolve-mcp.git {self._mcp_dir} && "
                f"cd {self._mcp_dir} && python install.py"
            )

        python = self._python if Path(self._python).exists() else shutil.which("python3") or "python"

        self._process = subprocess.Popen(
            [python, self._server_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self._mcp_dir,
            text=True,
            bufsize=1,
        )

        # Wait for server initialization
        self._running = True
        logger.info("davinci-resolve-mcp server started (pid=%d)", self._process.pid)

        # Send initialize request per MCP protocol
        self._send_initialize()

    def stop(self) -> None:
        """Terminate the MCP server subprocess."""
        if self._process and self._running:
            try:
                if self._process.stdin:
                    self._process.stdin.close()
                if self._process.stdout:
                    self._process.stdout.close()
                if self._process.stderr:
                    self._process.stderr.close()
                self._process.wait(timeout=5)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._running = False
            logger.info("davinci-resolve-mcp server stopped")


    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._running and self._process and self._process.poll() is None

    # ── MCP Protocol ──────────────────────────────────────────────────────

    def _next_id(self) -> int:
        with self._lock:
            self._request_id += 1
            return self._request_id

    def _send_jsonrpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Send a JSON-RPC request and return the result."""
        if not self.is_running:
            raise ResolveMCPError("MCP server is not running")

        request = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params,
        }

        request_line = json.dumps(request) + "\n"

        try:
            self._process.stdin.write(request_line)
            self._process.stdin.flush()

            # Read response (blocking with timeout via thread)
            response_line = self._read_response_line()
            if not response_line:
                raise ResolveMCPError("No response from MCP server")

            response = json.loads(response_line)

            if "error" in response:
                err = response["error"]
                raise ResolveMCPError(
                    f"MCP error {err.get('code', '?')}: {err.get('message', 'Unknown error')}"
                )

            return response.get("result", {})

        except json.JSONDecodeError as e:
            raise ResolveMCPError(f"Invalid JSON response: {e}") from e

    def _read_response_line(self) -> Optional[str]:
        """Read a single line from stdout, skipping notifications."""
        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            line = self._process.stdout.readline()
            if not line:
                return None
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                # Skip notifications (no "id" field)
                if "id" in msg:
                    return line
            except json.JSONDecodeError:
                continue
        raise ResolveMCPError(f"Timeout waiting for response ({self._timeout}s)")

    def _send_initialize(self) -> None:
        """Send MCP initialize handshake."""
        try:
            result = self._send_jsonrpc("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "AutoResolve",
                    "version": "3.2",
                },
            })
            logger.info(
                "MCP initialized: %s v%s",
                result.get("serverInfo", {}).get("name", "unknown"),
                result.get("serverInfo", {}).get("version", "unknown"),
            )
            # Send initialized notification
            self._process.stdin.write(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            )
            self._process.stdin.flush()
        except Exception as e:
            logger.warning("MCP initialize handshake failed: %s", e)

    # ── Tool Calls ────────────────────────────────────────────────────────

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        Call an MCP tool by name with arguments.

        Args:
            tool_name: The compound tool name (e.g., "resolve_control", "media_pool")
            arguments: Tool-specific arguments dict

        Returns:
            The tool's result content
        """
        result = self._send_jsonrpc("tools/call", {
            "name": tool_name,
            "arguments": arguments,
        })
        # MCP returns content as a list of content blocks
        content = result.get("content", [])
        if content and isinstance(content, list):
            # Return the text content of the first block
            first = content[0]
            if isinstance(first, dict) and first.get("type") == "text":
                text = first.get("text", "")
                try:
                    return json.loads(text)
                except (json.JSONDecodeError, TypeError):
                    return text
        return content

    def list_tools(self) -> List[Dict[str, Any]]:
        """List all available MCP tools."""
        result = self._send_jsonrpc("tools/list", {})
        return result.get("tools", [])

    # ── Convenience Methods (maps to AutoResolve's current API surface) ──

    def is_resolve_running(self) -> bool:
        """Check if DaVinci Resolve is running."""
        try:
            result = self.call_tool("resolve_control", {"action": "get_current_page"})
            return result is not None and "error" not in str(result).lower()
        except ResolveMCPError:
            return False

    def get_current_page(self) -> Optional[str]:
        """Get the current Resolve page (edit, color, fairlight, etc.)."""
        try:
            return self.call_tool("resolve_control", {"action": "get_current_page"})
        except ResolveMCPError:
            return None

    def create_project(self, name: str) -> Dict[str, Any]:
        """Create a new Resolve project."""
        return self.call_tool("project_manager", {
            "action": "create_project",
            "name": name,
        })

    def load_project(self, name: str) -> Dict[str, Any]:
        """Load an existing Resolve project."""
        return self.call_tool("project_manager", {
            "action": "load_project",
            "name": name,
        })

    def import_media(self, file_paths: List[str]) -> Dict[str, Any]:
        """Import media files into the current project's media pool."""
        return self.call_tool("media_pool", {
            "action": "import_media",
            "file_paths": file_paths,
        })

    def create_timeline(self, name: str) -> Dict[str, Any]:
        """Create an empty timeline."""
        return self.call_tool("media_pool", {
            "action": "create_empty_timeline",
            "name": name,
        })

    def append_to_timeline(self, clip_infos: List[Dict]) -> Dict[str, Any]:
        """Append clips to the current timeline."""
        return self.call_tool("media_pool", {
            "action": "append_to_timeline",
            "clip_infos": clip_infos,
        })

    def set_cdl(
        self, track_type: str, track_index: int, item_index: int, cdl: Dict
    ) -> Dict[str, Any]:
        """Apply CDL color correction to a timeline item."""
        return self.call_tool("timeline_item_color", {
            "action": "set_cdl",
            "track_type": track_type,
            "track_index": track_index,
            "item_index": item_index,
            **cdl,
        })

    def set_lut(
        self, track_type: str, track_index: int, item_index: int,
        node_index: int, lut_path: str,
    ) -> Dict[str, Any]:
        """Apply a LUT to a node on a timeline item."""
        return self.call_tool("graph", {
            "action": "set_lut",
            "track_type": track_type,
            "track_index": track_index,
            "item_index": item_index,
            "node_index": node_index,
            "lut_path": lut_path,
        })

    def export_timeline(self, file_path: str, export_type: str = "fcpxml") -> Dict[str, Any]:
        """Export the current timeline to FCPXML, EDL, etc."""
        return self.call_tool("timeline", {
            "action": "export",
            "file_path": file_path,
            "export_type": export_type,
        })

    def add_render_job(self, preset: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Add a render job to the render queue."""
        params = {"action": "add_render_job"}
        if preset:
            params["preset"] = preset
        params.update(kwargs)
        return self.call_tool("render", params)

    def start_render(self) -> Dict[str, Any]:
        """Start rendering all queued jobs."""
        return self.call_tool("render", {"action": "start_render"})

    def get_project_settings(self) -> Dict[str, Any]:
        """Get current project settings."""
        return self.call_tool("project_settings", {
            "action": "get_setting",
        })


# ── Singleton accessor ────────────────────────────────────────────────────

_client: Optional[ResolveMCPClient] = None


def get_resolve_mcp_client(**kwargs) -> ResolveMCPClient:
    """Get or create the singleton MCP client."""
    global _client
    if _client is None or not _client.is_running:
        _client = ResolveMCPClient(**kwargs)
        _client.start()
    return _client


def shutdown_resolve_mcp() -> None:
    """Shutdown the singleton MCP client."""
    global _client
    if _client:
        _client.stop()
        _client = None
