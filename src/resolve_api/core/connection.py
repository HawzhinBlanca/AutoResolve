"""
Connection management for DaVinci Resolve API.

This module handles connecting to DaVinci Resolve, with automatic platform
detection, retry logic, and proper error handling.
"""

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

from .exceptions import ResolveAPINotFoundError, ResolveConnectionError, ResolveNotRunningError

logger = logging.getLogger(__name__)


class ResolveConnection:
    """
    Manages connection to DaVinci Resolve.

    This class handles:
    - Platform-specific API path detection
    - Connection with retry logic
    - Connection state management
    - Graceful disconnection

    Example:
        >>> conn = ResolveConnection()
        >>> resolve = conn.connect()
        >>> print(f"Connected to Resolve {resolve.GetVersionString()}")
        >>> conn.disconnect()
    """

    # Platform-specific API paths
    API_PATHS = {
        "darwin": Path(
            "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries" "/Fusion/Modules"
        ),
        "win32": Path(
            r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer"
            r"\Scripting\Modules"
        ),
        "linux": Path("/opt/resolve/Developer/Scripting/Modules"),
    }

    def __init__(self):
        """Initialize connection manager."""
        self._resolve: Optional[Any] = None
        self._connected: bool = False
        self._platform: str = sys.platform
        self._api_module: Optional[Any] = None

    @property
    def is_connected(self) -> bool:
        """Check if currently connected to Resolve."""
        return self._connected and self._resolve is not None

    @property
    def resolve(self) -> Any:
        """
        Get the Resolve object.

        Returns:
            Any: The Resolve object

        Raises:
            ResolveConnectionError: If not connected
        """
        if not self.is_connected:
            raise ResolveConnectionError("Not connected to DaVinci Resolve")
        return self._resolve

    def _setup_api_path(self) -> None:
        """
        Setup the API path for the current platform.

        Raises:
            ResolveAPINotFoundError: If API module path doesn't exist
        """
        api_path = self.API_PATHS.get(self._platform)

        if not api_path:
            raise ResolveAPINotFoundError(self._platform)

        # Check if path exists
        if not api_path.exists():
            logger.error(f"Resolve API path not found: {api_path}")
            raise ResolveAPINotFoundError(self._platform)

        # Add to Python path if not already there
        api_path_str = str(api_path)
        if api_path_str not in sys.path:
            sys.path.append(api_path_str)
            logger.debug(f"Added Resolve API path to sys.path: {api_path_str}")

    def _import_api_module(self) -> Any:
        """
        Import the DaVinci Resolve API module.

        Returns:
            Any: The DaVinciResolveScript module

        Raises:
            ResolveAPINotFoundError: If module cannot be imported
        """
        try:
            import DaVinciResolveScript as dvr_script

            self._api_module = dvr_script
            logger.debug("Successfully imported DaVinciResolveScript module")
            return dvr_script
        except ImportError as e:
            logger.error(f"Failed to import DaVinciResolveScript: {e}")
            raise ResolveAPINotFoundError(self._platform)

    def connect(
        self,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        timeout: float = 10.0,
    ) -> Any:
        """
        Connect to DaVinci Resolve with retry logic.

        Args:
            max_retries: Maximum number of connection attempts (default: 3)
            retry_delay: Delay between retries in seconds (default: 1.0)
            timeout: Connection timeout in seconds (default: 10.0)

        Returns:
            Any: The Resolve object

        Raises:
            ResolveNotRunningError: If Resolve is not running
            ResolveConnectionError: If connection fails
            ResolveAPINotFoundError: If API module not found
        """
        if self.is_connected:
            logger.warning("Already connected to Resolve")
            return self._resolve

        # Setup API path
        self._setup_api_path()

        # Import API module
        dvr_script = self._import_api_module()

        # Attempt connection with retries
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"Connecting to DaVinci Resolve (attempt {attempt}/{max_retries})...")

                # Connect to Resolve
                resolve = dvr_script.scriptapp("Resolve")

                if resolve is None:
                    raise ResolveNotRunningError()

                # Verify connection by getting version
                try:
                    version = resolve.GetVersionString()
                    logger.info(f"✅ Connected to DaVinci Resolve {version}")
                except Exception as e:
                    logger.error(f"Failed to verify connection: {e}")
                    raise ResolveConnectionError(f"Connection verification failed: {e}")

                # Success
                self._resolve = resolve
                self._connected = True
                return resolve

            except ResolveNotRunningError:
                # Don't retry if Resolve is not running
                logger.error("DaVinci Resolve is not running")
                raise

            except Exception as e:
                last_error = e
                logger.warning(f"Connection attempt {attempt} failed: {e}")

                if attempt < max_retries:
                    logger.info(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)

        # All retries failed
        error_msg = f"Failed to connect after {max_retries} attempts"
        if last_error:
            error_msg += f": {last_error}"

        logger.error(error_msg)
        raise ResolveConnectionError(error_msg)

    def disconnect(self) -> None:
        """
        Disconnect from DaVinci Resolve.

        This cleans up the connection state. Note that the Resolve API
        doesn't have an explicit disconnect method.
        """
        if self.is_connected:
            logger.info("Disconnecting from DaVinci Resolve")
            self._resolve = None
            self._connected = False
        else:
            logger.warning("Not connected to Resolve")

    def reconnect(
        self,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> Any:
        """
        Reconnect to DaVinci Resolve.

        Args:
            max_retries: Maximum number of connection attempts (default: 3)
            retry_delay: Delay between retries in seconds (default: 1.0)

        Returns:
            Any: The Resolve object

        Raises:
            ResolveConnectionError: If reconnection fails
        """
        logger.info("Reconnecting to DaVinci Resolve...")
        self.disconnect()
        return self.connect(max_retries=max_retries, retry_delay=retry_delay)

    def verify_connection(self) -> bool:
        """
        Verify that the connection is still valid.

        Returns:
            bool: True if connection is valid, False otherwise
        """
        if not self.is_connected:
            return False

        try:
            # Try to get version as a simple health check
            version = self._resolve.GetVersionString()
            logger.debug(f"Connection verified (Resolve {version})")
            return True
        except Exception as e:
            logger.warning(f"Connection verification failed: {e}")
            self._connected = False
            return False

    def get_version(self) -> str:
        """
        Get DaVinci Resolve version string.

        Returns:
            str: Version string (e.g., "20.2.2")

        Raises:
            ResolveConnectionError: If not connected
        """
        if not self.is_connected:
            raise ResolveConnectionError("Not connected to DaVinci Resolve")

        try:
            return self._resolve.GetVersionString()
        except Exception as e:
            raise ResolveConnectionError(f"Failed to get version: {e}")

    def get_version_info(self) -> dict:
        """
        Get detailed version information.

        Returns:
            dict: Version information including major, minor, patch

        Raises:
            ResolveConnectionError: If not connected
        """
        version_string = self.get_version()

        # Parse version string (e.g., "20.2.2" -> {major: 20, minor: 2, patch: 2})
        parts = version_string.split(".")
        version_info = {
            "full": version_string,
            "major": int(parts[0]) if len(parts) > 0 else 0,
            "minor": int(parts[1]) if len(parts) > 1 else 0,
            "patch": int(parts[2]) if len(parts) > 2 else 0,
        }

        return version_info

    def check_version_compatibility(self, min_version: str = "18.0.0") -> bool:
        """
        Check if Resolve version meets minimum requirement.

        Args:
            min_version: Minimum required version (default: "18.0.0")

        Returns:
            bool: True if version is compatible

        Raises:
            ResolveConnectionError: If not connected
        """
        version_info = self.get_version_info()
        min_parts = [int(p) for p in min_version.split(".")]

        # Compare major, minor, patch
        current = (version_info["major"], version_info["minor"], version_info["patch"])
        minimum = tuple(min_parts + [0] * (3 - len(min_parts)))  # Pad with zeros

        compatible = current >= minimum

        if not compatible:
            logger.warning(f"Resolve version {version_info['full']} is below minimum {min_version}")

        return compatible


@contextmanager
def resolve_connection(
    max_retries: int = 3,
    retry_delay: float = 1.0,
    auto_disconnect: bool = True,
):
    """
    Context manager for Resolve connection.

    Args:
        max_retries: Maximum connection attempts (default: 3)
        retry_delay: Delay between retries in seconds (default: 1.0)
        auto_disconnect: Disconnect on exit (default: True)

    Yields:
        Any: The Resolve object

    Example:
        >>> with resolve_connection() as resolve:
        ...     print(f"Connected to {resolve.GetVersionString()}")
    """
    conn = ResolveConnection()
    try:
        resolve = conn.connect(max_retries=max_retries, retry_delay=retry_delay)
        yield resolve
    finally:
        if auto_disconnect:
            conn.disconnect()


# ============================================================================
# Singleton Connection Manager
# ============================================================================

_global_connection: Optional[ResolveConnection] = None


def get_connection() -> ResolveConnection:
    """
    Get the global singleton connection instance.

    Returns:
        ResolveConnection: The global connection instance
    """
    global _global_connection

    if _global_connection is None:
        _global_connection = ResolveConnection()

    return _global_connection


def connect_to_resolve(
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> Any:
    """
    Connect to DaVinci Resolve using the global connection.

    Args:
        max_retries: Maximum connection attempts (default: 3)
        retry_delay: Delay between retries in seconds (default: 1.0)

    Returns:
        Any: The Resolve object
    """
    conn = get_connection()
    return conn.connect(max_retries=max_retries, retry_delay=retry_delay)


def disconnect_from_resolve() -> None:
    """Disconnect from DaVinci Resolve using the global connection."""
    conn = get_connection()
    conn.disconnect()


def is_resolve_connected() -> bool:
    """
    Check if connected to DaVinci Resolve.

    Returns:
        bool: True if connected, False otherwise
    """
    global _global_connection

    if _global_connection is None:
        return False

    return _global_connection.is_connected
