#!/usr/bin/env python3
"""
Pytector Wrapper - Optional security scanning
Provides fallback when pytector is not installed
"""
import logging

logger = logging.getLogger(__name__)


def scan_strict(data: any) -> dict:
    """
    Scan data for security issues using pytector in strict mode.
    Falls back gracefully if pytector is not installed.
    
    Args:
        data: Any data to scan (dict, str, list, etc.)
    
    Returns:
        dict: Scan results (empty if pytector not available)
    
    Raises:
        ValueError: If malicious content is detected
    """
    try:
        import pytector  # type: ignore
        
        result = pytector.scan(data, mode="strict")
        
        # If scan returned a result with issues, raise ValueError
        if result and isinstance(result, dict):
            if result.get("flagged") or result.get("detected"):
                raise ValueError(f"Security scan failed: {result}")
        
        return result or {}
    
    except ImportError:
        # Pytector not installed - log and allow through
        logger.debug("pytector not installed, skipping scan")
        return {}
    
    except ValueError:
        # Re-raise security violations
        raise
    
    except Exception as e:
        # Log other errors but don't block
        logger.warning(f"pytector scan error (non-blocking): {e}")
        return {}

