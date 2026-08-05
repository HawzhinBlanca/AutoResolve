# Changelog - AutoResolve

All notable changes to this project will be documented in this file.

## [4.0.0] - 2026-08-04

### Added
- **Davinci Resolve MCP Engine Integration**: Replaced homegrown subprocess string execution with `ResolveMCPClient` powered by `davinci-resolve-mcp`.
- **Full API Coverage**: Supported 349/349 Resolve API methods, real CDL/LUT color grading via node graph, and multi-cam audio synchronization.
- **Modular APIRouters**: Extracted domain route handlers into `src/routers/` (`health`, `auth`, `timeline`, `render`).
- **Engine Telemetry**: Updated `/health` endpoint to monitor Resolve availability and active engine mode (`"mcp"`, `"direct"`, or `"none"`).

### Refactored & Hardened
- **Clean Facade**: Streamlined `src/resolve/davinci_api.py` to delegate to `ResolveMCPClient` with backward compatibility.
- **Resource Management**: Fixed stdio pipe handling to prevent unclosed stream warnings on process shutdown.
- **Path Validation**: Updated default allowed media roots to `$PWD/uploads`, `$PWD/media`, `$PWD/assets`, and `$PWD/tests/fixtures`.

### Removed
- Legacy placeholder scripts and fake `SetGrade()` API call generation.
