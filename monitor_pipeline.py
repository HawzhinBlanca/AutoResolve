#!/usr/bin/env python3
"""CLI entrypoint for monitoring AutoResolve pipeline tasks."""

from __future__ import annotations

import argparse
import asyncio
import sys

from src.monitoring import pipeline_runtime as runtime


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AutoResolve pipeline monitor")
    parser.add_argument("--base-url", default=runtime.DEFAULT_BASE_URL, help="Backend base URL")
    parser.add_argument(
        "--api-key", default=runtime.DEFAULT_API_KEY, help="API key for authentication"
    )
    parser.add_argument(
        "--task-id", default=runtime.DEFAULT_TASK_ID, help="Task identifier to monitor"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=runtime.DEFAULT_INTERVAL_SECONDS,
        help="Polling interval in seconds",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=runtime.DEFAULT_TIMEOUT_SECONDS,
        help="Request timeout in seconds",
    )
    return parser


def build_config(args: argparse.Namespace) -> runtime.MonitorConfig:
    builder = runtime.MonitorConfigBuilder()
    builder.with_base_url(args.base_url)
    builder.with_api_key(args.api_key)
    builder.with_task_id(args.task_id)
    builder.with_poll_interval(args.interval)
    builder.with_timeout(args.timeout)
    return builder.build()


def configure_runtime(config: runtime.MonitorConfig) -> runtime.MonitorRuntime:
    console = runtime.ConsoleWriter()
    session = runtime.HttpClientFactory(config).create()
    fetcher = runtime.HttpStatusFetcher(session, config)
    publisher = runtime.EventPublisher()
    publisher.subscribe(runtime.ProgressObserver(console))
    publisher.subscribe(runtime.CompletionObserver(console))
    return runtime.MonitorRuntime(
        fetcher=fetcher,
        publisher=publisher,
        console=console,
        cleanup=session.close,
    )


async def run_monitoring(config: runtime.MonitorConfig) -> bool:
    runtime_context = configure_runtime(config)
    runtime_context.console.show_header(config.task_id)
    try:
        monitor = runtime.PipelineMonitor(runtime_context, config.poll_interval)
        return await monitor.execute()
    finally:
        runtime_context.close()


async def run_cli() -> int:
    parser = create_argument_parser()
    args = parser.parse_args()
    config = build_config(args)
    complete = await run_monitoring(config)
    return 0 if complete else 1


def main() -> None:
    exit_code = asyncio.run(run_cli())
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
