"""Core runtime abstractions for the AutoResolve pipeline monitor."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from typing import Any, Callable, Protocol

import requests

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_API_KEY = "test-api-key"
DEFAULT_TASK_ID = "task_0e630f8d8aed47b0aabf2ce68966517c"
DEFAULT_INTERVAL_SECONDS = 5.0
DEFAULT_TIMEOUT_SECONDS = 10.0


class StatusFetchError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass(frozen=True)
class MonitorConfig:
    base_url: str
    api_key: str
    task_id: str
    poll_interval: float
    request_timeout: float


class MonitorConfigBuilder:
    def __init__(self) -> None:
        self._base_url = DEFAULT_BASE_URL
        self._api_key = DEFAULT_API_KEY
        self._task_id = DEFAULT_TASK_ID
        self._poll_interval = DEFAULT_INTERVAL_SECONDS
        self._timeout = DEFAULT_TIMEOUT_SECONDS

    def with_base_url(self, base_url: str) -> MonitorConfigBuilder:
        self._base_url = base_url.strip() or self._base_url
        return self

    def with_api_key(self, api_key: str) -> MonitorConfigBuilder:
        self._api_key = api_key.strip() or self._api_key
        return self

    def with_task_id(self, task_id: str) -> MonitorConfigBuilder:
        self._task_id = task_id.strip() or self._task_id
        return self

    def with_poll_interval(self, interval: float) -> MonitorConfigBuilder:
        if interval <= 0:
            raise ValueError("Poll interval must be positive.")
        self._poll_interval = interval
        return self

    def with_timeout(self, timeout: float) -> MonitorConfigBuilder:
        if timeout <= 0:
            raise ValueError("Timeout must be positive.")
        self._timeout = timeout
        return self

    def build(self) -> MonitorConfig:
        self._validate_required_fields()
        return MonitorConfig(
            base_url=self._normalise_url(self._base_url),
            api_key=self._api_key,
            task_id=self._task_id,
            poll_interval=self._poll_interval,
            request_timeout=self._timeout,
        )

    def _validate_required_fields(self) -> None:
        fields = {"base_url": self._base_url, "api_key": self._api_key, "task_id": self._task_id}
        missing = [name for name, value in fields.items() if not value]
        if missing:
            raise ValueError(f"Missing required configuration fields: {', '.join(missing)}")

    @staticmethod
    def _normalise_url(value: str) -> str:
        return value.rstrip("/")


class HttpClientFactory:
    def __init__(self, config: MonitorConfig) -> None:
        self._config = config

    def create(self) -> requests.Session:
        session = requests.Session()
        session.headers.update({"x-api-key": self._config.api_key, "Accept": "application/json"})
        return session


@dataclass(frozen=True)
class PipelineStatusSnapshot:
    state: str
    stage: str
    progress_percent: float
    payload: dict[str, Any]

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> PipelineStatusSnapshot:
        defaults = {"state": "unknown", "current_stage": "unknown", "progress": 0.0}
        state, stage, progress = (
            payload.get("state", defaults["state"]),
            payload.get("current_stage", defaults["current_stage"]),
            payload.get("progress", defaults["progress"]),
        )
        return cls(
            state=str(state),
            stage=str(stage),
            progress_percent=float(progress or 0.0),
            payload=payload,
        )

    @property
    def is_terminal(self) -> bool:
        return self.state in {"completed", "failed"}

    @property
    def succeeded(self) -> bool:
        return self.state == "completed"

    @cached_property
    def serialized_payload(self) -> str:
        return json.dumps(self.payload, indent=2)


class StatusFetcherStrategy(Protocol):
    async def fetch(self) -> PipelineStatusSnapshot: ...


class HttpStatusFetcher:
    def __init__(self, session: requests.Session, config: MonitorConfig) -> None:
        self._session = session
        self._config = config

    async def fetch(self) -> PipelineStatusSnapshot:
        return await asyncio.to_thread(self._fetch_sync)

    def _fetch_sync(self) -> PipelineStatusSnapshot:
        url = f"{self._config.base_url}/api/pipeline/status/{self._config.task_id}"
        try:
            response = self._session.get(url, timeout=self._config.request_timeout)
        except requests.RequestException as exc:
            raise StatusFetchError("Request failed") from exc
        if response.status_code != 200:
            raise StatusFetchError(
                "Unexpected status code.",
                status_code=response.status_code,
                body=response.text.strip(),
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise StatusFetchError(
                "Invalid JSON payload.", status_code=response.status_code, body=response.text
            ) from exc
        return PipelineStatusSnapshot.from_payload(payload)


class StatusObserver(Protocol):
    async def on_status(self, snapshot: PipelineStatusSnapshot) -> None: ...


class EventPublisher:
    def __init__(self) -> None:
        self._observers: list[StatusObserver] = []

    def subscribe(self, observer: StatusObserver) -> None:
        self._observers.append(observer)

    async def publish(self, snapshot: PipelineStatusSnapshot) -> None:
        for observer in tuple(self._observers):
            await observer.on_status(snapshot)


class ConsoleWriter:
    def show_header(self, task_id: str) -> None:
        print(f"📊 Monitoring task: {task_id}")
        print("=" * 80)

    def show_fetch_failure(self, error: StatusFetchError) -> None:
        code = error.status_code if error.status_code is not None else "unknown"
        body = error.body or str(error)
        print(f"❌ Status check failed: {code}")
        print(f"   Response: {body}")

    def show_retry(self, interval: float) -> None:
        print(f"⚠️  Could not get status, retrying in {interval:.0f}s...")

    def show_progress(self, snapshot: PipelineStatusSnapshot) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(
            f"[{timestamp}] Stage: {snapshot.stage:20s} "
            f"Progress: {snapshot.progress_percent:5.1f}%  State: {snapshot.state}"
        )

    def show_success(self, snapshot: PipelineStatusSnapshot) -> None:
        print("=" * 80)
        print("✅ Pipeline completed successfully!")
        print("\nFinal Results:")
        print(snapshot.serialized_payload)

    def show_failure(self, snapshot: PipelineStatusSnapshot) -> None:
        print("=" * 80)
        print("❌ Pipeline failed!")
        error = snapshot.payload.get("error", "Unknown error")
        print(f"Error: {error}")
        print("\nFull status:")
        print(snapshot.serialized_payload)


class ProgressObserver:
    def __init__(self, console: ConsoleWriter, *, delta_threshold: float = 5.0) -> None:
        self._console = console
        self._delta_threshold = delta_threshold
        self._last_stage: str | None = None
        self._last_progress: float | None = None

    async def on_status(self, snapshot: PipelineStatusSnapshot) -> None:
        if not self._should_report(snapshot):
            return
        self._console.show_progress(snapshot)
        self._last_stage = snapshot.stage
        self._last_progress = snapshot.progress_percent

    def _should_report(self, snapshot: PipelineStatusSnapshot) -> bool:
        if self._last_stage is None:
            return True
        stage_changed = snapshot.stage != self._last_stage
        progress_changed = abs(snapshot.progress_percent - (self._last_progress or 0.0))
        return stage_changed or progress_changed >= self._delta_threshold


class CompletionObserver:
    def __init__(self, console: ConsoleWriter) -> None:
        self._console = console
        self._has_reported = False

    async def on_status(self, snapshot: PipelineStatusSnapshot) -> None:
        if self._has_reported or not snapshot.is_terminal:
            return
        self._has_reported = True
        if snapshot.succeeded:
            self._console.show_success(snapshot)
        else:
            self._console.show_failure(snapshot)


@dataclass(frozen=True)
class MonitorRuntime:
    fetcher: StatusFetcherStrategy
    publisher: EventPublisher
    console: ConsoleWriter
    cleanup: Callable[[], None]

    def close(self) -> None:
        self.cleanup()


class PipelineMonitor:
    def __init__(self, runtime: MonitorRuntime, poll_interval: float) -> None:
        self._runtime = runtime
        self._poll_interval = poll_interval

    async def execute(self) -> bool:
        while True:
            try:
                snapshot = await self._runtime.fetcher.fetch()
            except StatusFetchError as error:
                self._runtime.console.show_fetch_failure(error)
                self._runtime.console.show_retry(self._poll_interval)
                await asyncio.sleep(self._poll_interval)
                continue
            await self._runtime.publisher.publish(snapshot)
            if snapshot.is_terminal:
                return snapshot.succeeded
            await asyncio.sleep(self._poll_interval)
