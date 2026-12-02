import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

BASE_URL = "https://v3.football.api-sports.io"
KEY_HEADER = "x-apisports-key"
DAILY_LIMIT_HEADER = "x-ratelimit-requests-limit"
DAILY_REMAINING_HEADER = "x-ratelimit-requests-remaining"
MINUTE_REMAINING_HEADER = "x-ratelimit-remaining"
MIN_INTERVAL_SECONDS = 6.5
MAX_ATTEMPTS = 4
BACKOFF_BASE_SECONDS = 10.0
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

logger = logging.getLogger(__name__)


class ApiFootballError(RuntimeError):
    pass


class DailyQuotaExhausted(ApiFootballError):
    pass


@dataclass(frozen=True)
class ApiResponse:
    payload: dict[str, Any]
    requests_limit: int | None
    requests_remaining: int | None


def header_int(headers: httpx.Headers, name: str) -> int | None:
    value = headers.get(name)
    return int(value) if value is not None and value.isdigit() else None


def error_messages(payload: dict[str, Any]) -> dict[str, str]:
    errors = payload.get("errors")
    if isinstance(errors, dict):
        return {str(name): str(message) for name, message in errors.items()}
    if isinstance(errors, list):
        return {str(index): str(message) for index, message in enumerate(errors)}
    return {}


class ApiFootballClient:
    def __init__(
        self,
        api_key: str,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        min_interval: float = MIN_INTERVAL_SECONDS,
    ) -> None:
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={KEY_HEADER: api_key},
            timeout=30.0,
            transport=transport,
        )
        self._sleep = sleep
        self._clock = clock
        self._min_interval = min_interval
        self._last_request_at: float | None = None
        self.requests_made = 0
        self.requests_remaining: int | None = None
        self.requests_limit: int | None = None

    def __enter__(self) -> "ApiFootballClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._http.close()

    def _wait_turn(self) -> None:
        if self._last_request_at is not None:
            wait = self._min_interval - (self._clock() - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
        self._last_request_at = self._clock()

    def get(self, path: str, params: dict[str, Any]) -> ApiResponse:
        last_problem = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                self._sleep(BACKOFF_BASE_SECONDS * 2 ** (attempt - 1))
            self._wait_turn()
            self.requests_made += 1
            try:
                response = self._http.get(path, params=params)
            except httpx.TransportError as error:
                last_problem = f"transport error {type(error).__name__}"
                logger.warning("GET %s attempt %d: %s", path, attempt + 1, last_problem)
                continue
            self._record_quota(response.headers)
            if response.status_code in RETRY_STATUSES:
                last_problem = f"HTTP {response.status_code}"
                logger.warning("GET %s attempt %d: %s", path, attempt + 1, last_problem)
                continue
            response.raise_for_status()
            payload = response.json()
            errors = error_messages(payload)
            if "rateLimit" in errors:
                last_problem = "per-minute rate limit"
                logger.warning("GET %s attempt %d: %s", path, attempt + 1, last_problem)
                continue
            if "requests" in errors:
                raise DailyQuotaExhausted(errors["requests"])
            if errors:
                raise ApiFootballError(f"GET {path}: {errors}")
            return ApiResponse(payload, self.requests_limit, self.requests_remaining)
        raise ApiFootballError(f"GET {path} failed after {MAX_ATTEMPTS} attempts: {last_problem}")

    def _record_quota(self, headers: httpx.Headers) -> None:
        remaining = header_int(headers, DAILY_REMAINING_HEADER)
        if remaining is not None:
            self.requests_remaining = remaining
        limit = header_int(headers, DAILY_LIMIT_HEADER)
        if limit is not None:
            self.requests_limit = limit
