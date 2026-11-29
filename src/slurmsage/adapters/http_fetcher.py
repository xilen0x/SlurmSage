"""HTTP adapter that downloads pages once and serves them from a local cache."""

import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx

USER_AGENT = "SlurmSage/0.1 (+https://github.com/xilen0x/SlurmSage)"


class CachedHttpFetcher:
    """Fetch a URL, caching the body under `cache_dir/<host>/<path>`.

    Cached pages are never re-downloaded, so re-running ingestion is cheap and
    does not hit the documentation servers again. Network requests are spaced by
    `min_interval` seconds to be polite to those servers.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        client: httpx.Client | None = None,
        min_interval: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cache_dir = cache_dir
        self._client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=30.0, follow_redirects=True
        )
        self._min_interval = min_interval
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None

    def fetch(self, url: str) -> str:
        path = self._cache_path(url)
        if path.exists():
            return path.read_text(encoding="utf-8")

        self._wait_turn()
        response = self._client.get(url)
        self._last_request = self._clock()
        response.raise_for_status()

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.text, encoding="utf-8")
        return response.text

    def _wait_turn(self) -> None:
        if self._last_request is None:
            return
        elapsed = self._clock() - self._last_request
        if elapsed < self._min_interval:
            self._sleep(self._min_interval - elapsed)

    def _cache_path(self, url: str) -> Path:
        parsed = urlparse(url)
        segments = [s for s in parsed.path.split("/") if s]
        if not parsed.hostname or any(s in (".", "..") for s in segments):
            raise ValueError(f"unsafe URL for cache: {url}")
        return self._cache_dir.joinpath(parsed.hostname, *(segments or ["index.html"]))
