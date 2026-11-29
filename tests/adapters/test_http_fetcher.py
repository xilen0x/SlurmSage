from pathlib import Path

import httpx
import pytest

from slurmsage.adapters.http_fetcher import CachedHttpFetcher

URL = "https://slurm.schedmd.com/sbatch.html"


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_cache_miss_downloads_and_stores_page(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, text="<html>sbatch</html>")

    fetcher = CachedHttpFetcher(tmp_path, client=_client(handler), sleep=lambda _: None)

    html = fetcher.fetch(URL)

    assert html == "<html>sbatch</html>"
    assert calls == [URL]
    assert (tmp_path / "slurm.schedmd.com" / "sbatch.html").read_text() == html


def test_cache_hit_does_not_touch_the_network(tmp_path: Path) -> None:
    cached = tmp_path / "slurm.schedmd.com" / "sbatch.html"
    cached.parent.mkdir(parents=True)
    cached.write_text("<html>cached</html>")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network must not be called on a cache hit")

    fetcher = CachedHttpFetcher(tmp_path, client=_client(handler), sleep=lambda _: None)

    assert fetcher.fetch(URL) == "<html>cached</html>"


def test_http_error_raises_and_caches_nothing(tmp_path: Path) -> None:
    fetcher = CachedHttpFetcher(
        tmp_path,
        client=_client(lambda request: httpx.Response(404)),
        sleep=lambda _: None,
    )

    with pytest.raises(httpx.HTTPStatusError):
        fetcher.fetch(URL)
    assert not any(tmp_path.rglob("*.html"))


def test_waits_between_network_requests_to_be_polite(tmp_path: Path) -> None:
    sleeps: list[float] = []
    fetcher = CachedHttpFetcher(
        tmp_path,
        client=_client(lambda request: httpx.Response(200, text="ok")),
        min_interval=1.0,
        sleep=sleeps.append,
        clock=iter([0.0, 0.2, 1.2]).__next__,
    )

    fetcher.fetch("https://slurm.schedmd.com/srun.html")
    fetcher.fetch("https://slurm.schedmd.com/squeue.html")

    assert sleeps == [pytest.approx(0.8)]


def test_rejects_urls_that_would_escape_the_cache_dir(tmp_path: Path) -> None:
    fetcher = CachedHttpFetcher(tmp_path, client=_client(lambda r: httpx.Response(200)))

    with pytest.raises(ValueError, match="unsafe"):
        fetcher.fetch("https://slurm.schedmd.com/../../etc/passwd")
