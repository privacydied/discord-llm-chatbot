"""HTTP retries stop as soon as the host circuit breaker opens [REH]."""

import httpx
import pytest

from bot.http_client import RequestConfig, SharedHttpClient


class _FailingClient:
    def __init__(self) -> None:
        self.calls = 0

    async def request(self, **kwargs) -> httpx.Response:
        self.calls += 1
        msg = "connection refused"
        raise httpx.ConnectError(msg)


@pytest.mark.asyncio
async def test_retries_abort_when_breaker_opens() -> None:
    client = SharedHttpClient({})
    failing = _FailingClient()
    client.client = failing  # type: ignore[assignment]

    breaker = client._get_circuit_breaker("x.com")
    breaker.failure_count = breaker.failure_threshold - 1  # one more failure opens it

    cfg = RequestConfig(max_retries=3, retry_delay_base=0.001, retry_delay_max=0.001)
    with pytest.raises(httpx.ConnectError):
        await client.request("GET", "https://x.com/status/1", cfg)

    assert failing.calls == 1
    assert breaker.state == "OPEN"
    assert client.metrics.circuit_breaker_trips == 1
    assert client.metrics.requests_retried == 0
