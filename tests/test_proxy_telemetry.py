"""Synthetic LiteLLM pages, no external services."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from benchmarks.utils import proxy_telemetry as telemetry


KEY = "synthetic-test-only"
DIGEST = hashlib.sha256(KEY.encode()).hexdigest()


def row(number=1, spend=0.25):
    return {
        "request_id": str(number),
        "api_key": DIGEST,
        "model": "model-a",
        "custom_llm_provider": "provider-a",
        "status": "success",
        "spend": spend,
        "prompt_tokens": 20,
        "completion_tokens": 3,
        "startTime": "2026-01-01T00:00:00.000Z",
        "endTime": "2026-01-01T00:00:00.250Z",
        "metadata": {
            "usage_object": {"prompt_tokens_details": {"cached_tokens": 5}},
            "headers": "PRIVATE",
        },
        "messages": "PRIVATE",
        "response": "PRIVATE",
        "request_body": "PRIVATE",
    }


def page(*rows, number=1, total=None):
    return {
        "data": list(rows),
        "page": number,
        "total": len(rows) if total is None else total,
        "total_pages": 1 if total is None else 2,
    }


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setenv("EVAL_PROXY_MODEL", "model-a")
    monkeypatch.setenv("EVAL_PROXY_PROVIDER", "provider-a")
    monkeypatch.setattr(telemetry, "sleep", lambda _: None)

    def run(pages, spend=0.25):
        fetch = Mock(side_effect=pages)
        monkeypatch.setattr(telemetry, "get_spend_page", fetch)
        monkeypatch.setattr(telemetry, "get_key_spend", lambda _: spend)
        result = telemetry.capture(KEY, "test", "task", "default", 1, 0, 1.5)
        assert result is not None
        assert "PRIVATE" not in json.dumps(result)
        assert DIGEST not in json.dumps(result)
        return result

    return run


def test_delayed_second_page_and_failure(capture):
    a = page(row(), total=2)
    b = page(dict(row(2), status="failure"), number=2, total=2)
    result = capture([page(row()), a, b, a, b], 0.5)
    assert result["state"] == "complete"
    assert result["spend"] == 0.5
    assert [r["status"] for r in result["requests"]] == ["success", "failure"]
    assert result["requests"][0]["latency_ms"] == 250
    assert result["requests"][0]["cache_read_tokens"] == 5


def test_observed_zero_is_not_missing(capture):
    result = capture([page(row(spend=0))] * 3, 0)
    assert result["state"] == "complete"
    assert result["spend"] == 0


@pytest.mark.parametrize(
    "data",
    [
        page(),
        page(row(spend=0.2)),
        page(row(spend=-1)),
        page(row(spend=float("nan"))),
        page(dict(row(), status="PRIVATE")),
        page(dict(row(), prompt_tokens=None)),
        page(dict(row(), api_key="other")),
        dict(page(row()), total_is_capped=True),
        page(row(), row()),
        page(dict(row(), model="PRIVATE")),
        page(dict(row(), custom_llm_provider="PRIVATE")),
        page(dict(row(), endTime="PRIVATE")),
        page(dict(row(), metadata={})),
    ],
)
def test_reject_incomplete_or_misrouted_data(capture, data):
    result = capture([data] * 3)
    assert result["state"] == "incomplete"
    assert result["spend"] is None


def test_partial_pages_are_not_a_total(capture):
    result = capture([page(row(), total=2), page(row(2), number=2, total=3)] * 3)
    assert result["state"] == "incomplete"


def test_equal_cost_is_not_enough_when_pages_change(capture):
    pages = [page(row(i)) for i in range(3)]
    assert capture(pages)["state"] == "incomplete"


def test_transport_errors_do_not_leak(capture, caplog):
    result = capture([RuntimeError("PRIVATE")] * 3)
    assert result["state"] == "incomplete"
    assert result["key_spend"] == 0.25
    assert "PRIVATE" not in caplog.text


def test_opt_in_is_explicit(monkeypatch):
    monkeypatch.delenv("EVAL_PROXY_MODEL", raising=False)
    monkeypatch.delenv("EVAL_PROXY_PROVIDER", raising=False)
    assert telemetry.capture(None, None, "i", "default", 1, 0, 0) is None
