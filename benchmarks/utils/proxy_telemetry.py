"""Optional per-attempt request accounting for LiteLLM-backed evaluations."""

import hashlib
import math
import os
from datetime import datetime
from time import sleep
from typing import Any

from benchmarks.utils.litellm_proxy import get_key_spend, get_spend_page


def _tokens(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("invalid token count")
    return value


def _spend(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("missing spend")
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid spend")
    return float(value)


def _project(row: dict[str, Any], model: str, provider: str) -> dict[str, Any]:
    # Never copy arbitrary metadata, response bodies or request identifiers.
    if row["model"] != model or row["custom_llm_provider"] != provider:
        raise ValueError("unexpected route")
    if row["status"] not in ("success", "failure"):
        raise ValueError("unknown status")
    start = datetime.fromisoformat(row["startTime"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(row["endTime"].replace("Z", "+00:00"))
    if end < start:
        raise ValueError("negative latency")
    usage = row["metadata"]["usage_object"]
    cached = usage.get("cache_read_input_tokens")
    if cached is None:
        cached = usage["prompt_tokens_details"]["cached_tokens"]
    return {
        "model": model,
        "provider": provider,
        "status": row["status"],
        "spend": _spend(row["spend"]),
        "input_tokens": _tokens(row["prompt_tokens"]),
        "cache_read_tokens": _tokens(cached),
        "output_tokens": _tokens(row["completion_tokens"]),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "latency_ms": (end - start).total_seconds() * 1000,
    }


def _snapshot(key_hash: str, model: str, provider: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    batch = get_spend_page(key_hash, 1)
    pages = batch["total_pages"]
    total = batch["total"]
    if (
        type(pages) is not int
        or not 1 <= pages <= 100
        or type(total) is not int
        or total < 1
    ):
        raise ValueError("missing or oversized ledger")
    for page in range(1, pages + 1):
        if page > 1:
            batch = get_spend_page(key_hash, page)
        if (
            batch.get("total_is_capped")
            or batch["page"] != page
            or batch["total_pages"] != pages
            or batch["total"] != total
            or not batch["data"]
        ):
            raise ValueError("partial page")
        for row in batch["data"]:
            ident = row["request_id"]
            if not isinstance(ident, str) or not ident or ident in rows:
                raise ValueError("missing or repeated request")
            if row["api_key"] != key_hash:
                raise ValueError("unexpected attempt")
            rows[ident] = _project(row, model, provider)
    if len(rows) != total:
        raise ValueError("partial ledger")
    return rows


def capture(
    key: str | None,
    run: str | None,
    instance: str,
    harness: str,
    critic: int,
    retry: int,
    duration: float,
) -> dict[str, Any] | None:
    """Accept two consecutive matching snapshots, including genuine free calls."""
    model = os.getenv("EVAL_PROXY_MODEL")
    provider = os.getenv("EVAL_PROXY_PROVIDER")
    if not model and not provider:
        return None
    result: dict[str, Any] = {
        "run": run,
        "instance": instance,
        "harness": harness,
        "critic_attempt": critic,
        "retry": retry,
        "duration_seconds": duration,
        "state": "incomplete",
        "requests": [],
        "spend": None,
        "key_spend": None,
    }
    if not (model and provider and key and run):
        return result

    key_hash = hashlib.sha256(key.encode()).hexdigest()
    previous = None
    for delay in (0, 1, 2):
        if delay:
            sleep(delay)
        try:
            spend = _spend(get_key_spend(key))
            result["key_spend"] = spend
            rows = _snapshot(key_hash, model, provider)
            total = math.fsum(r["spend"] for r in rows.values())
            if math.isclose(total, spend, abs_tol=1e-9):
                if previous == rows:
                    result.update(
                        state="complete", requests=list(rows.values()), spend=spend
                    )
                    return result
                previous = rows
            else:
                previous = None
        except Exception:
            # A proxy exception can contain the response or URL. Do not log it
            # or allow optional reporting to trigger another model attempt.
            previous = None
    return result
