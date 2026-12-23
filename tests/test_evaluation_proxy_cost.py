"""Tests for proxy cost retrieval in the evaluation worker."""

import base64
import json
import tarfile
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from benchmarks.utils.models import EvalInstance, EvalMetadata, EvalOutput
from openhands.sdk import LLM
from openhands.sdk.critic import PassCritic


def _make_metadata(tmp_path) -> EvalMetadata:
    return EvalMetadata(
        llm=LLM(model="test-model"),
        dataset="test",
        dataset_split="test",
        max_iterations=10,
        eval_output_dir=str(tmp_path),
        details={},
        eval_limit=1,
        n_critic_runs=1,
        max_retries=0,
        critic=PassCritic(),
    )


def _make_output(instance: EvalInstance) -> EvalOutput:
    return EvalOutput(
        instance_id=instance.id,
        test_result={},
        instruction="test instruction",
        error=None,
        history=[],
        instance=instance.data,
    )


def _conversation_archive_base64(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int,
    accumulated_cost: float,
) -> str:
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as conv_tar:
        base_state = {
            "stats": {
                "usage_to_metrics": {
                    "default": {
                        "model_name": "test-model",
                        "accumulated_cost": accumulated_cost,
                        "accumulated_token_usage": {
                            "model": "test-model",
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "cache_read_tokens": cache_read_tokens,
                            "cache_write_tokens": 0,
                            "reasoning_tokens": 0,
                            "context_window": 0,
                            "per_turn_token": prompt_tokens + completion_tokens,
                            "response_id": "",
                        },
                    }
                }
            }
        }
        payload = json.dumps(base_state).encode("utf-8")
        info = tarfile.TarInfo("workspace/conversations/test/base_state.json")
        info.size = len(payload)
        conv_tar.addfile(info, BytesIO(payload))
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _build_evaluator(
    instance: EvalInstance,
    tmp_path,
    *,
    evaluate_side_effect: Exception | None = None,
    conversation_archive_base64: str | None = None,
):
    from benchmarks.utils.evaluation import Evaluation

    class TestEvaluation(Evaluation):
        def prepare_instances(self) -> list[EvalInstance]:
            return [instance]

        def prepare_workspace(
            self,
            instance: EvalInstance,
            resource_factor: int = 1,
            forward_env: list[str] | None = None,
        ):
            workspace = Mock()
            workspace.__exit__ = Mock()
            workspace.execute_command = Mock(
                return_value=SimpleNamespace(
                    exit_code=0,
                    stdout=conversation_archive_base64 or "",
                )
            )
            return workspace

        def evaluate_instance(self, instance, workspace):
            if evaluate_side_effect is not None:
                raise evaluate_side_effect
            return _make_output(instance)

    return TestEvaluation(metadata=_make_metadata(tmp_path), num_workers=1)


def test_proxy_cost_retries_after_initial_zero_spend(tmp_path):
    instance = EvalInstance(id="test_instance", data={"test": "data"})
    evaluator = _build_evaluator(instance, tmp_path)

    with (
        patch("benchmarks.utils.evaluation.create_virtual_key", return_value="sk-test"),
        patch("benchmarks.utils.evaluation.delete_key"),
        patch(
            "benchmarks.utils.evaluation.get_key_spend",
            side_effect=[0.0, 0.125],
        ) as mock_get_key_spend,
        patch("benchmarks.utils.evaluation.time.sleep") as mock_sleep,
    ):
        _, result_output = evaluator._process_one_sync(instance, critic_attempt=1)

    assert result_output.test_result["proxy_cost"] == 0.125
    assert mock_get_key_spend.call_count == 2
    mock_sleep.assert_called_once_with(2)


def test_proxy_cost_retries_after_initial_none_spend(tmp_path):
    instance = EvalInstance(id="test_instance", data={"test": "data"})
    evaluator = _build_evaluator(instance, tmp_path)

    with (
        patch("benchmarks.utils.evaluation.create_virtual_key", return_value="sk-test"),
        patch("benchmarks.utils.evaluation.delete_key"),
        patch(
            "benchmarks.utils.evaluation.get_key_spend",
            side_effect=[None, None, 0.25],
        ) as mock_get_key_spend,
        patch("benchmarks.utils.evaluation.time.sleep") as mock_sleep,
    ):
        _, result_output = evaluator._process_one_sync(instance, critic_attempt=1)

    assert result_output.test_result["proxy_cost"] == 0.25
    assert mock_get_key_spend.call_count == 3
    assert mock_sleep.call_args_list == [call(2), call(4)]


def test_final_failure_persists_proxy_cost_and_recovered_metrics(tmp_path):
    instance = EvalInstance(id="test_instance", data={"test": "data"})
    evaluator = _build_evaluator(
        instance,
        tmp_path,
        evaluate_side_effect=RuntimeError("boom"),
        conversation_archive_base64=_conversation_archive_base64(
            prompt_tokens=100,
            completion_tokens=25,
            cache_read_tokens=10,
            accumulated_cost=1.75,
        ),
    )

    with (
        patch("benchmarks.utils.evaluation.create_virtual_key", return_value="sk-test"),
        patch("benchmarks.utils.evaluation.delete_key"),
        patch(
            "benchmarks.utils.evaluation.get_key_spend",
            side_effect=[0.0, 0.5],
        ) as mock_get_key_spend,
        patch("benchmarks.utils.evaluation.time.sleep") as mock_sleep,
    ):
        _, result_output = evaluator._process_one_sync(instance, critic_attempt=1)

    assert result_output.error is not None
    assert result_output.test_result["proxy_cost"] == 0.5
    assert result_output.metrics is not None
    assert result_output.metrics.accumulated_cost == 1.75
    assert result_output.metrics.accumulated_token_usage is not None
    assert result_output.metrics.accumulated_token_usage.prompt_tokens == 100
    assert result_output.metrics.accumulated_token_usage.completion_tokens == 25
    assert result_output.metrics.accumulated_token_usage.cache_read_tokens == 10
    assert mock_get_key_spend.call_count == 2
    mock_sleep.assert_called_once_with(2)


def test_proxy_cost_retry_uses_full_backoff_when_spend_never_appears(tmp_path):
    instance = EvalInstance(id="test_instance", data={"test": "data"})
    evaluator = _build_evaluator(instance, tmp_path)

    with (
        patch("benchmarks.utils.evaluation.create_virtual_key", return_value="sk-test"),
        patch("benchmarks.utils.evaluation.delete_key"),
        patch(
            "benchmarks.utils.evaluation.get_key_spend",
            side_effect=[0.0, 0.0, 0.0, 0.0, 0.0],
        ) as mock_get_key_spend,
        patch("benchmarks.utils.evaluation.time.sleep") as mock_sleep,
    ):
        _, result_output = evaluator._process_one_sync(instance, critic_attempt=1)

    assert result_output.test_result["proxy_cost"] == 0.0
    assert mock_get_key_spend.call_count == 5
    assert mock_sleep.call_args_list == [call(2), call(4), call(8), call(16)]


def test_proxy_telemetry_retains_failed_attempt_before_delete(tmp_path, monkeypatch):
    import os

    instance = EvalInstance(id="retry-me", data={})
    evaluator = _build_evaluator(instance, tmp_path)
    evaluator.metadata.max_retries = 1
    order = []
    monkeypatch.setenv("UNIQUE_EVAL_NAME", "test-run")
    monkeypatch.setenv("EVAL_PROXY_MODEL", "model-a")
    monkeypatch.setenv("EVAL_PROXY_PROVIDER", "provider-a")

    def capture(key, run, task, harness, critic, retry, duration):
        assert (run, task, harness, critic, duration >= 0) == (
            os.environ["UNIQUE_EVAL_NAME"],
            instance.id,
            "default",
            1,
            True,
        )
        order.append(("capture", key))
        return {"retry": retry, "spend": [3, 7][retry], "state": "complete"}

    with (
        patch("benchmarks.utils.evaluation.create_virtual_key", side_effect=["a", "b"]),
        patch(
            "benchmarks.utils.evaluation.delete_key",
            side_effect=lambda k: order.append(("delete", k)),
        ),
        patch("benchmarks.utils.evaluation.get_key_spend", return_value=7),
        patch(
            "benchmarks.utils.evaluation.capture_proxy_attempt",
            side_effect=capture,
            create=True,
        ),
        patch.object(
            type(evaluator),
            "evaluate_instance",
            side_effect=[RuntimeError("retry"), _make_output(instance)],
        ),
    ):
        _, output = evaluator._process_one_sync(instance, critic_attempt=1)

    assert order == [
        ("capture", "a"),
        ("delete", "a"),
        ("capture", "b"),
        ("delete", "b"),
    ]
    assert [a["spend"] for a in output.test_result["proxy_attempts"]] == [3, 7]
    assert output.test_result["proxy_cost"] == 7


def test_final_failure_has_reconciled_proxy_rows(tmp_path, monkeypatch):
    import hashlib

    from benchmarks.utils.report_costs import calculate_costs

    instance = EvalInstance(id="final", data={})
    evaluator = _build_evaluator(
        instance, tmp_path, evaluate_side_effect=RuntimeError("failed")
    )
    monkeypatch.setenv("EVAL_PROXY_MODEL", "model-a")
    monkeypatch.setenv("EVAL_PROXY_PROVIDER", "provider-a")
    monkeypatch.setenv("UNIQUE_EVAL_NAME", "run")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("LLM_API_MASTER_KEY", "synthetic")
    digest = hashlib.sha256(b"synthetic-attempt").hexdigest()
    response = Mock()
    response.json.return_value = {
        "total": 1,
        "page": 1,
        "total_pages": 1,
        "data": [
            {
                "request_id": "id",
                "api_key": digest,
                "model": "model-a",
                "custom_llm_provider": "provider-a",
                "spend": 1.25,
                "status": "failure",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "metadata": {"usage_object": {"cache_read_input_tokens": 0}},
                "startTime": "2026-01-01T00:00:00Z",
                "endTime": "2026-01-01T00:00:01Z",
                "messages": "PRIVATE",
            }
        ],
    }
    with (
        patch(
            "benchmarks.utils.evaluation.create_virtual_key",
            return_value="synthetic-attempt",
        ),
        patch("benchmarks.utils.evaluation.delete_key") as delete,
        patch("benchmarks.utils.evaluation.get_key_spend", return_value=1.25),
        patch("benchmarks.utils.proxy_telemetry.get_key_spend", return_value=1.25),
        patch("benchmarks.utils.proxy_telemetry.sleep"),
        patch("benchmarks.utils.litellm_proxy.httpx.get", return_value=response) as get,
    ):
        _, output = evaluator._process_one_sync(instance, critic_attempt=2)
    delete.assert_called_once_with("synthetic-attempt")
    assert get.call_count == 2
    assert get.call_args.kwargs["params"]["api_key"] == digest
    assert get.call_args.args[0].endswith("/spend/logs/v2")
    assert output.error
    attempt = output.test_result["proxy_attempts"][0]
    assert attempt["requests"][0]["status"] == "failure"
    assert attempt["critic_attempt"] == 2
    assert attempt["duration_seconds"] >= 0
    assert "PRIVATE" not in output.model_dump_json()
    (tmp_path / "output.critic_attempt_2.jsonl").write_text(
        output.model_dump_json() + "\n"
    )
    calculate_costs(str(tmp_path))
    summary = json.loads((tmp_path / "cost_report.jsonl").read_text())["summary"]
    assert summary["proxy_attempt_spend"] == 1.25
    assert summary["proxy_requests"] == 1


def test_measurement_failure_never_skips_cleanup(tmp_path):
    instance = EvalInstance(id="cleanup", data={})
    evaluator = _build_evaluator(instance, tmp_path)
    with (
        patch("benchmarks.utils.evaluation.create_virtual_key", return_value="fake"),
        patch("benchmarks.utils.evaluation.delete_key") as delete,
        patch("benchmarks.utils.evaluation.get_key_spend", return_value=0.25),
        patch(
            "benchmarks.utils.evaluation.capture_proxy_attempt",
            side_effect=RuntimeError("offline"),
        ),
    ):
        _, output = evaluator._process_one_sync(instance, critic_attempt=1)
    delete.assert_called_once_with("fake")
    assert output.error is None
    assert output.test_result["proxy_attempts"][0]["state"] == "incomplete"
