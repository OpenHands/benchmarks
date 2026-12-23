"""Tests for cost report generation."""

import json

from benchmarks.utils.report_costs import calculate_costs, extract_proxy_cost


def test_extract_proxy_cost_sums_entries():
    jsonl_data = [
        {"test_result": {"proxy_cost": 1.25}},
        {"test_result": {"proxy_cost": 2.5}},
        {"test_result": {}},
        None,
    ]

    total, zero_count = extract_proxy_cost(jsonl_data)
    assert total == 3.75
    assert zero_count == 0


def test_extract_proxy_cost_counts_zero_cost_instances():
    jsonl_data = [
        {"test_result": {"proxy_cost": 1.25}},
        {"test_result": {"proxy_cost": 0.0}},
        {"test_result": {"proxy_cost": 0.0}},
        {"test_result": {}},
    ]

    total, zero_count = extract_proxy_cost(jsonl_data)
    assert total == 1.25
    assert zero_count == 2


def test_calculate_costs_writes_top_level_proxy_cost_summary(tmp_path):
    output_file = tmp_path / "output.jsonl"
    critic_file = tmp_path / "output.critic_attempt_1.jsonl"

    output_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "metrics": {"accumulated_cost": 1.0},
                        "test_result": {"proxy_cost": 2.0},
                        "history": [],
                    }
                ),
                json.dumps(
                    {
                        "metrics": {"accumulated_cost": 3.0},
                        "test_result": {"proxy_cost": 4.0},
                        "history": [],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    critic_file.write_text(
        json.dumps(
            {
                "metrics": {"accumulated_cost": 5.0},
                "test_result": {"proxy_cost": 6.0},
                "history": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    calculate_costs(str(tmp_path))

    report = json.loads((tmp_path / "cost_report.jsonl").read_text(encoding="utf-8"))

    assert "proxy_cost_summary" in report
    assert report["proxy_cost_summary"]["total_proxy_cost"] == 6.0
    assert report["proxy_cost_summary"]["zero_proxy_cost_instances"] == 0
    assert report["proxy_cost_summary"]["only_main_output_proxy_cost"] == 6.0
    assert report["proxy_cost_summary"]["sum_critic_files_proxy_cost"] == 6.0


def test_report_counts_retries_once_and_declines_partial_totals(tmp_path):
    def attempt(spend, retry):
        return {
            "state": "complete",
            "instance": "a",
            "run": "run",
            "harness": "default",
            "critic_attempt": 1,
            "retry": retry,
            "spend": spend,
            "requests": [
                {
                    "model": "m",
                    "provider": "test",
                    "input_tokens": 10,
                    "cache_read_tokens": 4,
                }
            ],
        }

    entry = {
        "instance_id": "a",
        "test_result": {
            "proxy_cost": 7,
            "proxy_attempts": [attempt(3, 0), attempt(7, 1)],
        },
    }
    main = tmp_path / "output.jsonl"
    critic = tmp_path / "output.critic_attempt_1.jsonl"
    for f in (main, critic):
        f.write_text(json.dumps(entry) + "\n")

    def report():
        calculate_costs(str(tmp_path))
        return json.loads((tmp_path / "cost_report.jsonl").read_text())

    result = report()
    summary = result["summary"]
    assert {"total_cost", "total_duration"} <= summary.keys()
    assert summary["proxy_requests"] == 2
    assert summary["proxy_attempt_spend"] == 10
    assert summary["cache_hit_rate"] == 0.4
    assert result["proxy_cost_summary"]["total_proxy_cost"] == 7
    critic.write_text(json.dumps(entry) + "\n{}\n")
    assert report()["summary"]["proxy_requests"] is None
    critic.write_text(
        json.dumps({"test_result": {"proxy_attempts": [{"state": "incomplete"}]}})
        + "\n"
    )
    assert report()["summary"]["proxy_attempt_spend"] is None


def test_retry_attribution_survives_resume(tmp_path):
    def entry(instance, retry=0, model="m", harness="default", critic=1):
        return {
            "instance_id": instance,
            "test_result": {
                "proxy_attempts": [
                    {
                        "state": "complete",
                        "run": "run1",
                        "instance": instance,
                        "harness": harness,
                        "critic_attempt": critic,
                        "retry": retry,
                        "spend": 3,
                        "requests": [
                            {
                                "model": model,
                                "provider": "test",
                                "input_tokens": 4,
                                "cache_read_tokens": 1,
                            }
                        ],
                    }
                ]
            },
        }

    def report(*rows):
        (tmp_path / "output.critic_attempt_1.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        calculate_costs(str(tmp_path))
        return json.loads((tmp_path / "cost_report.jsonl").read_text())["summary"]

    # A resumed writer may append a previous instance a second time.
    assert report(entry("a"), entry("a"))["proxy_attempt_spend"] is None
    assert report(entry("a", retry=1))["proxy_requests"] is None
    assert report(entry("a"), entry("b", model="other"))["proxy_requests"] is None
    assert report(entry("a"), entry("b", harness="other"))["proxy_requests"] is None
    assert report(entry("a"), entry("b"))["proxy_attempt_spend"] == 6
    second = tmp_path / "output.critic_attempt_2.jsonl"
    second.write_text(json.dumps(entry("a", critic=2)) + "\n")
    assert report(entry("a"))["proxy_requests"] == 2
    second.write_text("{")
    assert report(entry("a"))["proxy_requests"] is None
