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
    def attempt(spend):
        return {
            "state": "complete",
            "spend": spend,
            "requests": [{"input_tokens": 10, "cache_read_tokens": 4}],
        }

    entry = {
        "test_result": {"proxy_cost": 7, "proxy_attempts": [attempt(3), attempt(7)]}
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
