"""Branch failures in ProgramBench evaluation reports."""

import json
from pathlib import Path

import pytest

from benchmarks.programbench.eval_infer import aggregate_eval_results


@pytest.mark.parametrize(
    "error_code", ["no_expected_test_list", "container_start_failed"]
)
def test_failed_test_branch_is_an_error(tmp_path: Path, error_code: str) -> None:
    instance = "branch__b.000"
    folder = tmp_path / instance
    folder.mkdir()
    results = [{"name": "t1", "branch": "a", "status": "passed", "extra": {}}]
    if error_code == "container_start_failed":
        # Only branches with a known test list get a not_run entry.
        results.append({"name": "t2", "branch": "b", "status": "not_run", "extra": {}})
    payload = {
        "test_results": results,
        "error_code": None,
        "test_branch_errors": {"b": [{"error_code": error_code, "error_details": ""}]},
    }
    (folder / f"{instance}.eval.json").write_text(json.dumps(payload))

    report = aggregate_eval_results(tmp_path, [instance])

    assert report["error_ids"] == [instance]
    assert report["unresolved_ids"] == [instance]
    assert report["resolved_ids"] == []
