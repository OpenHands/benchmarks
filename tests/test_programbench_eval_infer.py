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
    assert report["almost_resolved_ids"] == []


@pytest.mark.parametrize("branch_failed", [False, True])
def test_almost_resolved_requires_clean_branches(
    tmp_path: Path, branch_failed: bool
) -> None:
    instance = "branch__b.000"
    folder = tmp_path / instance
    folder.mkdir()
    results = [
        {"name": f"t{i}", "branch": "a", "status": "passed", "extra": {}}
        for i in range(19)
    ]
    results.append(
        {
            "name": "t19",
            "branch": "b",
            "status": "not_run" if branch_failed else "failed",
            "extra": {},
        }
    )
    errors = {"b": [{"error_code": "container_start_failed", "error_details": ""}]}
    payload = {
        "test_results": results,
        "error_code": None,
        "test_branch_errors": errors if branch_failed else {},
    }
    (folder / f"{instance}.eval.json").write_text(json.dumps(payload))

    report = aggregate_eval_results(tmp_path, [instance])

    assert report["unresolved_ids"] == [instance]
    assert report["resolved_ids"] == []
    assert report["error_ids"] == ([instance] if branch_failed else [])
    assert report["almost_resolved_ids"] == ([] if branch_failed else [instance])


def test_empty_branch_errors_allows_resolution(tmp_path: Path) -> None:
    instance = "branch__a.000"
    folder = tmp_path / instance
    folder.mkdir()
    payload = {
        "test_results": [
            {"name": "t1", "branch": "a", "status": "passed", "extra": {}}
        ],
        "error_code": None,
        "test_branch_errors": {},
    }
    (folder / f"{instance}.eval.json").write_text(json.dumps(payload))

    report = aggregate_eval_results(tmp_path, [instance])

    assert report["resolved_ids"] == [instance]
    assert report["unresolved_ids"] == []
    assert report["almost_resolved_ids"] == []
    assert report["error_ids"] == []
