import json
from pathlib import Path

import pytest

from benchmarks.harbor.compare_budgets import compare, load_trials, main


def trial(
    root: Path,
    name: str,
    tokens: int | None,
    reward: float | None,
    checksum: str = "v1",
    attempt: str = "job",
) -> None:
    path = root / attempt / name
    path.mkdir(parents=True)
    data = {
        "task_name": name,
        "task_checksum": checksum,
        "agent_result": {"n_output_tokens": tokens},
        "verifier_result": {"rewards": {"reward": reward}},
    }
    (path / "result.json").write_text(json.dumps(data))


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = tmp_path / "before", tmp_path / "after"
    trial(a, "x", 10, 1)
    trial(a, "y", 4, 0)
    trial(b, "y", 10, 1)
    trial(b, "x", 11, 1)
    monkeypatch.setattr(
        "sys.argv",
        ["compare", "--pair", str(a), str(b), "--budget", "11", "--budget", "10"],
    )
    main()
    first, second = json.loads(capsys.readouterr().out)
    assert (first["win"], first["loss"]) == (1, 1)
    assert second["net_wins"] == 1
    assert first["cases"][0]["candidate"] == "over_budget"


def test_incomplete_data_and_changed_tasks(tmp_path: Path) -> None:
    a, b = tmp_path / "before", tmp_path / "after"
    trial(a, "x", None, 1)
    trial(b, "x", 0, 1)
    trial(a, "y", 3, 1)
    trial(b, "y", 3, 1, "v2")
    trial(b, "z", 1, None)
    assert compare([(a, b)], [1])[0]["unpaired"] == 4


def test_repetitions_and_duplicates(tmp_path: Path) -> None:
    a, b = tmp_path / "before", tmp_path / "after"
    trial(a, "x", None, 0)
    trial(b, "x", 1, 1)
    assert compare([(a, b), (b, a)], [1])[0]["net_wins"] == 0
    trial(a, "x", 5, 1, attempt="retry")
    with pytest.raises(ValueError, match="duplicate"):
        load_trials(a)


def test_reward_precedes_timeout(tmp_path: Path) -> None:
    for name, reward in [("before", None), ("after", 1)]:
        trial(tmp_path, name, 1, reward)
        path = tmp_path / "job" / name / "result.json"
        data = json.loads(path.read_text())
        data["exception_info"] = {"exception_type": "AgentTimeoutError"}
        path.write_text(json.dumps(data))
    runs = load_trials(tmp_path)
    assert runs["before", "v1"].outcome(1) == "failed"
    assert runs["after", "v1"].outcome(1) == "pass"


@pytest.mark.parametrize("tokens", [-1, True, 1.5])
def test_invalid_usage(tmp_path: Path, tokens: int) -> None:
    trial(tmp_path, "x", tokens, 1)
    with pytest.raises(ValueError, match="token count"):
        load_trials(tmp_path)
