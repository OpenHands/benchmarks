"""Public skills are observed at load time, not guessed during aggregation."""

import json
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from benchmarks.utils.agent_context import capture_public_skills, create_agent_context
from benchmarks.utils.evaluation import Evaluation
from benchmarks.utils.iterative import aggregate_results
from benchmarks.utils.models import (
    EvalInstance,
    EvalMetadata,
    EvalOutput,
    PublicSkillSet,
)
from openhands.sdk import LLM
from openhands.sdk.critic import PassCritic
from openhands.sdk.skills import skill as sdk_skills
from openhands.sdk.skills.skill import Skill


def test_local_marketplace_and_cached_load(tmp_path: Path, monkeypatch):
    """Exercise the SDK parser and cache without contacting GitHub."""
    for name in ("zulu", "alpha", "other"):
        folder = tmp_path / "skills" / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Test skill\n---\nBody\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(sdk_skills, "_PUBLIC_SKILLS_CACHE", {})
    monkeypatch.setattr(sdk_skills, "get_skills_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(sdk_skills, "is_skills_repo_pinned", lambda path: True)
    monkeypatch.setattr(
        sdk_skills, "load_marketplace_skill_names", lambda *args: {"zulu", "alpha"}
    )
    observed: list[PublicSkillSet] = []
    with (
        patch.object(
            sdk_skills, "update_skills_repository", return_value=tmp_path
        ) as fetch,
        capture_public_skills(observed),
    ):
        context = create_agent_context()
        assert context and sorted(s.name for s in context.skills) == ["alpha", "zulu"]
        assert create_agent_context() is not None
    fetch.assert_called_once()
    assert [s.names for s in observed] == [("alpha", "zulu")]


def test_unordered_loader_does_not_change_fingerprint_or_reorder_agent():
    a = Skill(name="alpha", content="a")
    b = Skill(name="beta", content="b")
    observed: list[PublicSkillSet] = []
    with (
        patch(
            "benchmarks.utils.agent_context.load_public_skills",
            side_effect=[[b, a], [a, b]],
        ),
        capture_public_skills(observed),
    ):
        context = create_agent_context()
        assert context and context.skills == [b, a]
        create_agent_context()
    assert len(observed) == 1


def test_capture_tracks_content_without_serializing_source_or_body():
    first = Skill(name="git", content="private body", source="/machine/a")
    second = first.model_copy(update={"source": "/machine/b"})
    changed = first.model_copy(update={"content": "updated body"})
    observed: list[PublicSkillSet] = []
    pin = "a" * 40
    with (
        patch("benchmarks.utils.agent_context.PUBLIC_SKILLS_REF", pin),
        patch(
            "benchmarks.utils.agent_context.load_public_skills",
            side_effect=[[first], [second], [changed], []],
        ) as load,
        capture_public_skills(observed),
    ):
        for expected in (first, second, changed):
            context = create_agent_context()
            assert context is not None and context.skills == [expected]
        assert create_agent_context() is None

    assert load.call_count == 4
    assert all(call.kwargs == {"ref": pin} for call in load.call_args_list)
    assert [s.names for s in observed] == [("git",), ("git",), ()]
    assert all(s.extensions_ref == pin for s in observed)
    assert observed[0].content_sha256 != observed[1].content_sha256
    assert "private body" not in observed[0].model_dump_json()
    assert "/machine" not in observed[0].model_dump_json()


def test_nested_capture_resets_after_an_exception():
    outer: list[PublicSkillSet] = []
    inner: list[PublicSkillSet] = []
    with patch(
        "benchmarks.utils.agent_context.load_public_skills",
        side_effect=[[], [Skill(name="docs", content="docs")], []],
    ):
        with capture_public_skills(outer):
            with pytest.raises(RuntimeError), capture_public_skills(inner):
                create_agent_context()
                raise RuntimeError("aborted")
            create_agent_context()
        create_agent_context()
    assert [s.names for s in outer] == [("docs",)]
    assert [s.names for s in inner] == [()]


def test_parallel_workers_and_resume(tmp_path: Path):
    barrier = threading.Barrier(2, timeout=10)
    worker = threading.local()

    def load(*, ref: str) -> list[Skill]:
        barrier.wait()
        if worker.name == "empty":
            return []
        return [Skill(name=worker.name, content="test")]

    class SkillEvaluation(Evaluation):
        def prepare_instances(self):
            return [
                EvalInstance(id=name, data={}) for name in ("docs", "empty", "skip")
            ]

        def prepare_workspace(self, instance, resource_factor=1, forward_env=None):
            raise AssertionError("unused")

        def evaluate_instance(self, instance, workspace):
            raise AssertionError("unused")

        def _process_one_sync(self, instance, *args, **kwargs):
            worker.name = instance.id
            if instance.id != "skip":
                create_agent_context()
            if instance.id == "empty":
                raise RuntimeError("failure after loading")
            return instance, EvalOutput(
                instance_id=instance.id, test_result={}, metadata=self.metadata
            )

    evaluator = SkillEvaluation(
        metadata=EvalMetadata(
            llm=LLM(model="test-model"),
            dataset="test",
            max_iterations=1,
            eval_output_dir=str(tmp_path),
            critic=PassCritic(),
        ),
        num_workers=2,
    )
    # This row came from a prior invocation. It is skipped by the workers
    # but its original skill set must contribute to the run-level summary.
    previous = PublicSkillSet(
        extensions_ref="v1", names=("old",), content_sha256="b" * 64
    )
    previous_metadata = evaluator.metadata.model_copy(
        update={"public_skill_sets": [previous]}
    )
    carried = EvalOutput(
        instance_id="prior", test_result={}, metadata=previous_metadata
    )
    attempts = tmp_path / "output.critic_attempt_1.jsonl"
    attempts.write_text(carried.model_dump_json() + "\n", encoding="utf-8")
    with (
        patch("benchmarks.utils.evaluation.LaminarService") as service,
        patch(
            "benchmarks.utils.agent_context.load_public_skills", side_effect=load
        ) as loader,
    ):
        service.get.return_value = Mock(
            create_evaluation=Mock(return_value=None),
            create_evaluation_datapoint=Mock(return_value=None),
        )
        evaluator.run()
    assert loader.call_count == 2
    rows = {
        row["instance_id"]: row
        for row in map(json.loads, attempts.read_text(encoding="utf-8").splitlines())
    }
    assert rows["docs"]["metadata"]["public_skill_sets"][0]["names"] == ["docs"]
    assert rows["empty"]["error"]
    assert rows["empty"]["metadata"]["public_skill_sets"][0]["names"] == []
    assert "public_skill_sets" not in rows["skip"]["metadata"]
    summary = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert sorted(s["names"] for s in summary["public_skill_sets"]) == [
        [],
        ["docs"],
        ["old"],
    ]
    final_rows = {
        row["instance_id"]: row
        for row in map(
            json.loads,
            (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    assert set(final_rows) == {"prior", "docs", "skip"}
    assert final_rows["prior"]["metadata"]["public_skill_sets"] == [
        previous.model_dump(mode="json")
    ]


def test_unregistered_history_and_legacy_rows_are_preserved(tmp_path: Path):
    snapshot = PublicSkillSet(
        extensions_ref="main", names=("docs",), content_sha256="c" * 64
    )
    raw = {
        "instance_id": "unknown-plugin",
        "test_result": {},
        "history": [{"kind": "unknown"}],
        "metadata": {"public_skill_sets": [snapshot.model_dump(mode="json")]},
    }
    legacy = {"instance_id": "legacy", "test_result": {}}
    (tmp_path / "output.critic_attempt_1.jsonl").write_text(
        json.dumps(raw) + "\n" + json.dumps(legacy) + "\n", encoding="utf-8"
    )
    assert aggregate_results(str(tmp_path), 1, PassCritic()) == [snapshot]
    records = (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 2
    assert raw in [json.loads(line) for line in records]
