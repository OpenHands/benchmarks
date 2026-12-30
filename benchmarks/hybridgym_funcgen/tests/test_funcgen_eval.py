"""Regression tests for the HybridGym function generation grader."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.hybridgym_funcgen import eval_infer


SCRIPT = """\
def f(n):
    return n

assert f(4) == f_new_implementation(4)
"""


def _entry(code: str, script: str = SCRIPT, name: str = "f") -> dict:
    return {
        "instance_id": "case",
        "instance": {"func_name": name, "eval_script": script},
        "test_result": {"generated_function": code},
    }


@pytest.mark.parametrize(
    ("body", "success"),
    [
        ("return f(n)", False),
        ("recur = f; return recur(n)", False),
        ("return 1 + f(n - 1) if n else 7", False),
        ("return 1 + f(n - 1) if n else 0", True),
        ("return (lambda f: f(n))(lambda x: x)", True),
        ("print('f(n)', end=''); return n", True),
        ("raise SystemExit(0)", False),
        ("import os; os._exit(0)", False),
    ],
)
def test_function(body: str, success: bool) -> None:
    result = eval_infer.evaluate_instance(_entry(f"def f(n):\n    {body}"))
    assert result["success"] is success


@pytest.mark.parametrize(
    ("decorator", "args", "call"),
    [
        ("", "self, n", "self.f"),
        ("@classmethod", "cls, n", "cls.f"),
        ("@staticmethod", "n", "Counter.f"),
    ],
)
@pytest.mark.parametrize("base", [0, 7])
def test_method_recursion(decorator: str, args: str, call: str, base: int) -> None:
    script = f"""
class Other:
    def f(self, n):
        return n

class Counter:
    {decorator}
    def f({args}):
        return n

assert Counter().f(4) == Counter().f_new_implementation(4)
assert not hasattr(Other, "f_new_implementation")
"""
    code = f"""    def f({args}):
        recur = {call}
        return 1 + recur(n - 1) if n else {base}
"""
    result = eval_infer.evaluate_instance(_entry(code, script, "Counter.f"))
    assert result["success"] is (base == 0)


def test_method_preserves_other_receivers_and_string_literals() -> None:
    script = """
class Helper:
    def f(self):
        return "self.f()"

class Target:
    def f(self):
        return True

assert Target().f() == Target().f_new_implementation()
"""
    code = """def f(self):
    other = Helper()
    return other.f() == "self.f()"
"""
    assert eval_infer.evaluate_instance(_entry(code, script, "Target.f"))["success"]
    assert not eval_infer.evaluate_instance(_entry(code, script))["success"]


def test_unqualified_method_on_a_mock_class() -> None:
    # RepoST also uses unqualified targets when the class is a test double.
    script = """
class Target:
    def f(self):
        return 4

assert Target().f() == Target().f_new_implementation()
"""
    code = "    def f(self): return 4"
    assert eval_infer.evaluate_instance(_entry(code, script))["success"]


def test_async_function_with_helper_defined_before_reference() -> None:
    script = """
import asyncio
from contextlib import nullcontext

Number = int
with nullcontext():
    async def f(n: Number):
        return n

assert asyncio.run(f(3)) == asyncio.run(f_new_implementation(3))
"""
    code = """async def f(n: Number):
    return 1 + await f(n - 1) if n else 0
"""
    assert eval_infer.evaluate_instance(_entry(code, script))["success"]


@pytest.mark.parametrize(
    ("body", "success"),
    [
        ("return n", True),
        ("import os; os._exit(0)", False),
        ("return 0", False),
    ],
)
def test_container_verdict(
    monkeypatch: pytest.MonkeyPatch, body: str, success: bool
) -> None:
    def run_script(test_content: str, container_id: str, timeout: int) -> dict:
        assert container_id == "container"
        proc = subprocess.run(
            [sys.executable, "-c", test_content],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {"success": proc.returncode == 0, "output": proc.stdout}

    monkeypatch.setattr(eval_infer, "run_test_in_container", run_script)
    result = eval_infer.evaluate_instance(
        _entry(f"def f(n): {body}"), container_id="container"
    )
    assert result["success"] is success


def test_container_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        eval_infer,
        "run_test_in_container",
        lambda *_: {"success": False, "error": "timeout"},
    )
    result = eval_infer.evaluate_instance(_entry("def f(n): return n"), "container")
    assert result["reason"] == "test_failed"


def test_report_continues_after_invalid_solutions(tmp_path: Path) -> None:
    inputs = tmp_path / "output.jsonl"
    output = tmp_path / "report.json"
    cases = {
        "malformed": "def f(:",
        "wrong_name": "def g(n): return n",
        "recursion": "def f(n): return f(n)",
        "early_exit": "def f(n): raise SystemExit(0)",
        "valid": "def f(n): return n",
    }
    with inputs.open("w") as stream:
        for instance_id, code in cases.items():
            entry = {**_entry(code), "instance_id": instance_id}
            print(json.dumps(entry), file=stream)

    eval_infer.generate_report(str(inputs), str(output), use_docker=False)

    report = json.loads(output.read_text())
    assert report["total_instances"] == len(cases)
    assert report["resolved_ids"] == ["valid"]
    assert report["unresolved_ids"] == list(cases)[:-1]
    assert report["error_instances"] == 0
