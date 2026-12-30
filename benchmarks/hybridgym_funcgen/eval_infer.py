#!/usr/bin/env python3
"""
Hybrid-Gym func_gen evaluation script.

Reads output.jsonl from run_infer.py and evaluates generated functions
using RepoST's eval_script tests. Each instance carries an eval_script
that compares the agent's implementation against the reference.

Usage:
    uv run hybridgym-funcgen-eval output.jsonl --run-id my_run
"""

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import textwrap
import uuid
from contextlib import contextmanager
from pathlib import Path

from benchmarks.utils.laminar import LaminarService
from benchmarks.utils.report_costs import generate_cost_report
from openhands.sdk import get_logger


logger = get_logger(__name__)

DOCKER_IMAGE = "yiqingxyq/repost:v0"


# ---------------------------------------------------------------------------
# Docker helpers
# ---------------------------------------------------------------------------


@contextmanager
def docker_container(image: str = DOCKER_IMAGE):
    """Start a persistent Docker container; clean up on exit."""
    container_id = None
    try:
        name = f"repost_eval_{uuid.uuid4().hex[:8]}"
        result = subprocess.run(
            ["docker", "run", "-d", "--name", name, image, "tail", "-f", "/dev/null"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to start container: {result.stderr}")
        container_id = result.stdout.strip()
        logger.info("Started container %s", name)
        yield container_id
    finally:
        if container_id:
            subprocess.run(
                ["docker", "stop", container_id], capture_output=True, timeout=30
            )
            subprocess.run(
                ["docker", "rm", container_id], capture_output=True, timeout=30
            )


def run_test_in_container(
    test_content: str, container_id: str, timeout: int = 60
) -> dict:
    test_file = f"/tmp/test_{uuid.uuid4().hex[:8]}.py"
    try:
        write = subprocess.run(
            [
                "docker",
                "exec",
                container_id,
                "bash",
                "-c",
                f"cat > {test_file} << 'EOFTEST'\n{test_content}\nEOFTEST",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if write.returncode != 0:
            return {"success": False, "error": f"write failed: {write.stderr}"}

        result = subprocess.run(
            ["docker", "exec", container_id, "python", test_file],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "success": result.returncode == 0,
            "output": result.stdout,
            "error": result.stderr,
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout"}
    finally:
        subprocess.run(
            ["docker", "exec", container_id, "rm", "-f", test_file],
            capture_output=True,
            timeout=10,
        )


# ---------------------------------------------------------------------------
# Test construction
# ---------------------------------------------------------------------------


_Function = ast.FunctionDef | ast.AsyncFunctionDef


def _find_reference(script: ast.Module, func_name: str) -> tuple[_Function, str]:
    """Find the definition the RepoST tests compare the candidate against."""
    owner, _, name = func_name.rpartition(".")
    methods: list[tuple[_Function, str]] = []
    # Some references are defined inside a module-level "with patch(...)".
    pending = list(script.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.With):
            pending.extend(node.body)
        if not owner and isinstance(node, _Function) and node.name == name:
            return node, ""
        if isinstance(node, ast.ClassDef) and (not owner or node.name == owner):
            for method in node.body:
                if isinstance(method, _Function) and method.name == name:
                    methods.append((method, node.name))

    # Some tasks use an unqualified name for a method on a mock class.
    if len(methods) == 1:
        return methods[0]
    raise ValueError(f"Cannot identify reference for {func_name}")


def _bind_method(
    candidate: _Function, reference: _Function, owner: str, new_name: str
) -> None:
    """Redirect accesses on the method's receiver, not on unrelated objects."""
    # run_infer extracts from the def line, omitting decorators.
    if not candidate.decorator_list:
        candidate.decorator_list = reference.decorator_list
    receivers = {owner, "__class__"}
    args = candidate.args.posonlyargs + candidate.args.args
    if args and not any(
        isinstance(d, ast.Name) and d.id == "staticmethod"
        for d in candidate.decorator_list
    ):
        receivers.add(args[0].arg)

    for statement in candidate.body:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Load)
                and node.attr == candidate.name
                and isinstance(node.value, ast.Name)
                and node.value.id in receivers
            ):
                node.attr = new_name
    candidate.name = new_name


def construct_test_file(
    generated_function: str, eval_script: str, func_name: str
) -> str:
    reference, owner = _find_reference(ast.parse(eval_script), func_name)
    # Source extracted from a class still has its original indentation. Parse it
    # in a suite so dedenting does not change multiline string contents.
    source = generated_function.strip("\n")
    if source.startswith((" ", "\t")):
        tree = ast.parse("if True:\n" + source)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.If):
            raise ValueError("Expected one indented definition")
        body = tree.body[0].body
    else:
        body = ast.parse(source).body
    if (
        len(body) != 1
        or not isinstance(body[0], _Function)
        or body[0].name != reference.name
    ):
        raise ValueError(f"Expected a single definition of {reference.name}")

    candidate = body[0]
    new_name = f"{candidate.name}_new_implementation"
    if owner:
        _bind_method(candidate, reference, owner, new_name)
        implementation = ast.unparse(candidate)
    else:
        # A closure keeps recursive calls and aliases bound to the candidate.
        # Python handles local shadowing without rewriting names in nested scopes.
        factory = f"_build_{new_name}"
        implementation = (
            f"def {factory}():\n"
            f"{textwrap.indent(ast.unparse(candidate), '    ')}\n"
            f"    return {candidate.name}\n"
            f"{new_name} = {factory}()\n"
            f"del {factory}"
        )

    # Keep the reference and tests intact, including imports and helper definitions.
    lines = eval_script.splitlines(keepends=True)
    prefix = lines[reference.lineno - 1][: reference.col_offset]
    implementation = textwrap.indent(implementation, prefix)
    lines.insert(reference.end_lineno or reference.lineno, f"\n{implementation}\n\n")
    return "".join(lines)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_instance(
    entry: dict, container_id: str | None = None, timeout: int = 60
) -> dict:
    instance_id = entry.get("instance_id", "unknown")
    test_result = entry.get("test_result", {})
    instance = entry.get("instance", {})

    gen_func = test_result.get("generated_function", "")
    eval_script = instance.get("eval_script", "")
    func_name = instance.get("func_name", "")

    if not gen_func or not eval_script or not func_name:
        reason = (
            "no_generated_function"
            if not gen_func
            else ("no_eval_script" if not eval_script else "no_func_name")
        )
        return {"instance_id": instance_id, "success": False, "reason": reason}

    try:
        test_content = construct_test_file(gen_func, eval_script, func_name)
    except (SyntaxError, ValueError, RecursionError):
        return {"instance_id": instance_id, "success": False, "reason": "test_failed"}

    # A clean process exit alone does not mean that the comparisons finished.
    marker = uuid.uuid4().hex
    test_content += f"\nimport builtins\nbuiltins.print({marker!r}, flush=True)\n"

    if container_id:
        result = run_test_in_container(test_content, container_id, timeout)
    else:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", encoding="utf-8", delete=False
        ) as f:
            f.write(test_content)
            tmp = f.name
        try:
            r = subprocess.run(
                [sys.executable, tmp], capture_output=True, text=True, timeout=timeout
            )
            result = {
                "success": r.returncode == 0,
                "output": r.stdout,
                "error": r.stderr,
            }
        except subprocess.TimeoutExpired:
            result = {"success": False, "error": "timeout"}
        finally:
            Path(tmp).unlink(missing_ok=True)

    success = result["success"] and result["output"].rstrip().endswith(marker)
    return {
        "instance_id": instance_id,
        "success": success,
        "reason": "passed" if success else "test_failed",
    }


def generate_report(input_file: str, output_file: str, use_docker: bool) -> None:
    entries = []
    with open(input_file) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    results: list[dict] = []
    resolved_ids: list[str] = []
    unresolved_ids: list[str] = []
    error_ids: list[str] = []

    def run_evals(cid=None):
        for entry in entries:
            iid = entry.get("instance_id", "")
            if entry.get("error"):
                error_ids.append(iid)
                continue
            r = evaluate_instance(entry, container_id=cid)
            results.append(r)
            if r["success"]:
                resolved_ids.append(iid)
            else:
                unresolved_ids.append(iid)

    if use_docker:
        with docker_container() as cid:
            run_evals(cid)
    else:
        run_evals()

    submitted_ids = resolved_ids + unresolved_ids + error_ids
    report = {
        "schema_version": 2,
        "total_instances": len(submitted_ids),
        "submitted_instances": len(submitted_ids),
        "resolved_instances": len(resolved_ids),
        "resolved_ids": resolved_ids,
        "unresolved_instances": len(unresolved_ids),
        "unresolved_ids": unresolved_ids,
        "error_instances": len(error_ids),
        "error_ids": error_ids,
    }

    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)

    total = len(resolved_ids) + len(unresolved_ids)
    logger.info("=== Evaluation Results ===")
    logger.info("Total evaluated: %d", total)
    logger.info(
        "Passed: %d/%d (%.1f%%)",
        len(resolved_ids),
        total,
        100 * len(resolved_ids) / max(total, 1),
    )
    logger.info("Errors: %d", len(error_ids))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Hybrid-Gym func_gen outputs",
    )
    parser.add_argument("input_file", help="Path to output.jsonl from inference")
    parser.add_argument("--run-id", required=True, help="Unique run identifier")
    parser.add_argument(
        "--no-docker", action="store_true", help="Run tests without Docker"
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error("Input file does not exist: %s", input_path)
        sys.exit(1)

    report_path = input_path.with_suffix(".report.json")

    try:
        generate_report(
            str(input_path), str(report_path), use_docker=not args.no_docker
        )
        LaminarService.get().update_evaluation_scores(str(input_path), str(report_path))
        generate_cost_report(str(input_path))
        logger.info("Report saved to: %s", report_path)
        print(json.dumps({"report_json": str(report_path)}))
    except Exception as e:
        logger.error("Evaluation failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
