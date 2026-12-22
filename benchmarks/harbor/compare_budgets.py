"""Compare two Harbor runs at several observed completion-token budgets.

Run from the repo root, passing the two raw harbor_output directories:

    python -m benchmarks.harbor.compare_budgets --pair base/harbor_output \
        new/harbor_output --budget 4096 --budget 8192

Repeat --pair for independent repetitions. Use matching models, tokenizers,
tasks and environments. A pass counts only when it finished within budget.
This post-hoc diagnostic does not simulate interrupting the agent at a cap.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from benchmarks.utils.harbor import find_harbor_trial_result_files


@dataclass(frozen=True)
class Trial:
    passed: bool | None
    tokens: int | None

    def outcome(self, cap: int) -> str:
        if self.passed is False:
            return "failed"
        if self.passed is None or self.tokens is None:
            return "unknown"
        return "pass" if self.tokens <= cap else "over_budget"


def load_trials(root: Path) -> dict[tuple[str, str], Trial]:
    trials: dict[tuple[str, str], Trial] = {}
    for path in find_harbor_trial_result_files(root):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("step_results"):
            raise ValueError(f"{path}: expected a single-step trial")
        name, checksum = data.get("task_name"), data.get("task_checksum")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(checksum, str)
            or not checksum.strip()
        ):
            raise ValueError(f"{path}: missing task name or checksum")
        key = name, checksum
        if key in trials:
            raise ValueError(
                f"{path}: duplicate trial for {name}. Use one attempt per pair."
            )
        agent = data.get("agent_result")
        verifier = data.get("verifier_result")
        if agent is not None and not isinstance(agent, dict):
            raise ValueError(f"{path}: invalid agent result")
        if verifier is not None and not isinstance(verifier, dict):
            raise ValueError(f"{path}: invalid verifier result")
        rewards = (verifier or {}).get("rewards")
        if rewards is not None and not isinstance(rewards, dict):
            raise ValueError(f"{path}: invalid rewards")
        reward = (rewards or {}).get("reward")
        tokens = (agent or {}).get("n_output_tokens")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError(f"{path}: invalid output token count")
        # Match Harbor conversion: verifier evidence survives a late timeout.
        if reward is None:
            passed = False if data.get("exception_info") else None
        elif type(reward) in (int, float) and math.isfinite(reward):
            passed = reward > 0
        else:
            raise ValueError(f"{path}: invalid primary reward")
        trials[key] = Trial(passed, tokens)
    if not trials:
        raise ValueError(f"No Harbor trial files under {root}")
    return trials


def compare(
    pairs: list[tuple[Path, Path]], budgets: list[int]
) -> list[dict[str, object]]:
    if not pairs or not budgets or min(budgets) < 1:
        raise ValueError("Provide pairs and positive budgets")
    runs = [(load_trials(left), load_trials(right)) for left, right in pairs]
    results: list[dict[str, object]] = []
    for cap in sorted(set(budgets)):
        counts = {"win": 0, "loss": 0, "tie": 0, "unpaired": 0}
        cases = []
        for index, (base, candidate) in enumerate(runs, 1):
            for key in sorted(base.keys() | candidate.keys()):
                left = base[key].outcome(cap) if key in base else "missing"
                right = candidate[key].outcome(cap) if key in candidate else "missing"
                if {left, right} & {"missing", "unknown"}:
                    status = "unpaired"
                elif (left == "pass") == (right == "pass"):
                    status = "tie"
                else:
                    status = "win" if right == "pass" else "loss"
                counts[status] += 1
                cases.append(
                    {
                        "pair": index,
                        "task": key[0],
                        "checksum": key[1],
                        "baseline": left,
                        "candidate": right,
                        "change": status,
                    }
                )
        results.append(
            {
                "budget": cap,
                **counts,
                "net_wins": counts["win"] - counts["loss"],
                "cases": cases,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--pair",
        action="append",
        nargs=2,
        type=Path,
        metavar=("BASE", "CANDIDATE"),
        required=True,
    )
    parser.add_argument("--budget", action="append", type=int, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.pair, args.budget), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
