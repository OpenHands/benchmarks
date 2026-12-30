"""Utilities for agent context and skills management."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from benchmarks.utils.models import PublicSkillSet
from openhands.sdk.context import AgentContext
from openhands.sdk.skills.skill import PUBLIC_SKILLS_REF, Skill, load_public_skills


_observations: ContextVar[list[PublicSkillSet] | None] = ContextVar(
    "public_skill_observations", default=None
)


@contextmanager
def capture_public_skills(observations: list[PublicSkillSet]) -> Iterator[None]:
    """Scope observations to one worker, including its runtime retries."""
    token = _observations.set(observations)
    try:
        yield
    finally:
        _observations.reset(token)


def _snapshot(skills: list[Skill]) -> PublicSkillSet:
    # The SDK may return a cached set. Reading HEAD from its shared checkout
    # could attribute those skills to a different revision. Fingerprint the
    # actual definitions instead, omitting machine-specific paths.
    # The marketplace enumerates names from a set. Normalize its order only
    # for comparison, never in the context passed to the agent.
    ordered = sorted(skills, key=lambda skill: skill.name)
    definitions = [
        skill.model_dump(
            mode="json",
            include={
                "name",
                "description",
                "content",
                "trigger",
                "is_agentskills_format",
            },
        )
        for skill in ordered
    ]
    payload = json.dumps(definitions, sort_keys=True, separators=(",", ":"))
    return PublicSkillSet(
        extensions_ref=PUBLIC_SKILLS_REF,
        names=tuple(skill.name for skill in ordered),
        content_sha256=hashlib.sha256(payload.encode()).hexdigest(),
    )


def create_agent_context() -> AgentContext | None:
    """Load public skills and create agent context.

    Respects EXTENSIONS_REF environment variable when loading skills.
    """
    skills = load_public_skills(ref=PUBLIC_SKILLS_REF)
    observations = _observations.get()
    if observations is not None:
        snapshot = _snapshot(skills)
        if snapshot not in observations:
            observations.append(snapshot)
    return AgentContext(skills=skills) if skills else None
