"""Pure decision logic for the self-improving harness (notebook 01).

Everything here is side-effect free so it can be unit-tested without a
database or an LLM. The notebook supplies the SQL and model calls.
"""

from __future__ import annotations

import json
import re

_SKILL_TEMPLATE = """---
name: {name}
description: {description}
tools: {tools}
source_workflow: {source_workflow_id}
---

## When to use
{when_to_use}

## Steps
{steps_body}
"""


def render_skill_md(
    *,
    name: str,
    description: str,
    tools: list[str],
    when_to_use: str,
    steps_body: str,
    source_workflow_id: str,
) -> str:
    return _SKILL_TEMPLATE.format(
        name=name,
        description=description,
        tools=", ".join(tools),
        source_workflow_id=source_workflow_id,
        when_to_use=when_to_use.strip(),
        steps_body=steps_body.strip(),
    )


def parse_skill_md(text: str) -> dict:
    if not text.startswith("---\n"):
        raise ValueError("skill document missing frontmatter")
    closing = text.find("\n---\n", 4)
    if closing == -1:
        raise ValueError("skill document missing frontmatter close")
    front = text[4:closing]
    body = text[closing + 5:]

    meta: dict = {}
    for line in front.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    for required in ("name", "description", "tools", "source_workflow"):
        if required not in meta:
            raise ValueError(f"skill frontmatter missing {required!r}")
    meta["tools"] = [t.strip() for t in meta["tools"].split(",") if t.strip()]

    if "## Steps" not in body:
        raise ValueError("skill document missing '## Steps' section")
    when_part, steps_part = body.split("## Steps", 1)
    meta["when_to_use"] = when_part.replace("## When to use", "").strip()
    meta["steps_body"] = steps_part.strip()
    return meta


def truncate_result(value: str, max_chars: int = 300, keep: str | None = None) -> str:
    """Cut `value` to `max_chars`, noting how much was dropped.

    `keep` is a regex for identifiers a reader must not lose (e.g. finding ids):
    any match not wholly inside the kept head is listed in the marker, so a judge
    reading the short form still sees every record the full result returned.
    """
    value = str(value)
    if len(value) <= max_chars:
        return value
    head = value[:max_chars]
    note = f"truncated {len(value) - max_chars} chars"
    if keep is not None:
        elided = [m.group() for m in re.finditer(keep, value) if m.end() > max_chars]
        elided = [m for m in dict.fromkeys(elided) if m not in head]
        if elided:
            note += "; ids in the cut part: " + ", ".join(elided)
    return f"{head} ...[{note}]"


def trajectory_to_text(
    steps: list[dict], max_result_chars: int = 300, keep: str | None = None
) -> str:
    """Render a trajectory for a model to read. This is the one place results are
    truncated: trajectories store raw results, so rendering twice cannot compound."""
    lines = []
    for i, step in enumerate(steps, start=1):
        lines.append(f"Step {i}: {step['tool']}")
        lines.append(f"  args: {json.dumps(step['args'], default=str)}")
        lines.append(f"  result: {truncate_result(step['result'], max_result_chars, keep)}")
    return "\n".join(lines)


def merge_decision(
    distance: float, merge_below: float = 0.22, new_above: float = 0.40
) -> str:
    """Gray-band intent dedup: certain merges and certain news are decided by
    embedding distance alone; the band in between gets an LLM same-task check.

    merge_below=0.22 was calibrated on notebook 01's demo intents: a same-asset
    paraphrase sits at ~0.19 (auto-merge), while the nearest different-procedure
    task on the same asset sits at ~0.26 (still goes to the LLM)."""
    if distance < merge_below:
        return "merge"
    if distance <= new_above:
        return "ask"
    return "new"


def lifecycle_transition(
    status: str,
    verified_successes: int,
    failures: int,
    promote_at: int = 2,
    retire_failures: int = 2,
) -> str:
    """Skill lifecycle: provisional skills earn approval through verified,
    failure-free linked outcomes; accumulated failures retire any skill."""
    if status == "retired":
        return "retired"
    if failures >= retire_failures:
        return "retired"
    if status == "provisional" and verified_successes >= promote_at and failures == 0:
        return "approved"
    return status


def harvest_ready(
    occurrences: int,
    verified_successes: int,
    failures: int,
    min_occurrences: int = 3,
) -> bool:
    """Promote only what recurs AND verifiably works."""
    return (
        occurrences >= min_occurrences
        and verified_successes >= 2
        and verified_successes > failures
    )


def filter_by_distance(
    rows: list[dict], max_distance: float, key: str = "distance"
) -> list[dict]:
    return [r for r in rows if r[key] <= max_distance]
