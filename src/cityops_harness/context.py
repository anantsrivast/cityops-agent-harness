"""Pure decision logic for offloading large tool results (notebook 03 section 5).

Side-effect free: the notebook supplies the SQL and the LLM calls.

The review's critique of the original 8.2b is that offloading was judged by
"the bytes are recoverable", which says nothing about whether the model went
and got them. These helpers let the notebook assert the agent closed the loop:
the reference it was handed (`blob_reference`) is the one it fetched
(`parse_blob_references`). Compaction itself is the memory store's job now -
its running summary and context card - so no card logic lives here.
"""

from __future__ import annotations

import re
import secrets

BLOB_PREFIX = "/tool_out/blob/"
_REFERENCE_RE = re.compile(r"(?<!\w)harness://blob/([0-9a-f]{12})\b")


def offload_decision(result_chars: int, max_inline_chars: int = 2_000) -> str:
    """Large tool results go to a blob and come back as a reference."""
    return "offload" if result_chars >= max_inline_chars else "inline"


def new_blob_id() -> str:
    return secrets.token_hex(6)


def blob_reference(blob_id: str) -> str:
    """The one form the model ever sees - the parser accepts nothing else."""
    return f"harness://blob/{blob_id}"


def parse_blob_references(text: str) -> list[str]:
    """Blob ids the model named, in order, without duplicates.

    Used to prove the agent closed the loop itself: the id it fetched has to
    have come from the reference it was shown, not from anywhere else.
    """
    seen: list[str] = []
    for blob_id in _REFERENCE_RE.findall(text or ""):
        if blob_id not in seen:
            seen.append(blob_id)
    return seen


def blob_path(blob_id: str) -> str:
    return f"{BLOB_PREFIX}{blob_id}.json"


def is_offloaded_blob(path: str) -> bool:
    """Offloaded payloads are never promotion candidates.

    Today `/tool_out/` already falls outside notebook 02's `/inbox/` opt-in, so
    the exclusion is incidental. Naming it here makes it intentional: changing
    the opt-in prefix cannot silently start graduating tool dumps.
    """
    return path.startswith(BLOB_PREFIX)
