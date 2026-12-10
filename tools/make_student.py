"""Generate learner (*_todo.ipynb) notebooks from authored *_complete.ipynb files.

The complete notebook is the single source of truth; solution code is wrapped in
comment markers and replaced by a placeholder here, so the two can never drift.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MARKER_START = "# TODO-SOLUTION-START"
MARKER_END = "# TODO-SOLUTION-END"
PLACEHOLDER = "#   ... your code here ..."
# A block whose only body is a comment is an IndentationError, so every stripped
# solution leaves a no-op statement behind; the learner replaces it.
STUB = "pass"

# Notebooks whose learner version also gets a collapsed, copy-pasteable solution
# cell directly under each TODO cell.
WITH_SOLUTION_CELLS = {"01_self_improving_copilot"}
SOLUTION_HEADER = (
    "# ✅ SOLUTION - the completed version of the cell above. Copy the\n"
    "# TODO-SOLUTION blocks into it, or replace that cell with this one.\n"
)


def strip_solutions(source: str) -> str:
    out: list[str] = []
    in_block = False
    for line in source.splitlines(keepends=True):
        stripped = line.strip()
        if stripped == MARKER_START:
            in_block = True
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}{PLACEHOLDER}\n")
            out.append(f"{indent}{STUB}\n")
        elif stripped == MARKER_END:
            in_block = False
        elif not in_block:
            out.append(line)
    if in_block:
        raise ValueError("unclosed TODO-SOLUTION-START: missing TODO-SOLUTION-END marker")
    return "".join(out)


def solution_cell(cell: dict, source: str) -> dict:
    """A code cell holding the full solution, with its input collapsed by default."""
    sol = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {
            "jupyter": {"source_hidden": True},
            "tags": ["solution"],
        },
        "outputs": [],
        "source": (SOLUTION_HEADER + source).splitlines(keepends=True),
    }
    if "id" in cell:
        sol["id"] = f"{cell['id']}-solution"
    return sol


def to_student(nb: dict, solution_cells: bool = False) -> dict:
    student = json.loads(json.dumps(nb))  # deep copy
    cells: list[dict] = []
    for cell in student["cells"]:
        cells.append(cell)
        if cell.get("cell_type") != "code":
            continue
        original = "".join(cell["source"])
        cell["source"] = strip_solutions(original).splitlines(keepends=True)
        cell["outputs"] = []
        cell["execution_count"] = None
        if solution_cells and MARKER_START in original:
            cells.append(solution_cell(cell, original))
    student["cells"] = cells
    return student


def main(notebooks_dir: str) -> None:
    directory = Path(notebooks_dir)
    for complete in sorted(directory.glob("*_complete.ipynb")):
        student_path = complete.with_name(
            complete.name.replace("_complete.ipynb", "_todo.ipynb")
        )
        nb = json.loads(complete.read_text())
        stem = complete.name.removesuffix("_complete.ipynb")
        student = to_student(nb, solution_cells=stem in WITH_SOLUTION_CELLS)
        student_path.write_text(json.dumps(student, indent=1))
        print(f"{complete.name} -> {student_path.name}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "notebooks")
