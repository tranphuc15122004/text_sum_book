from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_context_evaluation_cli_help_runs_from_repository_root() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/evaluate_pyramid_context.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "context-retrieval checks" in result.stdout
    assert "--dry-run" in result.stdout
    assert "--merge-fan-in-sizes" in result.stdout
    assert "--protected-reference-counts" in result.stdout
    assert "--requirement-counts" in result.stdout
