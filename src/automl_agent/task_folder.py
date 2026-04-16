"""Task folder loader — reads user-provided task material.

A task folder contains:
- PROBLEM.md: Problem description (markdown)
- datamodule.py: DataModule implementation (filled by user, or template)
- lightning_module.py: LightningModule template (modified by agent)
- train.py: Training entry point
- (optional) user_hints.txt: Initial hints for the agent
- (optional) data/, models/, etc.: Additional files

The orchestrator copies the task folder into the task_repo at init.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class TaskFolder:
    """Loads and validates a user-provided task folder."""

    REQUIRED_FILES = [
        "PROBLEM.md",  # Problem description
        "datamodule.py",  # DataModule (black box for agent)
        "lightning_module.py",  # LightningModule (agent's playground)
        "train.py",  # Training entry point
    ]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def validate(self) -> list[str]:
        """Check that all required files exist.

        Returns:
            List of missing file names (empty if all present).
        """
        missing = []
        for filename in self.REQUIRED_FILES:
            if not (self.path / filename).exists():
                missing.append(filename)
        return missing

    def read_problem(self) -> str:
        """Read the PROBLEM.md file content."""
        problem_path = self.path / "PROBLEM.md"
        if not problem_path.exists():
            raise FileNotFoundError(f"PROBLEM.md not found in {self.path}")
        return problem_path.read_text()

    def read_user_hints(self) -> str | None:
        """Read optional user hints from user_hints.txt or similar."""
        for filename in ["user_hints.txt", "HINTS.md", "hints.txt"]:
            path = self.path / filename
            if path.exists():
                return path.read_text()
        return None

    def copy_to(self, dest: str | Path) -> None:
        """Copy the entire task folder to a destination (the task_repo).

        The destination should already be initialized as a git repo.
        If source and dest are the same, skip (user already placed files there).
        """
        dest_path = Path(dest)
        src_resolved = self.path.resolve()
        dest_resolved = dest_path.resolve()

        if src_resolved == dest_resolved:
            logger.info(f"[TaskFolder] Source and dest are the same ({dest_path}), skipping copy")
            return

        dest_path.mkdir(parents=True, exist_ok=True)

        for filename in self.REQUIRED_FILES:
            src = self.path / filename
            if src.exists():
                shutil.copy2(src, dest_path / filename)
                logger.info(f"[TaskFolder] Copied {filename} → {dest_path / filename}")

        # Copy any additional files (data/, models/, etc.)
        for item in self.path.iterdir():
            if item.name not in self.REQUIRED_FILES and item.name != "user_hints.txt" and item.name != "HINTS.md":
                dest_item = dest_path / item.name
                if item.is_dir():
                    if dest_item.exists():
                        shutil.rmtree(dest_item)
                    shutil.copytree(item, dest_item)
                else:
                    shutil.copy2(item, dest_item)

        logger.info(f"[TaskFolder] Copied task folder to {dest_path}")
