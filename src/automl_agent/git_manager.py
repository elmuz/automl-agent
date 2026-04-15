"""Git management for the ML task repo — a SEPARATE git tree.

The orchestrator's own .git manages this project (the agent code).
The task repo is a completely separate git repository containing
the training code, data, and experiment branches/tags.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _run(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *cmd],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=check,
    )


class TaskRepo:
    """Manages branches, tags, and .qwenignore in the ML task repository.

    This is a SEPARATE git repo from the orchestrator's .git.
    The orchestrator clones/initializes this repo if it doesn't exist,
    then manages experiment branches and tags within it.
    """

    def __init__(
        self,
        repo_path: str | Path,
        base_branch: str = "main",
    ) -> None:
        self.repo_path = Path(repo_path)
        self.base_branch = base_branch

    def init_if_needed(self) -> None:
        """Initialize the task repo if it doesn't exist (git init + initial commit)."""
        if (self.repo_path / ".git").exists():
            logger.info(f"[TaskRepo] Repo already exists at {self.repo_path}")
            return

        logger.info(f"[TaskRepo] Initializing task repo at {self.repo_path}")
        self.repo_path.mkdir(parents=True, exist_ok=True)
        _run(["init"], cwd=self.repo_path)
        _run(["branch", "-M", self.base_branch], cwd=self.repo_path)
        # Create an initial empty commit so we have a base
        (self.repo_path / "README.md").write_text(
            "# ML Adventure Project\n\nTraining code lives here.\n"
        )
        _run(["add", "-A"], cwd=self.repo_path)
        _run(["commit", "-m", "Initial commit"], cwd=self.repo_path)

    # ---- Branch management ----

    def create_branch(self, name: str) -> None:
        """Create a new branch from the base branch."""
        _run(["checkout", self.base_branch], cwd=self.repo_path)
        _run(["checkout", "-b", name], cwd=self.repo_path)

    def checkout(self, name: str) -> None:
        _run(["checkout", name], cwd=self.repo_path)

    def delete_branch(self, name: str) -> None:
        _run(["branch", "-D", name], cwd=self.repo_path, check=False)

    # ---- Commit & Tag ----

    def commit(self, message: str) -> str:
        _run(["add", "-A"], cwd=self.repo_path)
        _run(["commit", "-m", message], cwd=self.repo_path)
        result = _run(["rev-parse", "HEAD"], cwd=self.repo_path)
        return result.stdout.strip()

    def tag(self, name: str, ref: str = "HEAD") -> None:
        _run(["tag", "-f", name, ref], cwd=self.repo_path)

    def delete_tag(self, name: str) -> None:
        _run(["tag", "-d", name], cwd=self.repo_path, check=False)

    def get_tags(self) -> list[str]:
        result = _run(["tag", "-l"], cwd=self.repo_path, check=False)
        if result.returncode != 0:
            return []
        return [t for t in result.stdout.strip().split("\n") if t]

    # ---- .qwenignore (perimeter enforcement) ----

    def write_qwenignore(self, forbidden_patterns: list[str]) -> Path:
        path = self.repo_path / ".qwenignore"
        path.write_text("\n".join(forbidden_patterns) + "\n")
        return path

    # ---- Tag pruning ----

    def prune_tags(
        self,
        prefix: str = "exp-",
        keep_ids: set[str] | None = None,
    ) -> list[str]:
        """Delete all experiment tags except those in keep_ids."""
        if keep_ids is None:
            return []
        all_tags = [t for t in self.get_tags() if t.startswith(prefix)]
        deleted = []
        for tag in all_tags:
            exp_id = tag[len(prefix):]
            if exp_id not in keep_ids:
                self.delete_tag(tag)
                deleted.append(tag)
        if deleted:
            logger.info(f"[TaskRepo] Pruned {len(deleted)} tags: {deleted}")
        return deleted


class MockTaskRepo(TaskRepo):
    """Mock task repo for proof-of-concept (no real git operations)."""

    def __init__(self, repo_path: str | Path = ".mock-task", base_branch: str = "main") -> None:
        super().__init__(repo_path, base_branch)
        self._branches: set[str] = set()
        self._tags: dict[str, str] = {}

    def init_if_needed(self) -> None:
        logger.info(f"[MockTaskRepo] Would initialize repo at {self.repo_path}")
        self.repo_path.mkdir(parents=True, exist_ok=True)
        # Create a mock README so the directory has content
        (self.repo_path / "README.md").write_text(
            "# ML Adventure Project\n"
        )

    def create_branch(self, name: str) -> None:
        logger.info(f"[MockTaskRepo] Branch '{name}' from '{self.base_branch}'")
        self._branches.add(name)

    def checkout(self, name: str) -> None:
        logger.info(f"[MockTaskRepo] Checkout '{name}'")

    def delete_branch(self, name: str) -> None:
        logger.info(f"[MockTaskRepo] Delete branch '{name}'")
        self._branches.discard(name)

    def commit(self, message: str) -> str:
        commit_hash = f"mock-{len(self._branches):04x}"
        logger.info(f"[MockTaskRepo] Commit: {message} → {commit_hash}")
        return commit_hash

    def tag(self, name: str, ref: str = "HEAD") -> None:
        logger.info(f"[MockTaskRepo] Tag '{name}' at {ref}")
        self._tags[name] = ref

    def delete_tag(self, name: str) -> None:
        logger.info(f"[MockTaskRepo] Delete tag '{name}'")
        self._tags.pop(name, None)

    def get_tags(self) -> list[str]:
        return list(self._tags.keys())
