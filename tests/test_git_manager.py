"""Unit tests for the Git manager (TaskRepo, TaskFolder)."""

import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import pytest


from src.automl_agent.git_manager import TaskRepo, MockTaskRepo
from src.automl_agent.task_folder import TaskFolder


class TestTaskRepoInit:
    """Test TaskRepo initialization and git setup."""

    def test_mock_task_repo_init(self, tmp_path):
        """MockTaskRepo should not create any files."""
        repo = MockTaskRepo(repo_path=str(tmp_path / "mock_task"), base_branch="main")
        assert not (tmp_path / "mock_task").exists()

    def test_real_task_repo_init_creates_git(self, tmp_path):
        """Real TaskRepo should create a fresh git repo with initial commit."""
        repo_path = tmp_path / "real_task"
        # Repo path must not exist before
        assert not repo_path.exists()

        repo = TaskRepo(repo_path=str(repo_path), base_branch="main", check_existing=False)
        repo.init_if_needed()

        # Git trace file and .git directory should exist
        git_trace = repo_path / ".git"
        assert git_trace.is_dir()

        # Should have initial commit
        logs = list((repo_path / ".git" / "logs").glob("refs/*/*"))
        assert len(logs) > 0

    def test_init_if_needed_skips_existing(self, tmp_path):
        """init_if_needed should not warn if repo already exists."""
        repo_path = tmp_path / "real_task"
        # Create repo first
        repo = TaskRepo(repo_path=str(repo_path), base_branch="main", check_existing=False)
        repo.init_if_needed()

        # Call again - should be silent
        assert repo.init_if_needed() is None

    def test_init_if_needed_rejects_non_dir(self, tmp_path):
        """init_if_needed should raise if repo path doesn't exist and user didn't create it."""
        # Create a non-directory file
        (tmp_path / "file.txt").touch()

        repo = TaskRepo(
            repo_path=str(tmp_path / "file.txt"),
            base_branch="main",
            check_existing=False,
        )

        with pytest.raises(TypeError, match="Invalid repository path"):
            repo.init_if_needed()


class TestTaskRepoBranches:
    """Test TaskRepo branch operations."""

    def test_create_and_checkout_branch(self, tmp_path):
        """Can create and checkout a branch."""
        repo = TaskRepo(repo_path=str(tmp_path / "branch_test"), base_branch="main")
        repo.init_if_needed()

        repo.create_branch("feature")

        # Should be on 'main' after init
        actual_branch = repo.checkout("main")
        assert actual_branch.endswith("main")

    def test_create_branch_branches_from_main(self, tmp_path):
        """New branches are created from main."""
        repo = TaskRepo(repo_path=str(tmp_path / "branch_test"), base_branch="main")
        repo.init_if_needed()

        repo.create_branch("feat-x")
        repo.checkout("main")

        # Branch should exist as a remote branch
        refs = list((tmp_path / "branch_test" / ".git" / "refs" / "heads").glob("*"))
        branch_ref = refs[1].name  # first is main, second is feature
        assert "feat-x" in branch_ref

    def test_branch_not_checked_out_by_default(self, tmp_path):
        """New branches are not checked out by default."""
        repo = TaskRepo(repo_path=str(tmp_path / "branch_test"), base_branch="main")
        repo.init_if_needed()
        repo.create_branch("new-feature")

        # Current branch should still be main
        actual_branch = repo.checkout("main")
        assert actual_branch.endswith("main")


class TestTaskRepoCommits:
    """Test TaskRepo commit operations."""

    def test_commit_creates_commit(self, tmp_path):
        """Creating a commit adds it to git history."""
        repo = TaskRepo(repo_path=str(tmp_path / "commit_test"), base_branch="main")
        repo.init_if_needed()

        # Make a file change
        (tmp_path / "commit_test" / "test.txt").write_text("test content")

        # Stage and commit
        commit_hash = repo.commit("Add test.txt")

        # Hash should be non-empty hex string
        assert len(commit_hash) == 40
        assert all(c in "0123456789abcdef" for c in commit_hash.lower())

        # Commit should be in history
        logs = list((tmp_path / "commit_test" / ".git" / "logs").glob("refs/*/*"))
        assert len(logs) >= 1

    def test_commit_returns_hex_hash(self, tmp_path):
        """commit returns a 40-character hex string."""
        repo = TaskRepo(repo_path=str(tmp_path / "commit_test"), base_branch="main")
        repo.init_if_needed()

        commit_hash = repo.commit("Initial commit")

        assert isinstance(commit_hash, str)
        assert len(commit_hash) == 40
        assert commit_hash.isalnum()
        assert commit_hash.islower()


class TestTaskRepoTags:
    """Test TaskRepo tag operations."""

    def test_tag_at_commit(self, tmp_path):
        """Tags can be created at a specific commit."""
        repo = TaskRepo(repo_path=str(tmp_path / "tag_test"), base_branch="main")
        repo.init_if_needed()
        commit = repo.commit("Initial")

        tag_name = "v1.0.0"
        repo.tag(tag_name, commit)

        # Tag should exist
        tags_path = tmp_path / "tag_test" / ".git" / "refs" / "tags"
        assert (tags_path / tag_name).exists()

    def test_get_tags_returns_list(self, tmp_path):
        """get_tags() returns a list of tag names."""
        repo = TaskRepo(repo_path=str(tmp_path / "tag_test"), base_branch="main")
        repo.init_if_needed()

        commit = repo.commit("v1")
        repo.tag("v1", commit)

        commit2 = repo.commit("v2")
        repo.tag("v2", commit)

        tags = repo.get_tags()
        assert len(tags) == 2
        assert "v1" in tags
        assert "v2" in tags


class TestTaskFolder:
    """Test TaskFolder validation and loading."""

    def test_validate_missing_files(self):
        """validate() returns list of missing file names."""
        folder_path = Path("/tmp/test_folder")
        folder_path.mkdir()

        tasks = ["PROBLEM.md", "train.py", "datamodule.py"]
        for f in tasks:
            Path(folder_path / f).write_text("")

        folder = TaskFolder(folder_path)

        expected = {"lightning_module.py"}
        missing = set(folder.validate())
        assert missing == expected

    def test_validate_complete_folder(self, tmp_path):
        """validate() returns empty list if all required files exist."""
        folder_path = tmp_path / "task"
        folder_path.mkdir()

        for f in TaskFolder.REQUIRED_FILES:
            Path(folder_path / f).write_text("")

        folder = TaskFolder(folder_path)
        missing = folder.validate()
        assert len(missing) == 0

    def test_read_problem_missing_file(self, tmp_path):
        """read_problem() raises FileNotFoundError if PROBLEM.md not found."""
        folder = TaskFolder(tmp_path / "invalid")
        with pytest.raises(FileNotFoundError, match="PROBLEM.md"):
            folder.read_problem()

    def test_copy_to_same_path(self, tmp_path):
        """copy_to() skips copying if source and dest are the same."""
        folder_path = tmp_path / "task"
        folder_path.mkdir()

        for f in TaskFolder.REQUIRED_FILES:
            Path(folder_path / f).write_text(f"content of {f}")

        folder = TaskFolder(folder_path)
        folder.copy_to(folder_path)  # Should skip

        # Files should remain unchanged
        for f in TaskFolder.REQUIRED_FILES:
            content = (folder_path / f).read_text()
            assert len(content) > 0

    def test_copy_to_different_path(self, tmp_path):
        """copy_to() copies files from folder to new path."""
        folder_path = tmp_path / "task"
        folder_path.mkdir()

        for f in TaskFolder.REQUIRED_FILES:
            content = f"content of {f}"
            Path(folder_path / f).write_text(content)

        folder = TaskFolder(folder_path)
        dest = tmp_path / "copied_task"
        folder.copy_to(dest)

        # Files should be copied
        for f in TaskFolder.REQUIRED_FILES:
            assert (dest / f).exists()
            content = (dest / f).read_text()
            assert content == f"content of {f}"


class TestPromptTemplates:
    """Test prompt template functions."""

    def test_project_block_always_reiterated(self):
        """project_block() always re-iterates problem description."""
        from src.automl_agent.prompts.templates import project_block, build_prompt
        from src.automl_agent.models import ProjectDescription, TaskType, ExperimentHistory

        project = ProjectDescription(
            name="test-class",
            task_type=TaskType.CLASSIFICATION,
            description="classify images",
            dataset_path="data/images",
            evaluation_metric="accuracy",
            evaluation_direction="maximize",
            constraints=["max 1 GPU"],
            target_score=0.80,
        )

        block = project_block(project)
        assert project.name in block
        assert project.description in block
        assert "Task: classification" in block

    def test_build_prompt_includes_problems_history(self, tmp_path):
        """build_prompt() always includes problem description + history."""
        from src.automl_agent.prompts.templates import build_prompt
        from src.automl_agent.models import ProjectDescription, TaskType, ExperimentHistory

        project = ProjectDescription(
            name="test-class",
            task_type=TaskType.CLASSIFICATION,
            description="classify images",
            assessment_metric="accuracy",
            evaluation_direction="maximize",
            constraints=[],
            target_score=0.80,
        )
        history = ExperimentHistory()

        prompt = build_prompt(project, history)

        assert "Problem Description" in prompt
        assert "Task: classification" in prompt
