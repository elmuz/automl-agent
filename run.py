#!/usr/bin/env python
"""Entry point for running the AutoML agent and tests.

This script uses uv to manage the virtual environment and ensure
pytest-asyncio is available.
"""

import subprocess
import sys


def run(command: list[str]) -> int:
    """Run a command and return the exit code."""
    print(f"Running: {' '.join(command)}")
    return subprocess.run(command, check=True)


def main() -> int:
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: run.py <pytest|main>")
        print("  pytest    - Run all tests (requires .venv)")
        print("  main      - Run the AutoML agent (requires .venv)")
        return 1

    action = sys.argv[1]
    
    if action == "pytest":
        return run(["uv", "run", "-m", "pytest", "tests/", "-v"])
    elif action == "pytest-cov":
        return run(["uv", "run", "-m", "pytest", "tests/", "-v", "--cov=src", "--cov-report=term-missing"])
    elif action == "main":
        return run(["uv", "run", "python", "main.py"])
    else:
        print(f"Unknown action: {action}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
