"""Agent configuration — how the data-scientist-agent invokes qwen-code."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AgentConfig:
    """Configuration for the data-scientist-agent (qwen-code CLI)."""

    # Which agent to use: "mock" or "qwen-code"
    agent_type: str = "mock"

    # Timeout for qwen-code subprocess (seconds)
    timeout: int = 300

    # Model to use (passed via -m flag)
    model: str | None = None

    # System prompt to prepend
    system_prompt: str | None = None

    # Output format for qwen-code
    output_format: str = "text"  # text or json
