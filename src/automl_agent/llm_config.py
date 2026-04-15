"""LLM provider configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class LLMConfig:
    """Configuration for the LLM provider."""

    # Provider type: "mock", "openai-compatible"
    provider_type: str = "mock"

    # OpenAI-compatible settings
    api_key: str = ""
    base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen2.5-72B-Instruct"
    max_tokens: int = 4096
    temperature: float = 0.7

    @classmethod
    def vllm_preset(cls, api_key: str | None = None) -> "LLMConfig":
        """Preset for a personal vLLM instance (OpenAI-compatible API)."""
        return cls(
            provider_type="openai-compatible",
            api_key=api_key or os.environ.get("VLLM_API_KEY", ""),
            base_url="https://vllm.catafal.co/v1",
            model="cyankiwi/Qwen3.5-9B-AWQ-4bit",
            max_tokens=4096,
            temperature=0.7,
        )

    @classmethod
    def qwen_oauth_preset(cls) -> "LLMConfig":
        """Preset for Qwen OAuth (real development)."""
        return cls(
            provider_type="mock",  # Will need to implement real qwen OAuth call
        )
