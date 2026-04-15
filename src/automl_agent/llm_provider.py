"""LLM provider configuration and implementations."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Abstract interface for LLM interactions."""

    @abstractmethod
    async def chat(
        self,
        system: str,
        user: str,
        **kwargs: Any,
    ) -> str:
        """Send a chat message and return the response."""


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible API provider (works with vLLM, Ollama, etc.).

    Usage:
        provider = OpenAICompatibleProvider(
            api_key=os.environ.get("VLLM_API_KEY", ""),
            base_url="https://vllm.catafal.co/v1",
            model="cyankiwi/Qwen3.5-9B-AWQ-4bit",
        )
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-72B-Instruct",
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def chat(
        self,
        system: str,
        user: str,
        **kwargs: Any,
    ) -> str:
        import httpx

        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        url = f"{self.base_url}/chat/completions"
        logger.info(f"[OpenAI] → {url} (model={self.model})")

        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        text = data["choices"][0]["message"]["content"]
        logger.info(f"[OpenAI] ← {len(text)} chars")
        return text


class MockLLMProvider(LLMProvider):
    """Mock LLM that returns free-text strategy responses.

    Used for proof-of-concept and testing.
    """

    _iteration = 0

    async def chat(
        self,
        system: str,
        user: str,
        **kwargs: Any,
    ) -> str:
        MockLLMProvider._iteration += 1
        iteration = MockLLMProvider._iteration

        responses = [
            "Let's start with a simple baseline: a small MLP with Adam optimizer, learning rate 0.001, "
            "batch size 32, and 10 epochs. This gives us a reference point.\n\n"
            "Strategy: Train a small MLP with default Adam optimizer.\n\n"
            "Code instructions:\n"
            "- In lightning_module.py, create a basic MLP with one hidden layer of 64 units\n"
            "- Use Adam optimizer with lr=0.001\n"
            "- Use CrossEntropyLoss for classification",
            "The baseline trained but underfit. Let's increase model capacity and add a learning rate scheduler.\n\n"
            "Strategy: Deeper network with learning rate scheduling.\n\n"
            "Code instructions:\n"
            "- Increase hidden size to 128 and add 2 more layers\n"
            "- Add a StepLR scheduler with step_size=5, gamma=0.5\n"
            "- Increase epochs to 20\n"
            "- Set lr=0.01",
            "Model capacity helped but we're overfitting now. Let's add regularization.\n\n"
            "Strategy: Add dropout, weight decay, and cosine annealing.\n\n"
            "Code instructions:\n"
            "- Add dropout (p=0.3) after each hidden layer\n"
            "- Add weight_decay=0.001 to the Adam optimizer\n"
            "- Switch to CosineAnnealingLR scheduler\n"
            "- Increase batch size to 64\n"
            "- Set lr=0.005",
        ]

        response = responses[(iteration - 1) % len(responses)]
        logger.info(f"[MockLLM] Generated free-text response (iteration {iteration})")
        return response
