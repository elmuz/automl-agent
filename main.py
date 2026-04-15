"""AutoML Agent — Main entry point."""

import asyncio
import logging
import sys

from config.default import AGENT, CONFIG, LLM
from src.automl_agent.agent.data_scientist import (
    MockDataScientistAgent,
    QwenCodeAgent,
)
from src.automl_agent.llm_provider import (
    MockLLMProvider,
    OpenAICompatibleProvider,
)
from src.automl_agent.orchestrator.core import Orchestrator


async def async_main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )

    # Wire LLM provider
    if LLM.provider_type == "openai-compatible":
        llm = OpenAICompatibleProvider(
            api_key=LLM.api_key,
            base_url=LLM.base_url,
            model=LLM.model,
            max_tokens=LLM.max_tokens,
            temperature=LLM.temperature,
        )
    else:
        llm = MockLLMProvider()

    # Wire agent
    if AGENT.agent_type == "qwen-code":
        agent = QwenCodeAgent(
            sys_prompt=AGENT.system_prompt,
            model=AGENT.model,
            output_format=AGENT.output_format,
        )
    else:
        agent = MockDataScientistAgent()

    orchestrator = Orchestrator(CONFIG, llm_provider=llm, agent=agent)
    history = await orchestrator.run()

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    for exp in history.experiments:
        print(f"\n  {exp.experiment_id}: {exp.status.value}")
        if exp.metrics:
            print(f"    Metrics: {exp.metrics}")
        if exp.error_message:
            print(f"    Error: {exp.error_message}")

    best = history.best(CONFIG.project.evaluation_direction)
    if best:
        print(f"\n  Best: {best.experiment_id} (primary={best.primary_metric()})")

    print(f"\n  Tags: {len(orchestrator.task.get_tags())} remaining")


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
