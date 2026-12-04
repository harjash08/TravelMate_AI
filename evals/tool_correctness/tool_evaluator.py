from langsmith import Client

from graph.registry import create_travel_agents

from evals.tool_correctness.target import (
    create_tool_correctness_target
)

from evals.tool_correctness.evaluator import (
    tool_correctness_evaluator
)

import asyncio


client = Client()

DATASET_NAME = "tool_golden_new"


async def main():

    # ---------------------------------------
    # 1. Initialize travel agents
    # ---------------------------------------

    travel_agents = await create_travel_agents()

    # ---------------------------------------
    # 2. Create target function
    # ---------------------------------------

    target = create_tool_correctness_target(
        travel_agents
    )

    # ---------------------------------------
    # 3. Run LangSmith evaluation
    # ---------------------------------------

    results = await client.aevaluate(
        target,
        data=DATASET_NAME,
        evaluators=[tool_correctness_evaluator],
        experiment_prefix="tool-correctness-evaluation-v1",
        description=(
            "Multi-agent tool correctness evaluation "
            "using DeepEval"
        ),
        max_concurrency=0
    )

    # ---------------------------------------
    # 4. Display results
    # ---------------------------------------

    print("\nTool correctness evaluation completed!")
    print(results)


if __name__ == "__main__":
    asyncio.run(main())